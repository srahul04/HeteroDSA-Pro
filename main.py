"""
HeteroDSA-Pro: Heterogeneous Domain-Specific Architecture Profiler
==================================================================

Academic Orchestrator & CLI Presentation Suite
----------------------------------------------
Usage:
    python main.py
    python main.py --audit
    python main.py --json
    python main.py --no-kernel
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from typing import Any, Dict, List

from config import DEFAULT_CONFIG
from hardware_engines import build_all_engines
from profiler import ProfileResult, RooflineProfiler
from workloads import HAS_TORCH, build_all_workloads

if HAS_TORCH:
    import torch
else:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _format_count(value: float) -> str:
    abs_val = abs(value)
    if abs_val >= 1e12:
        return f"{value / 1e12:.2f} T"
    if abs_val >= 1e9:
        return f"{value / 1e9:.2f} G"
    if abs_val >= 1e6:
        return f"{value / 1e6:.2f} M"
    if abs_val >= 1e3:
        return f"{value / 1e3:.2f} K"
    return f"{value:.0f}"


def _format_energy_pj(energy_pj: float) -> str:
    if energy_pj >= 1e12:
        return f"{energy_pj / 1e12:.2f} T pJ"
    if energy_pj >= 1e9:
        return f"{energy_pj / 1e9:.2f} G pJ"
    if energy_pj >= 1e6:
        return f"{energy_pj / 1e6:.2f} M pJ"
    return f"{energy_pj:,.0f} pJ"


def select_device() -> Any:
    """Select CUDA GPU when PyTorch + CUDA are available, else CPU / NumPy fallback."""
    if HAS_TORCH and torch.cuda.is_available():
        return torch.device("cuda:0")
    if HAS_TORCH:
        return torch.device("cpu")
    return None


def print_header(device: Any) -> None:
    if HAS_TORCH and isinstance(device, torch.device) and device.type == "cuda":
        device_label = f"{torch.cuda.get_device_name(device)} (PyTorch {torch.__version__}, CUDA {torch.version.cuda})"
    elif HAS_TORCH:
        device_label = f"CPU (PyTorch {torch.__version__}; CUDA not available)"
    else:
        import numpy as np

        device_label = f"CPU Fallback (NumPy {np.__version__}; PyTorch not installed)"

    banner = "=" * 124
    print(banner)
    print("  HeteroDSA-Pro  |  Heterogeneous Domain-Specific Architecture Profiler (H&P Ch. 7 - Audited Edition)")
    print(banner)
    print(f"  Compute Device  : {device_label}")
    for line in DEFAULT_CONFIG.summary().splitlines():
        print(f"  {line}")
    print(banner)
    print()


def print_markdown_table(results: List[ProfileResult]) -> None:
    headers = [
        "Workload",
        "Engine",
        "Exec MACs",
        "DRAM R+W",
        "SRAM R+W",
        "Amp.x",
        "Total Energy",
        "OI (FLOP/B)",
        "Roofline",
        "Architectural Verdict",
    ]
    rows: List[List[str]] = []
    for r in results:
        rows.append(
            [
                r.workload_name,
                r.engine_name,
                _format_count(r.executed_macs),
                _format_count(r.dram_reads + r.dram_writes),
                _format_count(r.sram_reads + r.sram_writes),
                f"{r.traffic_amplification:.2f}x",
                _format_energy_pj(r.total_energy_pj),
                f"{r.operational_intensity:.2f}",
                r.bottleneck,
                r.architectural_verdict,
            ]
        )

    col_widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            col_widths[idx] = max(col_widths[idx], len(cell))

    def _fmt_row(cells: List[str]) -> str:
        return "| " + " | ".join(c.ljust(col_widths[i]) for i, c in enumerate(cells)) + " |"

    print("### Comparative Hardware Architecture Profile")
    print()
    print(_fmt_row(headers))
    print("| " + " | ".join("-" * w for w in col_widths) + " |")

    previous_workload = None
    for row in rows:
        if previous_workload is not None and row[0] != previous_workload:
            print("| " + " | ".join(" " * w for w in col_widths) + " |")
        print(_fmt_row(row))
        previous_workload = row[0]
    print()


def print_winner_summary(results: List[ProfileResult]) -> None:
    grouped: Dict[str, List[ProfileResult]] = defaultdict(list)
    for r in results:
        grouped[r.workload_name].append(r)

    print("### Optimal Architecture Summary (Lowest Total Energy)")
    print()
    for workload_name, group in grouped.items():
        winner = min(group, key=lambda x: x.total_energy_pj)
        gpu = next((x for x in group if x.engine_name.startswith("GPU")), winner)
        reduction = (1.0 - winner.total_energy_pj / gpu.total_energy_pj) * 100.0
        print(
            f"- **{workload_name}** -> **{winner.engine_name}** | "
            f"Energy: {_format_energy_pj(winner.total_energy_pj)} "
            f"({reduction:.1f}% lower than GPU; {winner.dram_energy_share_pct:.1f}% DRAM share; "
            f"{winner.pj_per_mac:.2f} pJ/MAC) | "
            f"Kernel Time: {winner.execution_time_ms:.2f} ms"
        )
    print()


def print_audit_report(audit: Dict[str, Any]) -> None:
    status = "PASS" if audit["all_passed"] else "FAIL"
    print(f"### Mathematical & Physical Audit Report: {status} ({audit['passed_count']}/{audit['total_checked']})")
    print()
    for c in audit["checks"]:
        mark = "OK" if c["passed"] else "FAIL"
        print(
            f"  [{mark}] {c['workload']} | {c['engine']} | "
            f"E_cons={c['energy_conservation']} | MAC_cons={c['mac_conservation']} | "
            f"CompMiss={c['compulsory_miss_bound']} ({c['traffic_amplification']:.2f}x) | "
            f"Roofline={c['roofline_consistency']}"
        )
    print()


def main() -> None:
    # Parse CLI flags for audit report, JSON export, analytical-only mode, or sparsity sweep
    parser = argparse.ArgumentParser(description="HeteroDSA-Pro Hardware Architecture Profiler")
    parser.add_argument("--audit", action="store_true", help="Print formal mathematical audit report")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of Markdown tables")
    parser.add_argument("--no-kernel", action="store_true", help="Skip live tensor kernel timing (analytical only)")
    parser.add_argument("--sparsity", type=float, default=0.80, help="GNN adjacency sparsity [0.0, 0.99]")
    args = parser.parse_args()

    # Instantiate workloads, all 4 DSA engines, and the Roofline/Audit profiler
    device = select_device()
    workloads = build_all_workloads(device, gnn_sparsity=args.sparsity)
    engines = build_all_engines(device, config=DEFAULT_CONFIG)
    profiler = RooflineProfiler(DEFAULT_CONFIG)

    # Execute the full 4x4 (workload x engine) evaluation matrix
    all_results: List[ProfileResult] = []
    for workload in workloads:
        for engine in engines:
            telemetry = engine.execute(workload, run_real_kernel=not args.no_kernel)
            all_results.append(profiler.profile(telemetry))

    # Annotate GPU-relative energy savings and run formal conservation-law checks
    profiler.annotate_verdicts(all_results)
    audit = profiler.audit_invariants(all_results)

    if args.json:
        print(
            json.dumps(
                {
                    "config": DEFAULT_CONFIG.to_dict(),
                    "results": [r.to_dict() for r in all_results],
                    "audit": audit,
                },
                indent=2,
            )
        )
        return

    print_header(device)
    print_markdown_table(all_results)
    print_winner_summary(all_results)
    if args.audit:
        print_audit_report(audit)


if __name__ == "__main__":
    main()
