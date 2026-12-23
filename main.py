"""
HeteroDSA-Pro: Heterogeneous Domain-Specific Architecture Profiler
==================================================================

Academic Orchestrator & Presentation Reporting Suite
----------------------------------------------------
This module serves as the entry point for **HeteroDSA-Pro**, a cycle-approximate
mathematical hardware profiler comparing four distinct AI accelerator paradigms
using real PyTorch tensor execution (CUDA on NVIDIA RTX 4050 when available,
with graceful CPU fallback) and Hennessy & Patterson (*Computer Architecture:
A Quantitative Approach*, 6th ed., Chapter 7) energy metrics.

Core Chapter 7 Concepts Demonstrated (For Presentation Reference)
-----------------------------------------------------------------

1. **The Von Neumann Bottleneck & The 150:1 Energy Gap**
   In conventional general-purpose architectures, instructions and operands must
   repeatedly traverse the off-chip memory bus between DRAM and the processor.
   At the modeled technology node:
       - Arithmetic MAC operation:   1.0 pJ
       - On-chip SRAM / VMEM read:   1.0 pJ
       - Off-chip DRAM read:       150.0 pJ
   Because a single DRAM read costs **150× more energy** than a MAC, total
   system energy is dominated by data movement rather than computation.

2. **Systolic Arrays & Weight-Stationary Dataflow (TPU)**
   A systolic array (e.g., Google TPU's 128×128 MXU) arranges thousands of MAC
   units in a regular 2D grid where data pulses rhythmically from neighbor to
   neighbor. In **Weight-Stationary** dataflow, filter/matrix weights are loaded
   from DRAM into on-chip VMEM (SRAM) *once* and held stationary inside the array
   while activations stream across them—eliminating repeated DRAM refills and
   amortizing memory energy across thousands of MACs.

3. **Zero-Skipping Sparsity Execution (NPU — Slide 57)**
   Many modern workloads (e.g., pruned networks, ReLU activations, Graph Neural
   Network adjacency matrices) contain large fractions of zeros (up to 80%+).
   A dense engine wastes both arithmetic energy and memory bandwidth multiplying
   by zero. A **Zero-Skipping NPU** maintains compact metadata/bitmaps to detect
   zeros before execution and skips *both* the MAC operation *and* its operand
   memory read, yielding energy reductions proportional to sparsity.

4. **Bulk Synchronous Parallel (BSP) & Distributed SRAM Exchange (IPU)**
   Instead of relying on a small cache hierarchy backed by off-chip DRAM, a
   **BSP multi-tile processor** (e.g., Graphcore IPU-class) integrates massive
   on-chip SRAM (~897 MiB across 1,472 tiles). Computation proceeds in three
   deterministic phases:
       (a) *Compute*: Each tile processes its local SRAM shard independently.
       (b) *Sync*: All tiles synchronize at a global hardware barrier.
       (c) *Exchange*: Tiles transfer activations/messages directly across the
           on-chip interconnect (SRAM-to-SRAM) without hitting DRAM.

5. **The Roofline Model**
   Operational Intensity (OI = FLOPs / Byte_from_DRAM) characterizes whether a
   kernel is limited by memory bandwidth or peak compute:
       - OI < Ridge Point  → **Memory-Bound** (e.g., DLRM embeddings, Attention)
       - OI ≥ Ridge Point  → **Compute-Bound** (e.g., dense ResNet Conv2D)

Usage:
------
    python main.py
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import torch

from config import HardwareConstants
from hardware_engines import build_all_engines
from profiler import ProfileResult, RooflineProfiler
from workloads import build_all_workloads


def _format_count(value: float) -> str:
    """Format large integer counters cleanly with SI suffixes (K, M, G, T)."""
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
    """Format energy in pico-Joules using compact scientific/SI notation."""
    if energy_pj >= 1e12:
        return f"{energy_pj / 1e12:.2f} T pJ"
    if energy_pj >= 1e9:
        return f"{energy_pj / 1e9:.2f} G pJ"
    if energy_pj >= 1e6:
        return f"{energy_pj / 1e6:.2f} M pJ"
    return f"{energy_pj:,.0f} pJ"


def select_device() -> torch.device:
    """Select CUDA GPU (e.g., RTX 4050) when available, otherwise fall back to CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def print_header(device: torch.device) -> None:
    """Print the academic configuration header and hardware baseline parameters."""
    if device.type == "cuda":
        device_label = f"{torch.cuda.get_device_name(device)} (CUDA {torch.version.cuda})"
    else:
        device_label = "CPU Fallback (CUDA not detected in current environment)"

    banner = "=" * 112
    print(banner)
    print("  HeteroDSA-Pro  |  Heterogeneous Domain-Specific Architecture Profiler (H&P Ch. 7)")
    print(banner)
    print(f"  PyTorch Version : {torch.__version__}")
    print(f"  Compute Device  : {device_label}")
    for line in HardwareConstants.summary().splitlines():
        print(f"  {line}")
    print(banner)
    print()


def print_markdown_table(results: List[ProfileResult]) -> None:
    """Render an academic-style Markdown comparison table to the terminal."""
    headers = [
        "Workload",
        "Engine",
        "MACs",
        "DRAM Reads",
        "SRAM Reads",
        "Total Energy (pJ)",
        "OI (Ops/B)",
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
                _format_count(r.dram_reads),
                _format_count(r.sram_reads),
                _format_energy_pj(r.total_energy_pj),
                f"{r.operational_intensity:.2f}",
                r.bottleneck,
                r.architectural_verdict,
            ]
        )

    # Calculate per-column widths for aligned terminal Markdown rendering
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
    """Print the lowest-energy (most efficient) architecture per workload."""
    grouped: Dict[str, List[ProfileResult]] = defaultdict(list)
    for r in results:
        grouped[r.workload_name].append(r)

    print("### Optimal Architecture Summary (Lowest Total Energy)")
    print()
    for workload_name, group in grouped.items():
        winner = min(group, key=lambda x: x.total_energy_pj)
        gpu = next((x for x in group if x.engine_name.startswith("GPU")), winner)
        reduction = (1.0 - winner.total_energy_pj / gpu.total_energy_pj) * 100.0
        dram_pct = (winner.dram_energy_pj / winner.total_energy_pj) * 100.0
        print(
            f"- **{workload_name}** -> **{winner.engine_name}** | "
            f"Energy: {_format_energy_pj(winner.total_energy_pj)} "
            f"({reduction:.1f}% lower than GPU; {dram_pct:.1f}% DRAM share) | "
            f"Kernel Time: {winner.execution_time_ms:.2f} ms"
        )
    print()
    print(
        "Note: Total Energy (pJ) strictly follows H&P Ch. 7 constants "
        "(MAC = 1 pJ, SRAM/VMEM = 1 pJ, DRAM = 150 pJ). Kernel Time reflects "
        "actual PyTorch tensor execution on the active device."
    )


def main() -> None:
    """Orchestrate workload generation, simulation, Roofline profiling, and reporting."""
    device = select_device()
    print_header(device)

    workloads = build_all_workloads(device)
    engines = build_all_engines(device)
    profiler = RooflineProfiler(HardwareConstants)

    all_results: List[ProfileResult] = []
    for workload in workloads:
        for engine in engines:
            telemetry = engine.execute(workload)
            result = profiler.profile(telemetry)
            all_results.append(result)

    profiler.annotate_verdicts(all_results)
    print_markdown_table(all_results)
    print_winner_summary(all_results)


if __name__ == "__main__":
    main()
