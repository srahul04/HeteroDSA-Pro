"""
HeteroDSA-Pro: Roofline Energy, Bottleneck & Audit Profiler
===========================================================

Converts raw architectural telemetry from any ``AcceleratorEngine`` into
Hennessy & Patterson Chapter 7 energy breakdowns (pico-Joules, pJ), Roofline
performance classifications, and formal mathematical audit metrics.

Analytical Equations:
---------------------
1. **Energy Model (H&P Ch. 7 / Horowitz ISSCC 2014):**
       E_MAC   = Executed_MACs × MAC_PJ
       E_SRAM  = SRAM_Reads × SRAM_READ_PJ + SRAM_Writes × SRAM_WRITE_PJ
       E_DRAM  = DRAM_Reads × DRAM_READ_PJ + DRAM_Writes × DRAM_WRITE_PJ
       E_Total = E_MAC + E_SRAM + E_DRAM

2. **Operational Intensity (Roofline Model):**
       FLOPs = Executed_MACs × flops_per_mac   (2 for FMA, 1 for pure add/reduce)
       Bytes = Bytes_from_DRAM + Bytes_to_DRAM (total off-chip memory traffic)
       OI    = FLOPs / Bytes   [FLOPs/Byte]

3. **Roofline Ceiling & Regime:**
       Attainable_GFLOPS = min(Peak_GFLOPS, OI × HBM_BW_GBPS)
       Ridge_Point       = Peak_GFLOPS / HBM_BW_GBPS
       - If OI < Ridge Point  →  ``Memory-Bound``
       - If OI ≥ Ridge Point  →  ``Compute-Bound``

4. **Traffic Amplification Factor (Audit Metric):**
       Amplification = Actual_DRAM_Bytes / Compulsory_Miss_Bytes
       For any dense (non-sparse) cold-start run, Amplification MUST be ≥ 1.0.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Union

from config import DEFAULT_CONFIG, HardwareConfig, HardwareConstants
from hardware_engines import ExecutionTelemetry


@dataclass
class ProfileResult:
    """Complete energy, bandwidth, Roofline, and audit evaluation for one run."""

    workload_name: str
    engine_name: str
    nominal_macs: int
    executed_macs: int
    skipped_macs: int
    flops_per_mac: int
    total_flops: float
    dram_reads: int
    dram_writes: int
    sram_reads: int
    sram_writes: int
    dram_bytes_total: int
    sram_bytes_total: int
    compulsory_miss_bytes: int
    traffic_amplification: float
    mac_energy_pj: float
    sram_energy_pj: float
    dram_energy_pj: float
    total_energy_pj: float
    operational_intensity: float
    attainable_gflops: float
    ridge_point: float
    bottleneck: str
    execution_time_ms: float
    execution_mode: str
    dataflow_notes: str
    energy_savings_pct_vs_gpu: float = 0.0
    architectural_verdict: str = ""
    extra_metrics: Dict[str, Any] = field(default_factory=dict)

    @property
    def dram_energy_share_pct(self) -> float:
        return (self.dram_energy_pj / max(1e-9, self.total_energy_pj)) * 100.0

    @property
    def sram_energy_share_pct(self) -> float:
        return (self.sram_energy_pj / max(1e-9, self.total_energy_pj)) * 100.0

    @property
    def mac_energy_share_pct(self) -> float:
        return (self.mac_energy_pj / max(1e-9, self.total_energy_pj)) * 100.0

    @property
    def pj_per_mac(self) -> float:
        return self.total_energy_pj / max(1.0, float(self.nominal_macs))

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["dram_energy_share_pct"] = self.dram_energy_share_pct
        d["sram_energy_share_pct"] = self.sram_energy_share_pct
        d["mac_energy_share_pct"] = self.mac_energy_share_pct
        d["pj_per_mac"] = self.pj_per_mac
        return d


class RooflineProfiler:
    """Computes Chapter 7 energy budgets, Roofline ceilings, and audit invariants."""

    def __init__(self, config: Union[HardwareConfig, type[HardwareConstants]] = DEFAULT_CONFIG) -> None:
        if isinstance(config, HardwareConfig):
            self.config = config
        else:
            self.config = config.to_config()
        self.ridge_point = self.config.ridge_point_hbm()

    def profile(self, telemetry: ExecutionTelemetry) -> ProfileResult:
        scale = telemetry.element_bytes / float(self.config.BYTES_PER_ELEMENT_FP32)

        mac_energy_pj = float(telemetry.executed_macs) * self.config.MAC_PJ
        sram_energy_pj = (
            float(telemetry.sram_reads) * self.config.SRAM_READ_PJ * scale
            + float(telemetry.sram_writes) * self.config.SRAM_WRITE_PJ * scale
        )
        dram_energy_pj = (
            float(telemetry.dram_reads) * self.config.DRAM_READ_PJ * scale
            + float(telemetry.dram_writes) * self.config.DRAM_WRITE_PJ * scale
        )
        total_energy_pj = mac_energy_pj + sram_energy_pj + dram_energy_pj

        total_flops = float(telemetry.executed_macs * telemetry.flops_per_mac)
        dram_bytes_total = int(telemetry.bytes_from_dram + telemetry.bytes_to_dram)
        sram_bytes_total = int(telemetry.bytes_from_sram + telemetry.bytes_to_sram)

        operational_intensity = total_flops / max(1.0, float(dram_bytes_total))
        attainable_gflops = min(
            self.config.PEAK_THROUGHPUT_GFLOPS,
            operational_intensity * self.config.HBM_BANDWIDTH_GBPS,
        )
        bottleneck = (
            "Compute-Bound" if operational_intensity >= self.ridge_point else "Memory-Bound"
        )

        compulsory_bytes = max(1, telemetry.compulsory_miss_bytes)
        traffic_amplification = float(dram_bytes_total) / float(compulsory_bytes)

        return ProfileResult(
            workload_name=telemetry.workload_name,
            engine_name=telemetry.engine_name,
            nominal_macs=telemetry.total_macs,
            executed_macs=telemetry.executed_macs,
            skipped_macs=telemetry.skipped_macs,
            flops_per_mac=telemetry.flops_per_mac,
            total_flops=total_flops,
            dram_reads=telemetry.dram_reads,
            dram_writes=telemetry.dram_writes,
            sram_reads=telemetry.sram_reads,
            sram_writes=telemetry.sram_writes,
            dram_bytes_total=dram_bytes_total,
            sram_bytes_total=sram_bytes_total,
            compulsory_miss_bytes=telemetry.compulsory_miss_bytes,
            traffic_amplification=traffic_amplification,
            mac_energy_pj=mac_energy_pj,
            sram_energy_pj=sram_energy_pj,
            dram_energy_pj=dram_energy_pj,
            total_energy_pj=total_energy_pj,
            operational_intensity=operational_intensity,
            attainable_gflops=attainable_gflops,
            ridge_point=self.ridge_point,
            bottleneck=bottleneck,
            execution_time_ms=telemetry.execution_time_ms,
            execution_mode=telemetry.execution_mode,
            dataflow_notes=telemetry.dataflow_notes,
            extra_metrics=dict(telemetry.extra_metrics),
        )

    def annotate_verdicts(self, results: List[ProfileResult]) -> List[ProfileResult]:
        """Compare every architecture against the GPU baseline per workload."""
        gpu_baseline: Dict[str, ProfileResult] = {}
        for r in results:
            if r.engine_name.startswith("GPU"):
                gpu_baseline[r.workload_name] = r

        for r in results:
            base = gpu_baseline.get(r.workload_name)
            if base is None or base.total_energy_pj <= 0:
                r.architectural_verdict = "Baseline"
                continue

            savings_pct = (1.0 - (r.total_energy_pj / base.total_energy_pj)) * 100.0
            r.energy_savings_pct_vs_gpu = savings_pct

            if r.engine_name.startswith("GPU"):
                r.architectural_verdict = f"Baseline ({r.dram_energy_share_pct:.0f}% DRAM energy)"
            elif r.engine_name.startswith("TPU"):
                if savings_pct >= 0:
                    r.architectural_verdict = f"TPU saved {savings_pct:.1f}% energy via VMEM reuse"
                else:
                    r.architectural_verdict = f"TPU used {abs(savings_pct):.1f}% more energy (spill)"
            elif r.engine_name.startswith("NPU"):
                skip_ratio = r.skipped_macs / max(1, r.nominal_macs)
                if skip_ratio >= 0.01 and savings_pct >= 5.0:
                    r.architectural_verdict = f"NPU saved {savings_pct:.1f}% energy via zero-skipping"
                elif savings_pct >= 0:
                    r.architectural_verdict = f"NPU saved {savings_pct:.1f}% energy (dense / dataflow)"
                else:
                    r.architectural_verdict = f"NPU used {abs(savings_pct):.1f}% more energy (bitmap OH)"
            elif r.engine_name.startswith("IPU"):
                if savings_pct >= 0:
                    r.architectural_verdict = f"IPU saved {savings_pct:.1f}% energy via BSP exchange"
                else:
                    r.architectural_verdict = f"IPU used {abs(savings_pct):.1f}% more energy (spill)"

        return results

    def audit_invariants(self, results: List[ProfileResult]) -> Dict[str, Any]:
        """Run formal mathematical & physical conservation audits on a result set."""
        checks = []
        all_passed = True

        for r in results:
            # 1. Energy conservation: E_total == E_mac + E_sram + E_dram
            e_sum = r.mac_energy_pj + r.sram_energy_pj + r.dram_energy_pj
            e_ok = abs(r.total_energy_pj - e_sum) <= max(1e-6, 1e-9 * r.total_energy_pj)

            # 2. MAC conservation: executed + skipped == nominal
            m_ok = (r.executed_macs + r.skipped_macs) == r.nominal_macs

            # 3. Compulsory-miss lower bound (dense engines MUST have amp >= 1.0)
            is_sparse_skip = r.engine_name.startswith("NPU") and r.skipped_macs > 0
            c_ok = True if is_sparse_skip else (r.traffic_amplification >= 1.0 - 1e-6)

            # 4. Roofline equation consistency
            expected_oi = r.total_flops / max(1.0, float(r.dram_bytes_total))
            oi_ok = abs(r.operational_intensity - expected_oi) <= 1e-6
            expected_roof = min(
                self.config.PEAK_THROUGHPUT_GFLOPS,
                r.operational_intensity * self.config.HBM_BANDWIDTH_GBPS,
            )
            roof_ok = abs(r.attainable_gflops - expected_roof) <= 1e-4

            passed = e_ok and m_ok and c_ok and oi_ok and roof_ok
            if not passed:
                all_passed = False

            checks.append(
                {
                    "workload": r.workload_name,
                    "engine": r.engine_name,
                    "energy_conservation": e_ok,
                    "mac_conservation": m_ok,
                    "compulsory_miss_bound": c_ok,
                    "traffic_amplification": round(r.traffic_amplification, 4),
                    "roofline_consistency": oi_ok and roof_ok,
                    "passed": passed,
                }
            )

        return {
            "all_passed": all_passed,
            "total_checked": len(checks),
            "passed_count": sum(1 for c in checks if c["passed"]),
            "checks": checks,
        }
