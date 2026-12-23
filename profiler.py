"""
HeteroDSA-Pro: Roofline Energy & Bottleneck Profiler
====================================================

Implements the ``RooflineProfiler`` class to convert raw architectural telemetry
from any ``AcceleratorEngine`` into Hennessy & Patterson Chapter 7 energy
breakdowns (in pico-Joules, pJ) and Roofline performance classifications.

Analytical Equations:
---------------------
1. **Energy Model (H&P Ch. 7):**
       E_MAC   = Executed_MACs × 1.0 pJ
       E_SRAM  = SRAM_Reads    × 1.0 pJ
       E_DRAM  = DRAM_Reads    × 150.0 pJ
       E_Total = E_MAC + E_SRAM + E_DRAM

2. **Operational Intensity (Roofline Model):**
       FLOPs = 2 × Executed_MACs   (1 multiply + 1 add per MAC)
       OI    = FLOPs / Bytes_from_DRAM   [Ops/Byte]

3. **Bottleneck Classification:**
       Ridge Point = Peak_Throughput (GOPS) / HBM_Bandwidth (GB/s)
       - If OI < Ridge Point  →  ``Memory-Bound``
       - If OI ≥ Ridge Point  →  ``Compute-Bound``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from config import HardwareConstants
from hardware_engines import ExecutionTelemetry


@dataclass
class ProfileResult:
    """Complete energy, bandwidth, and Roofline evaluation for one (Workload, Engine) pair."""

    workload_name: str
    engine_name: str
    nominal_macs: int
    executed_macs: int
    skipped_macs: int
    dram_reads: int
    sram_reads: int
    mac_energy_pj: float
    sram_energy_pj: float
    dram_energy_pj: float
    total_energy_pj: float
    operational_intensity: float
    ridge_point: float
    bottleneck: str
    execution_time_ms: float
    dataflow_notes: str
    energy_savings_pct_vs_gpu: float = 0.0
    architectural_verdict: str = ""


class RooflineProfiler:
    """
    Computes exact Chapter 7 energy budgets and Roofline regime classifications
    from simulated ``ExecutionTelemetry`` records.
    """

    def __init__(self, constants: type[HardwareConstants] = HardwareConstants) -> None:
        self.constants = constants
        self.ridge_point = constants.ridge_point_hbm()

    def profile(self, telemetry: ExecutionTelemetry) -> ProfileResult:
        """
        Evaluate a single engine execution trace against energy and Roofline models.
        """
        mac_energy_pj = telemetry.executed_macs * self.constants.MAC_PJ
        sram_energy_pj = telemetry.sram_reads * self.constants.SRAM_READ_PJ
        dram_energy_pj = telemetry.dram_reads * self.constants.DRAM_READ_PJ
        total_energy_pj = mac_energy_pj + sram_energy_pj + dram_energy_pj

        # 1 MAC = 2 FLOPs (multiply + accumulate)
        total_flops = 2.0 * float(telemetry.executed_macs)
        dram_bytes = max(1.0, float(telemetry.bytes_from_dram))
        operational_intensity = total_flops / dram_bytes

        bottleneck = (
            "Compute-Bound" if operational_intensity >= self.ridge_point else "Memory-Bound"
        )

        return ProfileResult(
            workload_name=telemetry.workload_name,
            engine_name=telemetry.engine_name,
            nominal_macs=telemetry.total_macs,
            executed_macs=telemetry.executed_macs,
            skipped_macs=telemetry.skipped_macs,
            dram_reads=telemetry.dram_reads,
            sram_reads=telemetry.sram_reads,
            mac_energy_pj=mac_energy_pj,
            sram_energy_pj=sram_energy_pj,
            dram_energy_pj=dram_energy_pj,
            total_energy_pj=total_energy_pj,
            operational_intensity=operational_intensity,
            ridge_point=self.ridge_point,
            bottleneck=bottleneck,
            execution_time_ms=telemetry.execution_time_ms,
            dataflow_notes=telemetry.dataflow_notes,
        )

    def annotate_verdicts(self, results: List[ProfileResult]) -> List[ProfileResult]:
        """
        Compare every architecture against the GPU baseline for each workload
        and attach a concise, presentation-ready Architectural Verdict.
        """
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
                dram_share = (r.dram_energy_pj / r.total_energy_pj) * 100.0
                r.architectural_verdict = f"Baseline ({dram_share:.0f}% DRAM energy)"
            elif r.engine_name.startswith("TPU"):
                if savings_pct >= 0:
                    r.architectural_verdict = f"TPU saved {savings_pct:.1f}% energy via VMEM reuse"
                else:
                    r.architectural_verdict = f"TPU used {abs(savings_pct):.1f}% more energy (spill)"
            elif r.engine_name.startswith("NPU"):
                if r.skipped_macs > 0 and savings_pct >= 5.0:
                    r.architectural_verdict = (
                        f"NPU saved {savings_pct:.1f}% energy via zero-skipping"
                    )
                elif savings_pct >= 0:
                    r.architectural_verdict = f"NPU saved {savings_pct:.1f}% energy (dense tensor)"
                else:
                    r.architectural_verdict = f"NPU used {abs(savings_pct):.1f}% more energy (bitmap OH)"
            elif r.engine_name.startswith("IPU"):
                if savings_pct >= 0:
                    r.architectural_verdict = f"IPU saved {savings_pct:.1f}% energy via BSP exchange"
                else:
                    r.architectural_verdict = f"IPU used {abs(savings_pct):.1f}% more energy (spill)"

        return results
