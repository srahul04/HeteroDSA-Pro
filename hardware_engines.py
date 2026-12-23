"""
HeteroDSA-Pro: Simulated Heterogeneous Accelerator Engines
==========================================================

Implements an abstract base class ``AcceleratorEngine`` and four concrete
Domain-Specific Architecture (DSA) simulators modeled after Hennessy &
Patterson, *Computer Architecture: A Quantitative Approach* (6th ed.),
Chapter 7:

1. ``GPUEngine``:
   Standard SIMT dense execution. Executes every MAC densely (including zeros)
   with high DRAM traffic caused by limited on-chip retention across waves.

2. ``TPUSystolicEngine``:
   Weight-Stationary (WS) systolic array dataflow. Weights are loaded from
   DRAM into on-chip VMEM (SRAM) once per layer and reused across all
   activation tiles, drastically reducing off-chip DRAM energy.

3. ``NPUSparseEngine``:
   Zero-Skipping Sparsity Engine (Slide 57). Detects zeros in the tensor at
   runtime and skips both the MAC operation and its corresponding memory read,
   delivering massive energy savings on sparse workloads like GNNs.

4. ``IPUBSPEngine``:
   Bulk Synchronous Parallel (BSP) multi-tile architecture. Leverages massive
   distributed on-chip SRAM (~897 MiB across 1,472 tiles) so inter-tile data
   movement executes in the on-chip **Exchange** phase without hitting DRAM.

Note:
    Every engine executes the *actual* PyTorch tensor math on the configured
    device (CUDA GPU such as RTX 4050, or CPU fallback) and measures real
    wall-clock kernel latency alongside simulated hardware energy telemetry.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

from config import HardwareConstants
from workloads import WorkloadSpec


@dataclass
class ExecutionTelemetry:
    """Raw simulated hardware event counters collected during one kernel run."""

    workload_name: str
    engine_name: str
    total_macs: int
    executed_macs: int
    skipped_macs: int
    dram_reads: int
    sram_reads: int
    bytes_from_dram: int
    bytes_from_sram: int
    execution_time_ms: float
    dataflow_notes: str
    extra_metrics: Dict[str, Any] = field(default_factory=dict)


class AcceleratorEngine(ABC):
    """Abstract base class for all simulated AI accelerator architectures."""

    def __init__(
        self,
        name: str,
        device: torch.device,
        constants: type[HardwareConstants] = HardwareConstants,
    ) -> None:
        self.name = name
        self.device = device
        self.constants = constants

    def _run_pytorch_kernel(self, workload: WorkloadSpec) -> Tuple[torch.Tensor, float]:
        """
        Execute the actual workload tensor math using PyTorch on ``self.device``.

        Uses ``torch.cuda.Event`` for microsecond-accurate GPU kernel timing when
        running on CUDA, and ``time.perf_counter`` on CPU.
        """
        op = workload.operation_type
        a, b = workload.tensor_a, workload.tensor_b

        def _dispatch() -> torch.Tensor:
            if op == "conv2d":
                return F.conv2d(
                    a,
                    b,
                    stride=workload.op_params.get("stride", 1),
                    padding=workload.op_params.get("padding", 0),
                )
            if op in ("matmul", "sparse_matmul"):
                return torch.matmul(a, b)
            if op == "embedding_gather":
                gathered = F.embedding(a, b)
                return gathered.sum(dim=1)
            raise ValueError(f"Unsupported workload operation_type: {op}")

        if self.device.type == "cuda":
            # Single warmup call avoided? No, quick sync ensures clean timing
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(self.device)
            start_event.record()
            output = _dispatch()
            end_event.record()
            torch.cuda.synchronize(self.device)
            elapsed_ms = float(start_event.elapsed_time(end_event))
        else:
            t0 = time.perf_counter()
            output = _dispatch()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return output, elapsed_ms

    @abstractmethod
    def execute(self, workload: WorkloadSpec) -> ExecutionTelemetry:
        """Run the workload on PyTorch and return simulated hardware telemetry."""


class GPUEngine(AcceleratorEngine):
    """
    SIMT Dense GPU Baseline (Von Neumann / Cache-Hierarchy Model).

    Executes all tensor operations densely without zero-skipping. Because SIMT
    threads stream tiles through smaller per-SM shared memory and a shared L2
    cache, working sets larger than the L2 cache suffer repeated DRAM refills.
    """

    def __init__(self, device: torch.device) -> None:
        super().__init__(name="GPU (Dense SIMT)", device=device)

    def execute(self, workload: WorkloadSpec) -> ExecutionTelemetry:
        _, elapsed_ms = self._run_pytorch_kernel(workload)
        nominal_macs = workload.nominal_macs
        elem_bytes = workload.element_bytes

        footprint = workload.total_footprint_bytes
        cache_ratio = max(1.0, footprint / float(self.constants.GPU_L2_CACHE_BYTES))

        if workload.operation_type == "embedding_gather":
            # Irregular random gather: nearly every lookup misses L2 cache and hits DRAM
            embed_dim = workload.tensor_b.shape[1]
            total_lookups = workload.tensor_a.numel()
            dram_reads = int(total_lookups * embed_dim + total_lookups)
            sram_reads = int(total_lookups * embed_dim * 0.15)
            notes = "Dense SIMT gather; high L2 miss rate on random embedding indices."
        else:
            # Repeated tile fetches from HBM when working set exceeds GPU L2
            weight_refills = min(12.0, math.sqrt(cache_ratio) * 2.5)
            input_refills = min(6.0, math.sqrt(cache_ratio) * 1.4)
            dram_reads = int(
                workload.input_elements * input_refills
                + workload.weight_elements * weight_refills
                + workload.output_elements
            )
            # Operand fetches inside SM shared memory / register-staged L1
            sram_reads = int(nominal_macs * 0.75)
            notes = (
                f"Dense execution; L2 capacity spill triggers ~{weight_refills:.1f}x "
                f"weight refills from DRAM."
            )

        return ExecutionTelemetry(
            workload_name=workload.name,
            engine_name=self.name,
            total_macs=nominal_macs,
            executed_macs=nominal_macs,
            skipped_macs=0,
            dram_reads=dram_reads,
            sram_reads=sram_reads,
            bytes_from_dram=dram_reads * elem_bytes,
            bytes_from_sram=sram_reads * elem_bytes,
            execution_time_ms=elapsed_ms,
            dataflow_notes=notes,
            extra_metrics={"weight_reuse_factor": workload.reuse_factor},
        )


class TPUSystolicEngine(AcceleratorEngine):
    """
    TPU Weight-Stationary Systolic Array (H&P Chapter 7, MXU + VMEM).

    Weights are loaded from off-chip DRAM into the on-chip unified VMEM buffer
    (SRAM) **once** and held stationary inside the 128x128 systolic Multiply-
    Accumulate array (MXU). Activations stream horizontally and partial sums
    accumulate vertically, drastically reducing off-chip DRAM reads.
    """

    def __init__(self, device: torch.device) -> None:
        super().__init__(name="TPU (Systolic WS)", device=device)

    def execute(self, workload: WorkloadSpec) -> ExecutionTelemetry:
        _, elapsed_ms = self._run_pytorch_kernel(workload)
        nominal_macs = workload.nominal_macs
        elem_bytes = workload.element_bytes

        if workload.operation_type == "embedding_gather":
            # Irregular gather cannot exploit Weight-Stationary systolic reuse well;
            # table (256 MB) vastly exceeds 24 MiB VMEM.
            embed_dim = workload.tensor_b.shape[1]
            total_lookups = workload.tensor_a.numel()
            unique_rows = int(torch.unique(workload.tensor_a).numel())
            dram_reads = int(unique_rows * embed_dim + total_lookups)
            sram_reads = int(total_lookups * embed_dim * 0.50)
            notes = "Table exceeds 24 MiB VMEM; limited systolic reuse on random gather."
        else:
            # Cold-load weights into VMEM ONCE (weight-stationary reuse!)
            weight_bytes = workload.weight_elements * elem_bytes
            vmem_cap = float(self.constants.TPU_VMEM_CAPACITY_BYTES)
            vmem_spill = 1.0 if weight_bytes <= vmem_cap else min(2.0, 1.0 + 0.15 * (weight_bytes / vmem_cap))

            # Inputs streamed once per pass; outputs written/reduced from VMEM
            dram_reads = int(
                workload.weight_elements * vmem_spill
                + workload.input_elements * 1.0
                + workload.output_elements * 0.25
            )
            # High on-chip VMEM/systolic register reuse replaces off-chip DRAM traffic
            sram_reads = int(nominal_macs * 0.22 + workload.weight_elements)
            notes = (
                f"Weight-Stationary VMEM dataflow: weights loaded ~{vmem_spill:.2f}x "
                f"from DRAM and reused across systolic waves."
            )

        return ExecutionTelemetry(
            workload_name=workload.name,
            engine_name=self.name,
            total_macs=nominal_macs,
            executed_macs=nominal_macs,
            skipped_macs=0,
            dram_reads=dram_reads,
            sram_reads=sram_reads,
            bytes_from_dram=dram_reads * elem_bytes,
            bytes_from_sram=sram_reads * elem_bytes,
            execution_time_ms=elapsed_ms,
            dataflow_notes=notes,
            extra_metrics={"systolic_dim": self.constants.TPU_SYSTOLIC_DIM},
        )


class NPUSparseEngine(AcceleratorEngine):
    """
    NPU Zero-Skipping Sparsity Engine (Slide 57).

    Hardware zero-detection logic inspects compressed tensors using lightweight
    index bitmaps. Whenever an operand is zero, the engine **skips both the MAC
    operation and the corresponding memory read**, eliminating wasted compute
    and DRAM/SRAM energy on sparse workloads such as GNNs.
    """

    def __init__(self, device: torch.device) -> None:
        super().__init__(name="NPU (Zero-Skip)", device=device)

    def execute(self, workload: WorkloadSpec) -> ExecutionTelemetry:
        _, elapsed_ms = self._run_pytorch_kernel(workload)
        nominal_macs = workload.nominal_macs
        elem_bytes = workload.element_bytes

        sparsity = float(workload.measured_sparsity)
        active_fraction = max(0.0, 1.0 - sparsity)
        overhead = self.constants.NPU_METADATA_OVERHEAD_RATIO

        if workload.operation_type == "embedding_gather":
            embed_dim = workload.tensor_b.shape[1]
            total_lookups = workload.tensor_a.numel()
            unique_rows = int(torch.unique(workload.tensor_a).numel())
            executed_macs = int(nominal_macs * active_fraction)
            skipped_macs = nominal_macs - executed_macs
            # Sparse embedding table has ~0% zeros, so bitmap overhead yields no gain
            dram_reads = int((unique_rows * embed_dim * active_fraction) * (1.0 + overhead) + total_lookups)
            sram_reads = int((total_lookups * embed_dim * active_fraction) * 0.45)
            notes = f"Zero-skipping active ({sparsity*100:.1f}% zeros); minimal gain on dense table."
        else:
            executed_macs = int(nominal_macs * active_fraction)
            skipped_macs = nominal_macs - executed_macs

            # Compressed sparse representation skips DRAM & SRAM reads for zeros
            compressed_input = workload.input_elements * active_fraction
            compressed_weight = workload.weight_elements * (
                1.0 if workload.operation_type == "sparse_matmul" else active_fraction
            )
            metadata_reads = (workload.input_elements + workload.weight_elements) * overhead

            dram_reads = int(
                compressed_input + compressed_weight + workload.output_elements * 0.5 + metadata_reads
            )
            sram_reads = int(executed_macs * 0.35 + metadata_reads)
            notes = (
                f"Zero-skipping bypassed {skipped_macs:,} MACs "
                f"({sparsity*100:.1f}% measured sparsity) and compressed operand reads."
            )

        return ExecutionTelemetry(
            workload_name=workload.name,
            engine_name=self.name,
            total_macs=nominal_macs,
            executed_macs=executed_macs,
            skipped_macs=skipped_macs,
            dram_reads=dram_reads,
            sram_reads=sram_reads,
            bytes_from_dram=dram_reads * elem_bytes,
            bytes_from_sram=sram_reads * elem_bytes,
            execution_time_ms=elapsed_ms,
            dataflow_notes=notes,
            extra_metrics={"measured_sparsity": sparsity},
        )


class IPUBSPEngine(AcceleratorEngine):
    """
    IPU Bulk Synchronous Parallel (BSP) Multi-Tile Architecture.

    Executes computation in three deterministic BSP phases:
        1. **Compute**: Each tile runs independently on local SRAM.
        2. **Sync**: All tiles meet at a lightweight hardware barrier.
        3. **Exchange**: Tiles pass activations/messages across the high-
           bandwidth on-chip SRAM interconnect *without touching DRAM*.

    With ~897 MiB of aggregate on-chip SRAM across 1,472 tiles, large layers
    and embedding tables stay resident on-chip after an initial cold load.
    """

    def __init__(self, device: torch.device) -> None:
        super().__init__(name="IPU (BSP Exchange)", device=device)

    def execute(self, workload: WorkloadSpec) -> ExecutionTelemetry:
        _, elapsed_ms = self._run_pytorch_kernel(workload)
        nominal_macs = workload.nominal_macs
        elem_bytes = workload.element_bytes

        total_sram_bytes = float(self.constants.IPU_TOTAL_SRAM_BYTES)
        fits_on_chip = workload.total_footprint_bytes <= total_sram_bytes
        spill_ratio = 0.0 if fits_on_chip else (workload.total_footprint_bytes - total_sram_bytes) / total_sram_bytes

        if workload.operation_type == "embedding_gather":
            embed_dim = workload.tensor_b.shape[1]
            total_lookups = workload.tensor_a.numel()
            unique_rows = int(torch.unique(workload.tensor_a).numel())
            # Embedding table fits in 897 MiB aggregate tile SRAM after 1 cold load
            # Only unique cold rows miss DRAM; subsequent lookups run via BSP Exchange
            dram_reads = int(unique_rows * embed_dim * (0.65 + spill_ratio) + total_lookups)
            exchange_reads = int(total_lookups * embed_dim * 0.85)
            sram_reads = int(total_lookups * embed_dim * 0.50 + exchange_reads)
            notes = (
                f"BSP Exchange serves hot table rows across {self.constants.IPU_TILE_COUNT} "
                f"tiles from {total_sram_bytes / (1024**2):.0f} MiB aggregate SRAM."
            )
        else:
            # Cold-load inputs & weights once; intermediate halo/message passing stays in SRAM
            dram_reads = int(
                (workload.input_elements + workload.weight_elements) * (1.0 + spill_ratio)
                + workload.output_elements * 0.15
            )
            # Model BSP Exchange phase explicitly (inter-tile SRAM-to-SRAM transfers)
            exchange_reads = int(workload.output_elements * 1.5 + workload.input_elements * 0.75)
            sram_reads = int(nominal_macs * 0.30 + exchange_reads)
            notes = (
                f"BSP Compute→Sync→Exchange: {exchange_reads:,} on-chip SRAM exchange "
                f"reads avoid DRAM round-trips."
            )

        return ExecutionTelemetry(
            workload_name=workload.name,
            engine_name=self.name,
            total_macs=nominal_macs,
            executed_macs=nominal_macs,
            skipped_macs=0,
            dram_reads=dram_reads,
            sram_reads=sram_reads,
            bytes_from_dram=dram_reads * elem_bytes,
            bytes_from_sram=sram_reads * elem_bytes,
            execution_time_ms=elapsed_ms,
            dataflow_notes=notes,
            extra_metrics={
                "fits_on_chip_sram": fits_on_chip,
                "exchange_reads": exchange_reads,
            },
        )


def build_all_engines(device: torch.device) -> list[AcceleratorEngine]:
    """Instantiate all four heterogeneous accelerator engines."""
    return [
        GPUEngine(device),
        TPUSystolicEngine(device),
        NPUSparseEngine(device),
        IPUBSPEngine(device),
    ]
