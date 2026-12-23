"""
HeteroDSA-Pro: Hardware Constants & Roofline Parameters
=======================================================

This module defines the fundamental microarchitectural energy, bandwidth, and
capacity constants grounded in Hennessy & Patterson, *Computer Architecture:
A Quantitative Approach* (6th ed.), Chapter 7: *Domain-Specific Architectures*.

Key Theoretical Anchor — The Energy Gap (Von Neumann Bottleneck):
----------------------------------------------------------------
In modern CMOS technologies, moving data from off-chip DRAM consumes roughly
two orders of magnitude more energy than performing an arithmetic Multiply-
Accumulate (MAC) operation on-chip:

    - 1 MAC operation (FP16/INT8/FP32 modeled baseline):   1.0 pJ
    - 1 SRAM / VMEM / Scratchpad read:                     1.0 pJ
    - 1 Off-chip DRAM / HBM read:                        150.0 pJ

This 150:1 "Energy Gap" ratio explains why Domain-Specific Architectures (DSAs)
such as TPUs, NPUs, and IPUs focus primarily on *minimizing off-chip DRAM
traffic* through spatial data reuse, sparsity exploitation, and massive
distributed on-chip SRAM rather than merely adding more arithmetic units.
"""

from __future__ import annotations


class HardwareConstants:
    """Immutable hardware energy, bandwidth, and capacity constants for simulation."""

    # ------------------------------------------------------------------
    # Hennessy & Patterson Chapter 7 Energy Metrics (pico-Joules, pJ)
    # ------------------------------------------------------------------
    MAC_PJ: float = 1.0
    SRAM_READ_PJ: float = 1.0
    DRAM_READ_PJ: float = 150.0

    # Energy Gap Ratio: How many MAC operations equal one DRAM read in energy
    ENERGY_GAP_RATIO: float = DRAM_READ_PJ / MAC_PJ  # 150.0x

    # ------------------------------------------------------------------
    # Roofline Memory Bandwidth & Compute Ceilings
    # ------------------------------------------------------------------
    HBM_BANDWIDTH_GBPS: float = 1500.0   # Off-chip HBM/GDDR-class bandwidth (GB/s)
    SRAM_BANDWIDTH_GBPS: float = 5000.0  # On-chip SRAM/VMEM aggregate bandwidth (GB/s)

    # Peak nominal throughput used for Roofline ridge-point classification.
    # 100 TOPS (100,000 GOPS) / 1,500 GB/s = 66.67 Ops/Byte (HBM ridge point).
    PEAK_THROUGHPUT_GOPS: float = 100_000.0

    # Default element widths (bytes)
    BYTES_PER_ELEMENT_FP16: int = 2
    BYTES_PER_ELEMENT_FP32: int = 4

    # ------------------------------------------------------------------
    # Architecture-Specific Microarchitectural Parameters
    # ------------------------------------------------------------------
    # GPU (modeled on RTX 4050 Ada-class memory hierarchy)
    GPU_L2_CACHE_BYTES: int = 24 * 1024 * 1024          # 24 MiB L2 cache
    GPU_SM_SHARED_MEM_BYTES: int = 128 * 1024           # 128 KiB per SM

    # TPU (Systolic Array with Weight-Stationary VMEM)
    TPU_SYSTOLIC_DIM: int = 128                         # 128x128 MXU (16,384 MACs/cycle)
    TPU_VMEM_CAPACITY_BYTES: int = 24 * 1024 * 1024     # 24 MiB unified VMEM/SRAM buffer

    # NPU (Zero-Skipping Sparse Engine, Slide 57)
    NPU_SRAM_CAPACITY_BYTES: int = 16 * 1024 * 1024     # 16 MiB on-chip activation/weight SRAM
    NPU_METADATA_OVERHEAD_RATIO: float = 0.02           # ~2% index/bitmap read overhead

    # IPU (Bulk Synchronous Parallel Multi-Tile Architecture)
    IPU_TILE_COUNT: int = 1472                          # Colossus MK2-class tile count
    IPU_TILE_SRAM_BYTES: int = 624 * 1024               # 624 KiB SRAM per tile
    IPU_TOTAL_SRAM_BYTES: int = IPU_TILE_COUNT * IPU_TILE_SRAM_BYTES  # ~897 MiB total SRAM
    IPU_EXCHANGE_ENERGY_PJ: float = SRAM_READ_PJ        # On-chip tile-to-tile SRAM exchange

    @classmethod
    def ridge_point_hbm(cls) -> float:
        """
        Compute the Roofline Ridge Point for off-chip HBM/DRAM (Ops/Byte).

        Workloads with Operational Intensity < ridge_point_hbm() are
        **Memory-Bound**; those >= ridge_point_hbm() are **Compute-Bound**.
        """
        return cls.PEAK_THROUGHPUT_GOPS / cls.HBM_BANDWIDTH_GBPS

    @classmethod
    def ridge_point_sram(cls) -> float:
        """Compute the Roofline Ridge Point for on-chip SRAM/VMEM (Ops/Byte)."""
        return cls.PEAK_THROUGHPUT_GOPS / cls.SRAM_BANDWIDTH_GBPS

    @classmethod
    def summary(cls) -> str:
        """Return a concise academic summary of the modeled hardware constants."""
        return (
            f"Energy: MAC={cls.MAC_PJ:.1f} pJ | SRAM/VMEM={cls.SRAM_READ_PJ:.1f} pJ | "
            f"DRAM={cls.DRAM_READ_PJ:.1f} pJ | Energy Gap={cls.ENERGY_GAP_RATIO:.0f}:1\n"
            f"Bandwidth: HBM={cls.HBM_BANDWIDTH_GBPS:.0f} GB/s | "
            f"SRAM={cls.SRAM_BANDWIDTH_GBPS:.0f} GB/s | "
            f"Peak={cls.PEAK_THROUGHPUT_GOPS / 1000:.0f} TOPS | "
            f"HBM Ridge={cls.ridge_point_hbm():.2f} Ops/B"
        )
