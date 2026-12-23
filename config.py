"""
HeteroDSA-Pro: Hardware Constants & Roofline Parameters
=======================================================

This module defines the fundamental microarchitectural energy, bandwidth, and
capacity constants grounded in Hennessy & Patterson, *Computer Architecture:
A Quantitative Approach* (6th ed.), Chapter 7: *Domain-Specific Architectures*,
and Horowitz (*Computing's Energy Problem*, ISSCC 2014).

Key Theoretical Anchor - The Energy Gap (Von Neumann Bottleneck):
----------------------------------------------------------------
In modern CMOS technologies, moving data from off-chip DRAM consumes roughly
two orders of magnitude more energy than performing an arithmetic Multiply-
Accumulate (MAC) operation on-chip:

    - 1 MAC operation (normalized DSA baseline):             1.0 pJ
    - 1 SRAM / VMEM / Scratchpad read or write (4B word):    1.0 pJ
    - 1 Off-chip DRAM / HBM read or write (4B word):       150.0 pJ
      (≈ 4.7 pJ/bit for 32-bit FP32, matching Horowitz's 5-20 pJ/bit DRAM range)

This 150:1 "Energy Gap" ratio explains why Domain-Specific Architectures (DSAs)
such as TPUs, NPUs, and IPUs focus primarily on *minimizing off-chip DRAM
traffic* through spatial data reuse, sparsity exploitation, and massive
distributed on-chip SRAM rather than merely adding more arithmetic units.

Audit Note on Roofline Units:
-----------------------------
In ``RooflineProfiler``, Operational Intensity (OI) is computed in
**FLOPs/Byte** (2 FLOPs per MAC, 1 FLOP per pure addition/reduction).
Therefore, peak throughput is explicitly named ``PEAK_THROUGHPUT_GFLOPS``
(100,000 GFLOP/s = 100 TFLOP/s = 50 TMAC/s for FMAs). The legacy alias
``PEAK_THROUGHPUT_GOPS`` is preserved for backward compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict


@dataclass(frozen=True)
class HardwareConfig:
    """Immutable, instantiable hardware configuration for sensitivity sweeps and UI."""

    # Hennessy & Patterson Chapter 7 / Horowitz Energy Metrics (pJ per op / per 4B word)
    MAC_PJ: float = 1.0
    SRAM_READ_PJ: float = 1.0
    SRAM_WRITE_PJ: float = 1.0
    DRAM_READ_PJ: float = 150.0
    DRAM_WRITE_PJ: float = 150.0

    # Roofline Memory Bandwidth & Compute Ceilings
    HBM_BANDWIDTH_GBPS: float = 1500.0      # Off-chip HBM/GDDR-class bandwidth (GB/s)
    SRAM_BANDWIDTH_GBPS: float = 5000.0     # On-chip SRAM/VMEM aggregate bandwidth (GB/s)
    PEAK_THROUGHPUT_GFLOPS: float = 100_000.0  # 100 TFLOP/s (= 50 TMAC/s FMA)

    # Default element widths (bytes)
    BYTES_PER_ELEMENT_FP16: int = 2
    BYTES_PER_ELEMENT_FP32: int = 4

    # Architecture-Specific Microarchitectural Parameters
    GPU_L2_CACHE_BYTES: int = 24 * 1024 * 1024           # 24 MiB L2 cache
    GPU_SM_SHARED_MEM_BYTES: int = 128 * 1024            # 128 KiB per SM

    TPU_SYSTOLIC_DIM: int = 128                          # 128x128 MXU (16,384 MACs/cycle)
    TPU_VMEM_CAPACITY_BYTES: int = 24 * 1024 * 1024      # 24 MiB unified VMEM/SRAM buffer

    NPU_SRAM_CAPACITY_BYTES: int = 16 * 1024 * 1024      # 16 MiB on-chip activation/weight SRAM
    NPU_METADATA_OVERHEAD_RATIO: float = 0.02            # ~2% index/bitmap read overhead

    IPU_TILE_COUNT: int = 1472                           # Colossus MK2-class tile count
    IPU_TILE_SRAM_BYTES: int = 624 * 1024                # 624 KiB SRAM per tile
    IPU_EXCHANGE_ENERGY_PJ: float = 1.0                  # On-chip tile-to-tile SRAM exchange

    @property
    def ENERGY_GAP_RATIO(self) -> float:
        return self.DRAM_READ_PJ / max(1e-9, self.MAC_PJ)

    @property
    def PEAK_THROUGHPUT_GOPS(self) -> float:
        return self.PEAK_THROUGHPUT_GFLOPS

    @property
    def IPU_TOTAL_SRAM_BYTES(self) -> int:
        return self.IPU_TILE_COUNT * self.IPU_TILE_SRAM_BYTES

    def ridge_point_hbm(self) -> float:
        """HBM/DRAM Roofline Ridge Point in FLOPs/Byte."""
        return self.PEAK_THROUGHPUT_GFLOPS / max(1e-9, self.HBM_BANDWIDTH_GBPS)

    def ridge_point_sram(self) -> float:
        """On-chip SRAM/VMEM Roofline Ridge Point in FLOPs/Byte."""
        return self.PEAK_THROUGHPUT_GFLOPS / max(1e-9, self.SRAM_BANDWIDTH_GBPS)

    def dram_energy_per_byte_pj(self, read: bool = True) -> float:
        """Scale DRAM energy per byte relative to the 4-byte FP32 reference word."""
        base = self.DRAM_READ_PJ if read else self.DRAM_WRITE_PJ
        return base / float(self.BYTES_PER_ELEMENT_FP32)

    def sram_energy_per_byte_pj(self, read: bool = True) -> float:
        """Scale SRAM energy per byte relative to the 4-byte FP32 reference word."""
        base = self.SRAM_READ_PJ if read else self.SRAM_WRITE_PJ
        return base / float(self.BYTES_PER_ELEMENT_FP32)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["ENERGY_GAP_RATIO"] = self.ENERGY_GAP_RATIO
        d["IPU_TOTAL_SRAM_BYTES"] = self.IPU_TOTAL_SRAM_BYTES
        d["HBM_RIDGE_POINT"] = self.ridge_point_hbm()
        d["SRAM_RIDGE_POINT"] = self.ridge_point_sram()
        return d

    def summary(self) -> str:
        """Return a concise academic summary of the modeled hardware constants."""
        return (
            f"Energy: MAC={self.MAC_PJ:.1f} pJ | SRAM/VMEM={self.SRAM_READ_PJ:.1f} pJ | "
            f"DRAM={self.DRAM_READ_PJ:.1f} pJ | Energy Gap={self.ENERGY_GAP_RATIO:.0f}:1\n"
            f"Bandwidth: HBM={self.HBM_BANDWIDTH_GBPS:.0f} GB/s | "
            f"SRAM={self.SRAM_BANDWIDTH_GBPS:.0f} GB/s | "
            f"Peak={self.PEAK_THROUGHPUT_GFLOPS / 1000:.0f} TFLOP/s | "
            f"HBM Ridge={self.ridge_point_hbm():.2f} FLOPs/B"
        )


DEFAULT_CONFIG = HardwareConfig()


class HardwareConstants:
    """Static namespace facade over ``DEFAULT_CONFIG`` for backward compatibility."""

    MAC_PJ: float = DEFAULT_CONFIG.MAC_PJ
    SRAM_READ_PJ: float = DEFAULT_CONFIG.SRAM_READ_PJ
    SRAM_WRITE_PJ: float = DEFAULT_CONFIG.SRAM_WRITE_PJ
    DRAM_READ_PJ: float = DEFAULT_CONFIG.DRAM_READ_PJ
    DRAM_WRITE_PJ: float = DEFAULT_CONFIG.DRAM_WRITE_PJ

    ENERGY_GAP_RATIO: float = DEFAULT_CONFIG.ENERGY_GAP_RATIO

    HBM_BANDWIDTH_GBPS: float = DEFAULT_CONFIG.HBM_BANDWIDTH_GBPS
    SRAM_BANDWIDTH_GBPS: float = DEFAULT_CONFIG.SRAM_BANDWIDTH_GBPS
    PEAK_THROUGHPUT_GFLOPS: float = DEFAULT_CONFIG.PEAK_THROUGHPUT_GFLOPS
    PEAK_THROUGHPUT_GOPS: float = DEFAULT_CONFIG.PEAK_THROUGHPUT_GOPS

    BYTES_PER_ELEMENT_FP16: int = DEFAULT_CONFIG.BYTES_PER_ELEMENT_FP16
    BYTES_PER_ELEMENT_FP32: int = DEFAULT_CONFIG.BYTES_PER_ELEMENT_FP32

    GPU_L2_CACHE_BYTES: int = DEFAULT_CONFIG.GPU_L2_CACHE_BYTES
    GPU_SM_SHARED_MEM_BYTES: int = DEFAULT_CONFIG.GPU_SM_SHARED_MEM_BYTES

    TPU_SYSTOLIC_DIM: int = DEFAULT_CONFIG.TPU_SYSTOLIC_DIM
    TPU_VMEM_CAPACITY_BYTES: int = DEFAULT_CONFIG.TPU_VMEM_CAPACITY_BYTES

    NPU_SRAM_CAPACITY_BYTES: int = DEFAULT_CONFIG.NPU_SRAM_CAPACITY_BYTES
    NPU_METADATA_OVERHEAD_RATIO: float = DEFAULT_CONFIG.NPU_METADATA_OVERHEAD_RATIO

    IPU_TILE_COUNT: int = DEFAULT_CONFIG.IPU_TILE_COUNT
    IPU_TILE_SRAM_BYTES: int = DEFAULT_CONFIG.IPU_TILE_SRAM_BYTES
    IPU_TOTAL_SRAM_BYTES: int = DEFAULT_CONFIG.IPU_TOTAL_SRAM_BYTES
    IPU_EXCHANGE_ENERGY_PJ: float = DEFAULT_CONFIG.IPU_EXCHANGE_ENERGY_PJ

    @classmethod
    def ridge_point_hbm(cls) -> float:
        return cls.PEAK_THROUGHPUT_GFLOPS / cls.HBM_BANDWIDTH_GBPS

    @classmethod
    def ridge_point_sram(cls) -> float:
        return cls.PEAK_THROUGHPUT_GFLOPS / cls.SRAM_BANDWIDTH_GBPS

    @classmethod
    def to_config(cls) -> HardwareConfig:
        return HardwareConfig(
            MAC_PJ=cls.MAC_PJ,
            SRAM_READ_PJ=cls.SRAM_READ_PJ,
            SRAM_WRITE_PJ=cls.SRAM_WRITE_PJ,
            DRAM_READ_PJ=cls.DRAM_READ_PJ,
            DRAM_WRITE_PJ=cls.DRAM_WRITE_PJ,
            HBM_BANDWIDTH_GBPS=cls.HBM_BANDWIDTH_GBPS,
            SRAM_BANDWIDTH_GBPS=cls.SRAM_BANDWIDTH_GBPS,
            PEAK_THROUGHPUT_GFLOPS=cls.PEAK_THROUGHPUT_GFLOPS,
            BYTES_PER_ELEMENT_FP16=cls.BYTES_PER_ELEMENT_FP16,
            BYTES_PER_ELEMENT_FP32=cls.BYTES_PER_ELEMENT_FP32,
            GPU_L2_CACHE_BYTES=cls.GPU_L2_CACHE_BYTES,
            GPU_SM_SHARED_MEM_BYTES=cls.GPU_SM_SHARED_MEM_BYTES,
            TPU_SYSTOLIC_DIM=cls.TPU_SYSTOLIC_DIM,
            TPU_VMEM_CAPACITY_BYTES=cls.TPU_VMEM_CAPACITY_BYTES,
            NPU_SRAM_CAPACITY_BYTES=cls.NPU_SRAM_CAPACITY_BYTES,
            NPU_METADATA_OVERHEAD_RATIO=cls.NPU_METADATA_OVERHEAD_RATIO,
            IPU_TILE_COUNT=cls.IPU_TILE_COUNT,
            IPU_TILE_SRAM_BYTES=cls.IPU_TILE_SRAM_BYTES,
            IPU_EXCHANGE_ENERGY_PJ=cls.IPU_EXCHANGE_ENERGY_PJ,
        )

    @classmethod
    def summary(cls) -> str:
        return cls.to_config().summary()
