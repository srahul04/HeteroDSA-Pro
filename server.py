"""
HeteroDSA-Pro: Interactive Web API & Dashboard Server
=====================================================

Serves the master's-level interactive Computer Architecture workbench at
``http://127.0.0.1:8000`` using FastAPI + Uvicorn.

Endpoints:
    - GET  /              : Interactive single-page dashboard UI
    - GET  /api/health    : Backend & compute device telemetry
    - GET  /api/defaults  : Default H&P Ch. 7 hardware configuration
    - POST /api/simulate  : Run full 4x4 simulation with custom hardware/workload knobs
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from config import DEFAULT_CONFIG, HardwareConfig
from hardware_engines import build_all_engines
from main import select_device
from profiler import ProfileResult, RooflineProfiler
from workloads import HAS_TORCH, build_all_workloads

if HAS_TORCH:
    import torch
else:  # pragma: no cover
    torch = None  # type: ignore[assignment]

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="HeteroDSA-Pro",
    description="Heterogeneous Domain-Specific Architecture Profiler (H&P Ch. 7 - Audited Edition)",
    version="2.0.0",
)


class SimulationRequest(BaseModel):
    mac_pj: float = Field(default=DEFAULT_CONFIG.MAC_PJ, ge=0.05, le=100.0)
    sram_read_pj: float = Field(default=DEFAULT_CONFIG.SRAM_READ_PJ, ge=0.05, le=100.0)
    dram_read_pj: float = Field(default=DEFAULT_CONFIG.DRAM_READ_PJ, ge=1.0, le=1000.0)
    hbm_bandwidth_gbps: float = Field(default=DEFAULT_CONFIG.HBM_BANDWIDTH_GBPS, ge=100.0, le=10000.0)
    sram_bandwidth_gbps: float = Field(default=DEFAULT_CONFIG.SRAM_BANDWIDTH_GBPS, ge=500.0, le=50000.0)
    peak_throughput_tflops: float = Field(default=DEFAULT_CONFIG.PEAK_THROUGHPUT_GFLOPS / 1000.0, ge=5.0, le=2000.0)
    gpu_l2_mib: float = Field(default=DEFAULT_CONFIG.GPU_L2_CACHE_BYTES / (1024 ** 2), ge=1.0, le=256.0)
    tpu_vmem_mib: float = Field(default=DEFAULT_CONFIG.TPU_VMEM_CAPACITY_BYTES / (1024 ** 2), ge=1.0, le=256.0)
    ipu_tile_count: int = Field(default=DEFAULT_CONFIG.IPU_TILE_COUNT, ge=64, le=4096)
    npu_metadata_overhead_pct: float = Field(default=DEFAULT_CONFIG.NPU_METADATA_OVERHEAD_RATIO * 100.0, ge=0.0, le=25.0)
    gnn_sparsity: float = Field(default=0.80, ge=0.0, le=0.99)
    run_real_kernel: bool = Field(default=False)


# Cache default workloads for instant interactive what-if parameter sweeps
_DEVICE = select_device()
_WORKLOAD_CACHE: Dict[float, List[Any]] = {}


def _get_workloads(sparsity: float) -> List[Any]:
    key = round(float(sparsity), 2)
    if key not in _WORKLOAD_CACHE:
        if len(_WORKLOAD_CACHE) > 8:
            _WORKLOAD_CACHE.clear()
        _WORKLOAD_CACHE[key] = build_all_workloads(_DEVICE, gnn_sparsity=key)
    return _WORKLOAD_CACHE[key]


def _device_info() -> Dict[str, Any]:
    if HAS_TORCH and isinstance(_DEVICE, torch.device) and _DEVICE.type == "cuda":
        return {
            "backend": "pytorch",
            "device": str(_DEVICE),
            "label": f"{torch.cuda.get_device_name(_DEVICE)} (PyTorch {torch.__version__}, CUDA {torch.version.cuda})",
            "has_cuda": True,
        }
    if HAS_TORCH:
        return {
            "backend": "pytorch",
            "device": "cpu",
            "label": f"CPU (PyTorch {torch.__version__})",
            "has_cuda": False,
        }
    return {
        "backend": "numpy",
        "device": "cpu",
        "label": f"CPU Fallback (NumPy {np.__version__}; PyTorch not installed)",
        "has_cuda": False,
    }


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "device": _device_info()}


@app.get("/api/defaults")
def defaults() -> Dict[str, Any]:
    return {
        "config": DEFAULT_CONFIG.to_dict(),
        "device": _device_info(),
    }


@app.post("/api/simulate")
def simulate(req: SimulationRequest) -> JSONResponse:
    # Build custom HardwareConfig from UI slider values
    cfg = HardwareConfig(
        MAC_PJ=req.mac_pj,
        SRAM_READ_PJ=req.sram_read_pj,
        SRAM_WRITE_PJ=req.sram_read_pj,
        DRAM_READ_PJ=req.dram_read_pj,
        DRAM_WRITE_PJ=req.dram_read_pj,
        HBM_BANDWIDTH_GBPS=req.hbm_bandwidth_gbps,
        SRAM_BANDWIDTH_GBPS=req.sram_bandwidth_gbps,
        PEAK_THROUGHPUT_GFLOPS=req.peak_throughput_tflops * 1000.0,
        GPU_L2_CACHE_BYTES=int(req.gpu_l2_mib * 1024 * 1024),
        TPU_VMEM_CAPACITY_BYTES=int(req.tpu_vmem_mib * 1024 * 1024),
        NPU_METADATA_OVERHEAD_RATIO=req.npu_metadata_overhead_pct / 100.0,
        IPU_TILE_COUNT=req.ipu_tile_count,
    )

    workloads = _get_workloads(req.gnn_sparsity)
    engines = build_all_engines(_DEVICE, config=cfg)
    profiler = RooflineProfiler(cfg)

    # Run all 4 workloads across all 4 engines and collect Roofline + Audit metrics
    all_results: List[ProfileResult] = []
    workload_meta: List[Dict[str, Any]] = []
    for wl in workloads:
        workload_meta.append(
            {
                "name": wl.name,
                "category": wl.category,
                "description": wl.description,
                "operation_type": wl.operation_type,
                "nominal_macs": wl.nominal_macs,
                "flops_per_mac": wl.flops_per_mac,
                "total_flops": wl.total_flops,
                "input_bytes": wl.input_bytes,
                "weight_bytes": wl.weight_bytes,
                "output_bytes": wl.output_bytes,
                "total_footprint_bytes": wl.total_footprint_bytes,
                "compulsory_miss_bytes": wl.compulsory_miss_bytes,
                "theoretical_max_oi": wl.theoretical_max_oi,
                "reuse_factor": wl.reuse_factor,
                "sparsity_a": wl.sparsity_a,
                "sparsity_b": wl.sparsity_b,
                "unique_rows": wl.unique_rows,
            }
        )
        for eng in engines:
            telemetry = eng.execute(wl, run_real_kernel=req.run_real_kernel)
            all_results.append(profiler.profile(telemetry))

    profiler.annotate_verdicts(all_results)
    audit = profiler.audit_invariants(all_results)

    grouped: Dict[str, List[ProfileResult]] = defaultdict(list)
    for r in all_results:
        grouped[r.workload_name].append(r)

    # Identify the lowest-energy winning architecture per workload
    winners = []
    for wl_name, group in grouped.items():
        winner = min(group, key=lambda x: x.total_energy_pj)
        gpu = next((x for x in group if x.engine_name.startswith("GPU")), winner)
        reduction = (1.0 - winner.total_energy_pj / max(1e-9, gpu.total_energy_pj)) * 100.0
        winners.append(
            {
                "workload_name": wl_name,
                "winner_engine": winner.engine_name,
                "winner_energy_pj": winner.total_energy_pj,
                "gpu_energy_pj": gpu.total_energy_pj,
                "savings_pct_vs_gpu": reduction,
                "dram_energy_share_pct": winner.dram_energy_share_pct,
                "pj_per_mac": winner.pj_per_mac,
                "operational_intensity": winner.operational_intensity,
                "bottleneck": winner.bottleneck,
            }
        )

    return JSONResponse(
        {
            "config": cfg.to_dict(),
            "device": _device_info(),
            "workloads": workload_meta,
            "results": [r.to_dict() for r in all_results],
            "winners": winners,
            "audit": audit,
        }
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
