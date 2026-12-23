# HeteroDSA-Pro

A Domain-Specific Architecture (DSA) profiler, mathematical auditor, and interactive Roofline workbench based on Hennessy & Patterson (*Computer Architecture: A Quantitative Approach*, 6th ed., Chapter 7).

It compares **4 AI workloads x 4 accelerator paradigms** (GPU, TPU, NPU, IPU) using real **PyTorch CUDA** kernels (with automatic NumPy fallback), analytical energy/memory models, and formal conservation-law checks.

## Key Concepts Modeled
- **150:1 Energy Gap**: `MAC = 1.0 pJ`, `SRAM/VMEM = 1.0 pJ`, `DRAM = 150.0 pJ` (per 4B word, aligned with Horowitz 2014).
- **Roofline Model**: `HBM = 1500 GB/s`, `SRAM = 5000 GB/s`, `Peak = 100 TFLOP/s` -> HBM ridge point = **66.67 FLOPs/B**.
- **Architectures**:
  - **GPU (Dense SIMT)**: 24 MiB L2 cache, dense execution with capacity-spill refills.
  - **TPU (Systolic WS)**: 128x128 MXU + 24 MiB VMEM, weight-stationary reuse.
  - **NPU (Zero-Skip)**: 16 MiB SRAM + 2% metadata overhead, per-operand zero skipping.
  - **IPU (BSP Exchange)**: 1472 tiles x 624 KiB (~897 MiB SRAM), on-chip Compute -> Sync -> Exchange.

## Verified Results (RTX 3050 Laptop GPU, PyTorch 2.6.0+cu124)

| Workload | Best Engine | Total Energy | vs. GPU | pJ / MAC | OI (FLOP/B) | Regime | CUDA Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **CNN_Dense (Conv2D)** | TPU (Systolic WS) | `5.98 G pJ` | -26.8% | 1.62 | 190.54 | Compute-Bound | 1.49 ms |
| **LLM_Attention (Q@K^T)** | TPU (Systolic WS) | `8.95 G pJ` | -32.3% | 4.17 | 25.60 | Memory-Bound | 1.47 ms |
| **GNN_Sparse (80% Zero)** | NPU (Zero-Skip) | `1.03 G pJ` | -78.0% | 0.48 | 71.00 | Compute-Bound | 1.32 ms |
| **DLRM_Embedding (Gather)** | TPU (Systolic WS) | `2.30 G pJ` | -4.0% | 136.97 | 0.28 | Memory-Bound | 1.65 ms |

Formal audit status: **PASS (16/16 invariants)** (energy conservation, MAC conservation, compulsory-miss bound, Roofline consistency).

## Key Audit Fixes
- Enforced compulsory-miss lower bound (`>= 1.0x unique_rows`) in `IPUBSPEngine` for DLRM cold starts.
- Split `dram_reads` / `dram_writes` and `sram_reads` / `sram_writes` explicitly.
- Removed spurious GPU L2 refills when working set fits inside L2 cache.
- Tracked per-operand sparsity (`sparsity_a`, `sparsity_b`) in `NPUSparseEngine`.
- Corrected DLRM embedding reduction to `1 FLOP/element` (add, not FMA).
- Added CUDA warmup + sync before kernel timing.

## Project Structure
- `config.py`: Hardware constants and `HardwareConfig` dataclass.
- `workloads.py`: CNN, LLM Attention, GNN Sparse, and DLRM Embedding generators (PyTorch + NumPy).
- `hardware_engines.py`: GPU, TPU, NPU, and IPU simulators.
- `profiler.py`: Energy, Roofline, and formal invariant audit engine.
- `main.py`: CLI profiler (`--audit`, `--json`, `--sparsity`, `--no-kernel`).
- `server.py` + `static/index.html`: FastAPI server and interactive dashboard UI.
- `tests/test_verification.py`: Unit test suite covering geometry, conservation, and monotonicity.

## Setup & Usage

```powershell
# Install dependencies
pip install -r requirements.txt

# Optional: PyTorch with CUDA 12.4
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Run CLI profiler + formal audit
python main.py --audit

# Run interactive web UI at http://127.0.0.1:8000
python server.py

# Run verification tests
python -m unittest discover -s tests -v
```

> Note: Kernel timings (`ms`) are real PyTorch/CUDA measurements. Memory and energy counters are analytical H&P Ch. 7 models, not cycle-accurate RTL traces.
