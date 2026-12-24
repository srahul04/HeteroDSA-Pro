# HeteroDSA-Pro

A Domain-Specific Architecture (DSA) profiler, mathematical auditor, and interactive Roofline workbench based on Hennessy & Patterson (*Computer Architecture: A Quantitative Approach*, 6th ed., Chapter 7).

It compares **4 AI workloads x 4 accelerator paradigms** (GPU, TPU, NPU, IPU) using real **PyTorch CUDA** kernels (with automatic NumPy fallback), analytical energy/memory models, and 16 formal conservation-law checks.

## Key Concepts
- **150:1 Energy Gap**: `MAC = 1.0 pJ`, `SRAM/VMEM = 1.0 pJ`, `DRAM = 150.0 pJ` (per 4B word, aligned with Horowitz 2014).
- **Roofline Model**: `HBM = 1500 GB/s`, `SRAM = 5000 GB/s`, `Peak = 100 TFLOP/s` -> HBM ridge point = **66.67 FLOPs/B**.
- **Architectures**:
  - **GPU (Dense SIMT)**: 24 MiB L2 cache, dense execution with capacity-spill refills.
  - **TPU (Systolic WS)**: 128x128 MXU + 24 MiB VMEM, weight-stationary reuse.
  - **NPU (Zero-Skip)**: 16 MiB SRAM + 2% metadata overhead, per-operand zero skipping.
  - **IPU (BSP Exchange)**: 1472 tiles x 624 KiB (~897 MiB SRAM), Compute -> Sync -> Exchange.

## Verified Results (RTX 3050 Laptop GPU, PyTorch 2.6.0+cu124)

| Workload | Best Engine | Total Energy | vs. GPU | pJ / MAC | OI (FLOP/B) | Regime | CUDA Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **CNN_Dense (Conv2D)** | TPU (Systolic WS) | `5.98 G pJ` | -26.8% | 1.62 | 190.54 | Compute-Bound | 1.49 ms |
| **LLM_Attention (Q@K^T)** | TPU (Systolic WS) | `8.95 G pJ` | -32.3% | 4.17 | 25.60 | Memory-Bound | 1.47 ms |
| **GNN_Sparse (80% Zero)** | NPU (Zero-Skip) | `1.03 G pJ` | -78.0% | 0.48 | 71.00 | Compute-Bound | 1.32 ms |
| **DLRM_Embedding (Gather)** | TPU (Systolic WS) | `2.30 G pJ` | -4.0% | 136.97 | 0.28 | Memory-Bound | 1.65 ms |

Formal audit status: **PASS (16/16 invariants)** | Unit tests: **PASS (9/9)**.

---

## Professor's Note
First, download the project using either **Git** or **ZIP**:
- **Git Clone:** `git clone https://github.com/srahul04/HeteroDSA-Pro.git` then `cd HeteroDSA-Pro`
- **ZIP Download (if Git fails):** Click the green **Code -> Download ZIP** button on GitHub, extract it, and open a terminal inside the extracted folder.

After you are inside the project folder, choose one way to run it:
1. **Docker (Recommended):** Start Docker Desktop, run `docker compose up --build`, and open `http://localhost:8000` (if port `8000` is busy, run `docker run --rm -p 8080:8000 heterodsa-pro` and open `http://localhost:8080`).
2. **Local Python:** Run `pip install -r requirements.txt`, then run `python server.py` (or double-click `run_ui.bat` on Windows) and open `http://127.0.0.1:8000`.
3. **CLI Mode (no browser):** Run `python main.py --audit` locally or `docker run --rm heterodsa-pro python main.py --audit --no-kernel` in Docker.

---

## Step-by-Step Execution

### Option A: Run with Docker (Easiest, No Setup Needed)
Requires Docker Desktop installed and running.

```powershell
# 1. Clone repo
git clone https://github.com/srahul04/HeteroDSA-Pro.git
cd HeteroDSA-Pro

# 2. Build and start Web UI
docker compose up --build
```
*(Or without compose: `docker build -t heterodsa-pro .` then `docker run --rm -p 8000:8000 heterodsa-pro`)*

```powershell
# 3. Open in browser
# http://localhost:8000

# 4. Optional: run CLI audit & tests inside Docker
docker run --rm heterodsa-pro python main.py --audit
docker run --rm heterodsa-pro python -m unittest discover -s tests -v
```

### Option B: Run Locally with Python

```powershell
# 1. Clone repo
git clone https://github.com/srahul04/HeteroDSA-Pro.git
cd HeteroDSA-Pro

# 2. Install dependencies
pip install -r requirements.txt

# 3. Optional: enable NVIDIA CUDA GPU timing
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 4. Start Web UI (or double-click run_ui.bat on Windows)
python server.py
# Open http://127.0.0.1:8000

# 5. Run CLI profiler + formal 16/16 audit
python main.py --audit

# 6. Run automated verification tests
python -m unittest discover -s tests -v
```

---

## Project Files (Commented)
- `config.py`: Hardware constants and `HardwareConfig` dataclass.
- `workloads.py`: CNN, LLM Attention, GNN Sparse, and DLRM Embedding generators (PyTorch + NumPy fallback).
- `hardware_engines.py`: GPU, TPU, NPU, and IPU simulators.
- `profiler.py`: Energy, Roofline, and formal invariant audit engine.
- `main.py`: CLI profiler (`--audit`, `--json`, `--sparsity`, `--no-kernel`).
- `server.py` + `static/index.html`: FastAPI backend and interactive 3-step Web UI.
- `tests/test_verification.py`: 9 unit tests covering geometry, conservation, and monotonicity.
- `Dockerfile`, `docker-compose.yml`, `.dockerignore`: Containerized reproducible execution.
- `step-by-step.doc`: Printable submission walkthrough document.
- `run_ui.bat`: One-click Windows launcher.

## Key Audit Fixes
- Enforced compulsory-miss lower bound (`>= 1.0x unique_rows`) in `IPUBSPEngine` for DLRM cold starts.
- Split `dram_reads` / `dram_writes` and `sram_reads` / `sram_writes` explicitly.
- Removed spurious GPU L2 refills when working set fits inside L2 cache.
- Tracked per-operand sparsity (`sparsity_a`, `sparsity_b`) in `NPUSparseEngine`.
- Corrected DLRM embedding reduction to `1 FLOP/element` (add, not FMA).
- Added CUDA warmup + sync before kernel timing.

> Note: Kernel timings (`ms`) are real PyTorch/CUDA measurements when PyTorch CUDA is installed. Memory and energy counters are analytical H&P Ch. 7 models, not cycle-accurate RTL traces.
