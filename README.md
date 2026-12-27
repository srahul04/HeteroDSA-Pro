# HeteroDSA-Pro

Project details: A simple Computer Architecture project based on Hennessy & Patterson (6th ed., Chapter 7).

It compares four AI chip architectures (**GPU, TPU, NPU, and IPU**) on four workloads (**CNN, LLM Attention, Sparse GNN, and DLRM Embedding**). Doing one math operation takes `1 pJ`, while reading one number from DRAM takes `150 pJ`. This project shows how different chip designs cut that memory energy cost, checks all math with 16 automated rules, and gives you a live web UI to explore it.

**Live Demo (no install needed):** https://srahul04.github.io/HeteroDSA-Pro/ - open it straight in your browser to test workloads, move sliders, and view the chip flow.

## Professor's Note

### Option A: Run with Docker (Easiest)
Make sure Docker Desktop is open and running.

```powershell
# 1. Clone repo (or click Code -> Download ZIP on GitHub)
git clone https://github.com/srahul04/HeteroDSA-Pro.git
cd HeteroDSA-Pro

# 2. Build and start Web UI
docker compose up --build --force-recreate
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

# 2. Install packages
pip install -r requirements.txt

# 3. Optional: add PyTorch CUDA for real GPU timing
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 4. Start Web UI (or double-click run_ui.bat on Windows)
python server.py
# Open http://127.0.0.1:8000

# 5. Run CLI profiler + math checks
python main.py --audit

# 6. Run tests
python -m unittest discover -s tests -v
```

## Screenshots

### Benchmark Dashboard
Pick a workload, move the 4 sliders (with a labeled `G pJ` Y-axis and `150 pJ` baseline reference line), and compare energy breakdown and Roofline position side by side. Hover or click any chip bar or Roofline point (`GPU`, `TPU`, `NPU`, `IPU`) to inspect its execution flow.

![Benchmark Dashboard](docs/dashboard.png)

### Chip Flow & Table
Step through, auto-play, or reset all four chip visualizers (GPU warp/L2 grid, TPU systolic wave, NPU row-by-row zero-skip bitmap, and interactive IPU BSP tile grid with clickable `Compute`, `Sync`, and `Exchange` phases) and click any row in the 16-run table to inspect it. Export results anytime as **CSV** or **PDF**.

![Chip Flow and Table](docs/chip-flow.png)

### Running in Docker
Container running cleanly on port `8000`, ready at `http://localhost:8000`.

![Docker Running](docs/docker-running.png)

## Main Results (RTX 3050, PyTorch 2.6.0+cu124)

| Workload | Best Chip | Energy | Saved vs GPU | Regime | CUDA Time |
| :--- | :--- | :---: | :---: | :--- | :---: |
| CNN_Dense (Conv2D) | TPU | 5.98 G pJ | -26.8% | Compute-Bound | 1.49 ms |
| LLM_Attention (Q@K^T) | TPU | 8.95 G pJ | -32.3% | Memory-Bound | 1.47 ms |
| GNN_Sparse (80% Zero) | NPU | 1.03 G pJ | -78.0% | Compute-Bound | 1.32 ms |
| DLRM_Embedding (Gather) | TPU | 2.30 G pJ | -4.0% | Memory-Bound | 1.65 ms |

Checks: **16/16 math audit checks pass** and **9/9 unit tests pass**.

## Project Files
- `config.py` - energy, bandwidth, and chip memory settings
- `workloads.py` - creates the 4 AI workloads (uses PyTorch GPU, falls back to NumPy)
- `hardware_engines.py` - GPU, TPU, NPU, and IPU models
- `profiler.py` - energy math, Roofline check, and 16-rule audit
- `main.py` - terminal version (`--audit`, `--json`, `--sparsity`, `--no-kernel`)
- `server.py` + `static/index.html` - FastAPI server and web UI
- `tests/test_verification.py` - 9 unit tests
- `Dockerfile`, `docker-compose.yml`, `.dockerignore` - Docker setup
- `run_ui.bat` - quick Windows launcher

## Note
Kernel timings (`ms`) come from real PyTorch/CUDA runs when PyTorch is installed. DRAM/SRAM read and write counts are simple H&P Ch. 7 textbook models, not cycle-accurate hardware simulation.
