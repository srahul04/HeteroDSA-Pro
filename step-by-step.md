# Computer Architectures - Bonus Project (CS505)

**Project:** HeteroDSA-Pro: Heterogeneous Domain-Specific Architecture Profiler  
**Name:** Rahul Sangaramahalingam (桑臨安) | **Student ID:** M153040106  
**Reference:** Hennessy & Patterson, *Computer Architecture: A Quantitative Approach* (6th ed., Chapter 7)

- **Live Web Demo:** https://srahul04.github.io/HeteroDSA-Pro/
- **GitHub Repository:** https://github.com/srahul04/HeteroDSA-Pro

---

## 1. Instructions to Open and View the Project

You can open and run this project using any of the three methods below.

### Method 1: Instant Live Demo (No Installation Required)
Open the hosted interactive dashboard directly in any web browser:

```text
https://srahul04.github.io/HeteroDSA-Pro/
```

The simulation runs directly in the browser with no Python server, GPU driver, or Docker setup required.

### Method 2: Run with Docker (Recommended for Local Reproducibility)
**Prerequisite:** Docker Desktop installed and running.

1. Download the repository via `git clone` (or click **Code -> Download ZIP** on GitHub and extract it):

```powershell
git clone https://github.com/srahul04/HeteroDSA-Pro.git
cd HeteroDSA-Pro
```

2. Build and start the containerized Web UI:

```powershell
docker compose up --build --force-recreate
```

*Alternative without Compose:*

```powershell
docker build -t heterodsa-pro .
docker run --rm -p 8000:8000 heterodsa-pro
```

3. Open the Web UI in your browser:

```text
http://localhost:8000
```

*(If port `8000` is busy, run `docker run --rm -p 8080:8000 heterodsa-pro` and open `http://localhost:8080`.)*

4. *(Optional)* Run the CLI profiler, 16-rule audit, and unit tests inside Docker:

```powershell
docker run --rm heterodsa-pro python main.py --audit --no-kernel
docker run --rm heterodsa-pro python -m unittest discover -s tests -v
```

5. Press `Ctrl+C` (or run `docker compose down`) to stop the container.

### Method 3: Run Locally with Python (Optional CUDA Timing)
**Prerequisite:** Python 3.10 or newer.

1. Enter the project folder and install core dependencies:

```powershell
pip install -r requirements.txt
```

2. *(Optional)* Install PyTorch with CUDA 12.4 for live NVIDIA GPU kernel timing:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

3. Launch the Web UI (or double-click `run_ui.bat` on Windows) and open `http://127.0.0.1:8000`:

```powershell
python server.py
```

4. Run the CLI audit and automated test suite:

```powershell
python main.py --audit
python -m unittest discover -s tests -v
```

---

## 2. Demo Overview and Usage (Guide for Professor / Viewer)

The interface uses a 3-step guided layout across two views: **Benchmark** and **Chip Flow & Table**.

1. **Step 1 - Select Workload (Top-Left Panel):**  
   Click any of the four workload buttons: `CNN_Dense`, `LLM_Attention`, `GNN_Sparse`, or `DLRM_Embedding`.
   - Displays the lowest-energy winning architecture and energy reduction versus the GPU baseline (for example, `NPU (-78.0%)` on sparse GNN).
   - Updates the **Energy Breakdown** stacked bar chart (MAC compute, SRAM/VMEM, off-chip DRAM) with a labeled `G pJ` Y-axis and `150 pJ` baseline line, and highlights all four chips on the log-log **Roofline Model**. Hover over any bar or Roofline dot to inspect its exact metrics, or click any chip (`GPU`, `TPU`, `NPU`, `IPU`) to jump directly to its execution visualizer.

2. **Step 2 - Tune Hardware Parameters (Sliders):**  
   Adjust the four hardware sliders: `DRAM Cost` (20-350 pJ), `GNN Sparsity` (0-95%), `HBM Bandwidth` (400-3600 GB/s), and `Peak Compute` (20-400 TFLOP/s). Click `Reset` to restore defaults.
   - Updates the **Energy Gap** (`DRAM:MAC`), **Roofline Ridge Point**, KPI cards, and charts in real time.
   - Sliding `GNN Sparsity` from `80%` to `0%` and `90%` demonstrates dynamic NPU zero-skipping savings.

3. **Step 3 - Execute and Verify (Top-Right Panel):**  
   Click `Run GPU Kernels` when running locally with PyTorch CUDA to record live kernel timings (ms). Click `CSV` to download the data table or `PDF` to generate a clean 1-page result summary report.
   - The header indicator **Audit: 16/16 PASS** confirms that energy conservation, MAC conservation, compulsory-miss bounds, and Roofline equations hold for all 16 runs.

4. **Chip Flow & Table Tab (Header Button):**  
   Switch to **Chip Flow & Table** and use `Step Wave`, `Auto Play`, or `Reset` (or click any chip grid or BSP phase button directly) to inspect each architecture:
   - **GPU (Dense SIMT):** L2 cache footprint bar and 3x6 warp grid (`H` for L2 hits, `R` for DRAM refills).
   - **TPU (Systolic WS):** Clickable 6x6 diagonal compute wavefront stepping across stationary weights.
   - **NPU (Zero-Skip):** Interactive row-by-row sparsity bitmap (`Row 1/4` to `4/4`) where `M` marks executed MACs and `-` marks skipped zeros.
   - **IPU (BSP SRAM):** Interactive 3x6 tile SRAM grid and clickable Bulk Synchronous Parallel phase buttons (`Compute`, `Sync`, and on-chip `Exchange`).
   - **16-Run Telemetry Table:** Highlights the active workload and lets you click any row to jump to that workload and chip.

---

## 3. Project Summary and Verified Details

### Core Hardware Model (Hennessy & Patterson Ch. 7)
- **Energy Constants (4B word baseline):** `MAC = 1.0 pJ`, `SRAM/VMEM = 1.0 pJ`, `DRAM = 150.0 pJ` (150:1 energy gap).
- **Roofline Ceilings:** `HBM BW = 1500 GB/s`, `SRAM BW = 5000 GB/s`, `Peak = 100 TFLOP/s` -> HBM Ridge Point = **66.67 FLOPs/Byte**.
- **Architectures Modeled:** GPU (24 MiB L2), TPU (128x128 MXU, 24 MiB VMEM), NPU (16 MiB SRAM, 2% bitmap overhead), and IPU (1472 tiles x 624 KiB ~ 897 MiB SRAM).

### Verified Results (RTX 3050 Laptop GPU, PyTorch 2.6.0+cu124)

| Workload | Best Engine | Energy | vs. GPU | OI (FLOP/B) | CUDA |
| :--- | :--- | :---: | :---: | :---: | :---: |
| CNN_Dense (Conv2D) | TPU (Systolic WS) | 5.98 G pJ | -26.8% | 190.54 | 1.49 ms |
| LLM_Attention (Q@K^T) | TPU (Systolic WS) | 8.95 G pJ | -32.3% | 25.60 | 1.47 ms |
| GNN_Sparse (80% Zero) | NPU (Zero-Skip) | 1.03 G pJ | -78.0% | 71.00 | 1.32 ms |
| DLRM_Embedding (Gather) | TPU (Systolic WS) | 2.30 G pJ | -4.0% | 0.28 | 1.65 ms |

**Verification Status:** 16/16 conservation-law audit checks PASS; 9/9 unit tests PASS (`tests/test_verification.py`).

### Repository Modules

| File | Responsibility |
| :--- | :--- |
| `config.py` | Immutable `HardwareConfig` dataclass and H&P Ch. 7 constants |
| `workloads.py` | CNN, LLM Attention, GNN Sparse, and DLRM generators (PyTorch + NumPy) |
| `hardware_engines.py` | GPU, TPU, NPU, and IPU simulators with real kernel timing |
| `profiler.py` | Energy breakdown, Roofline classification, and 16-rule audit engine |
| `main.py` | CLI entry point (`--audit`, `--json`, `--sparsity`, `--no-kernel`) |
| `server.py`, `static/index.html` | FastAPI server and interactive local Web UI |
| `docs/index.html` | Standalone client-side build hosted on GitHub Pages |
| `tests/test_verification.py` | 9 unit tests for geometry, conservation, and monotonicity |
| `Dockerfile`, `docker-compose.yml` | Containerized reproducible runtime environment |

### Scope Note
When PyTorch CUDA is installed, kernel latencies (`ms`) reflect real GPU execution timings with warmup and synchronization. DRAM and SRAM read/write counters are analytical H&P Chapter 7 textbook models rather than cycle-accurate RTL traces.
