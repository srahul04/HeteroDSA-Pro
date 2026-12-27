# Computer Architectures - Bonus Project (CS505)

**Project:** HeteroDSA-Pro: AI-Assisted Code Generation & VS Code Workflow  
**Name:** Rahul Sangaramahalingam (桑臨安) | **Student ID:** M153040106  
**Environment:** Visual Studio Code `1.151.1` | Python `3.13` | PyTorch `2.6.0+cu124` | Docker Desktop  
**Repository:** https://github.com/srahul04/HeteroDSA-Pro | **Live Demo:** https://srahul04.github.io/HeteroDSA-Pro/

---

## 1. Visual Studio Code Installation & Setup

1. Download **Visual Studio Code (v1.151.1)** from https://code.visualstudio.com/ and run the Windows installer. Check **Add to PATH** and **Open with Code** during setup.
2. Open VS Code, press `Ctrl+Shift+X` (Extensions), and install:
   - **Python** (Microsoft) for running and debugging `.py` modules.
   - **GitHub Copilot / AI Chat** (Gemini Medium model) for prompt-driven development inside VS Code.
   - **Docker** (Microsoft) for building and inspecting container images.
3. Open the project folder via **File -> Open Folder -> `HeteroDSA-Pro`** and launch the integrated terminal (`Ctrl + \``).
4. Press `Ctrl+Shift+P -> Python: Select Interpreter` and select the Python `3.13` environment where `torch`, `numpy`, `fastapi`, and `uvicorn` are installed.
5. Verify the environment in the VS Code terminal:

```powershell
python --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
pip install -r requirements.txt
```

---

## 2. Prompts Used Inside VS Code AI Chat

All code generation, auditing, UI design, and packaging were performed iteratively inside **VS Code AI Chat** using **Gemini (Medium)**.

| Stage | Human Prompt (Summarized) | Output Produced |
| :--- | :--- | :--- |
| **1. Analysis** | *"Understand this 5-file Computer Architecture project (`config.py`, `workloads.py`, `hardware_engines.py`, `profiler.py`, `main.py`) based on Hennessy & Patterson Ch. 7."* | Mapped the 150:1 energy gap, 4 workloads, and 4 accelerators (`GPU`, `TPU`, `NPU`, `IPU`). |
| **2. Audit & UI** | *"Run it, verify all math and physical laws like an auditor, fix any flaws, add unit tests, and build an interactive Web UI with a clean README."* | Fixed 7 modeling bugs, added 9 unit tests in `tests/test_verification.py`, and built `server.py` + `static/index.html`. |
| **3. CUDA & Demo** | *"I installed PyTorch CUDA. Verify on my RTX 3050 GPU, simplify the UI into a 3-step keyword-focused flow, and push to GitHub."* | Confirmed real CUDA timings (`1.32-1.75 ms`), `16/16` conservation audit PASS, and clean 3-step UI. |
| **4. Docker & Hosting** | *"Create `Dockerfile` and `docker-compose.yml` for reproducible execution, and add a static `docs/index.html` hosted on GitHub Pages."* | Packaged `python:3.11-slim` container on port `8000` and deployed live demo on GitHub Pages. |
| **5. Interactivity & Export** | *"Make all 4 chips (`GPU`, `TPU`, `NPU`, `IPU`) interactive in Chip Flow & Table, add Auto Play and Reset, fix the Energy Y-axis, and replace JSON with a 1-page PDF report alongside CSV."* | Added interactive chip grids, `Auto Play`/`Reset`, labeled `G pJ` Y-axis, and 1-click printable PDF summary. |
| **6. Comments & Docs** | *"Add clear inline comments across the Python files and `index.html`, and prepare clean documentation for grading."* | Added structured inline comments and finalized `README.md`, `step-by-step.md`, and `codecomments.md`. |

---

## 3. End-to-End Build & Verification Steps (VS Code Terminal)

1. **Run CLI Profiler & 16-Rule Math Audit:**
   ```powershell
   python main.py --audit
   ```
   Confirms `16/16` invariants PASS (energy conservation, MAC conservation, compulsory-miss bounds, Roofline consistency).

2. **Run Automated Unit Tests:**
   ```powershell
   python -m unittest discover -s tests -v
   ```
   Confirms `9/9` tests OK covering workload geometry, IPU cold-start bound, GPU L2-fit behavior, NPU independent sparsity, and monotonicity.

3. **Build & Verify Docker Container:**
   ```powershell
   docker compose up -d --build --force-recreate
   docker run --rm heterodsa-pro-heterodsa python main.py --audit --no-kernel
   ```
   Serves the live Web UI at `http://localhost:8000`.

4. **Commit & Push to GitHub:**
   ```powershell
   git add .
   git commit -m "finalize project and docs"
   git push origin main
   ```
   Publishes both the repository and the live GitHub Pages site (`main /docs`).

---

## 4. Final Scope & Notes

- **Live Demo:** https://srahul04.github.io/HeteroDSA-Pro/ (runs purely in browser, zero install).
- **Local / Docker:** `http://localhost:8000` (FastAPI backend with optional PyTorch CUDA timing).
- **Modeling Scope:** Kernel latencies (`ms`) are real PyTorch/CUDA measurements when installed; DRAM/SRAM read/write counters are analytical H&P Chapter 7 textbook models, not cycle-accurate RTL traces.
