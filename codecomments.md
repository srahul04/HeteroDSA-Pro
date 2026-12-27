# Computer Architectures - Bonus Project (CS505)

**Project:** HeteroDSA-Pro: Structured Code Comments & Annotations  
**Name:** Rahul Sangaramahalingam (桑臨安) | **Student ID:** M153040106  
**Reference:** Hennessy & Patterson, *Computer Architecture: A Quantitative Approach* (6th ed., Chapter 7)  
**Repository:** https://github.com/srahul04/HeteroDSA-Pro | **Live Demo:** https://srahul04.github.io/HeteroDSA-Pro/

---

## Overview of Documentation

The inline source code comments are also listed directly inside each repository source file alongside the executable statements. To support clear academic review and grading without requiring line-by-line navigation across the entire repository, the most important architectural, mathematical, and implementation comments are organized and presented in this document in a structured format.

Each section below introduces one module of **HeteroDSA-Pro** with a concise technical overview explaining its role in the simulation pipeline, inputs and outputs, and underlying Computer Architecture concepts. Immediately following each introduction is the core annotated code excerpt with inline `//` comments highlighting key formulas, dataflow rules, and verification logic.

| File | Primary Role in Pipeline |
| :--- | :--- |
| `config.py` | Hardware energy, bandwidth, cache/SRAM capacity, and Roofline ridge constants |
| `workloads.py` | Canonical AI workload generators (PyTorch CUDA with NumPy fallback) |
| `hardware_engines.py` | GPU, TPU, NPU, and IPU execution telemetry and dataflow models |
| `profiler.py` | Chapter 7 energy equations, Roofline regime check, and 16-rule audit |
| `main.py` | Command-line orchestrator for table rendering, JSON export, and audits |
| `server.py` | FastAPI REST backend powering real-time interactive simulations |
| `tests/test_verification.py` | Nine automated unit tests for geometry, conservation, and monotonicity |
| `static/index.html` | Interactive 3-step Web UI, visualizers, Roofline SVG, CSV/PDF export |

---

## 1. `config.py` - Hardware Constants & Roofline Parameters

The `config.py` module establishes the single source of truth for all microarchitectural parameters used across HeteroDSA-Pro. Grounded in Hennessy and Patterson (6th edition, Chapter 7) and Horowitz (ISSCC 2014), it models the fundamental 150:1 energy gap between off-chip DRAM data movement (150 pJ per 4-byte word) and on-chip arithmetic or SRAM access (1.0 pJ). By encapsulating these values inside an immutable, frozen `HardwareConfig` dataclass, the simulator guarantees reproducibility during default runs while allowing the FastAPI backend and Web UI to construct isolated configurations dynamically for real-time what-if sensitivity sweeps. The module defines HBM and SRAM bandwidth ceilings, peak compute throughput explicitly in GFLOP/s (eliminating ambiguity with GOPS), and architecture-specific on-chip capacities for the GPU L2 cache, TPU systolic array and VMEM, NPU SRAM and bitmap overhead, and IPU multi-tile distributed SRAM.

```python
@dataclass(frozen=True)
class HardwareConfig:
    // Energy costs per operation / 4-byte FP32 reference word (pico-Joules)
    MAC_PJ: float = 1.0                 // On-chip Multiply-Accumulate energy
    SRAM_READ_PJ: float = 1.0           // On-chip SRAM / VMEM read energy
    SRAM_WRITE_PJ: float = 1.0          // On-chip SRAM / VMEM write energy
    DRAM_READ_PJ: float = 150.0         // Off-chip DRAM / HBM read (150x MAC)
    DRAM_WRITE_PJ: float = 150.0        // Off-chip DRAM / HBM write

    // Roofline bandwidth and compute ceilings
    HBM_BANDWIDTH_GBPS: float = 1500.0        // Off-chip HBM bandwidth (GB/s)
    SRAM_BANDWIDTH_GBPS: float = 5000.0       // On-chip SRAM bandwidth (GB/s)
    PEAK_THROUGHPUT_GFLOPS: float = 100_000.0 // 100 TFLOP/s (= 50 TMAC/s FMA)

    // Microarchitectural memory capacities
    GPU_L2_CACHE_BYTES: int = 24 * 1024 * 1024       // 24 MiB L2 cache
    TPU_SYSTOLIC_DIM: int = 128                      // 128x128 MXU array
    TPU_VMEM_CAPACITY_BYTES: int = 24 * 1024 * 1024  // 24 MiB unified VMEM
    NPU_METADATA_OVERHEAD_RATIO: float = 0.02        // 2% CSR/bitmap overhead
    IPU_TILE_COUNT: int = 1472                       // Colossus MK2 tile count
    IPU_TILE_SRAM_BYTES: int = 624 * 1024            // 624 KiB SRAM per tile

    @property
    def ENERGY_GAP_RATIO(self) -> float:
        // Ratio showing how many MACs equal one off-chip DRAM read in energy
        return self.DRAM_READ_PJ / max(1e-9, self.MAC_PJ)

    def ridge_point_hbm(self) -> float:
        // HBM Roofline ridge point (FLOPs/Byte): 100,000 / 1,500 = 66.67
        return self.PEAK_THROUGHPUT_GFLOPS / max(1e-9, self.HBM_BANDWIDTH_GBPS)
```

---

## 2. `workloads.py` - Canonical AI Workload Generators

The `workloads.py` module constructs four representative AI kernels spanning distinct regions of the Roofline space: a compute-dense ResNet-style 2D convolution (`CNN_Dense`), a memory-intensive Transformer self-attention kernel (`LLM_Attention`), a structurally sparse Graph Neural Network matrix multiplication (`GNN_Sparse`, defaulting to 80% exact zeros), and an irregular recommendation lookup kernel (`DLRM_Embedding` with a 256 MB table). Each generator returns a `WorkloadSpec` dataclass containing real tensors alongside exact analytical metadata including nominal MACs, separate per-operand sparsity rates (`sparsity_a` and `sparsity_b`), explicit `flops_per_mac` (2 for fused multiply-add, 1 for pure embedding reduction add), and the cold-start compulsory-miss lower bound. To ensure portability across machines with and without GPUs, the module seamlessly supports both PyTorch CUDA execution and a NumPy CPU fallback with identical tensor dimensions, seeds, and mathematical properties.

```python
@dataclass
class WorkloadSpec:
    // Encapsulates live tensors and exact analytical metadata for one kernel
    name: str
    operation_type: str       // conv2d, matmul, sparse_matmul, embedding_gather
    nominal_macs: int         // Total dense MAC (or reduction add) operations
    sparsity_a: float = 0.0   // Exact zero fraction measured in operand A
    sparsity_b: float = 0.0   // Exact zero fraction measured in operand B
    flops_per_mac: int = 2    // 2 for FMA; 1 for DLRM sum reduction
    unique_rows: int = 0      // Unique cold embedding rows for compulsory bound

    @property
    def compulsory_miss_elements(self) -> int:
        // Theoretical minimum off-chip elements under perfect on-chip reuse
        if self.operation_type == "embedding_gather":
            embed_dim = int(self.tensor_b.shape[1])
            return self.input_elements + self.unique_rows * embed_dim + self.output_elements
        return self.input_elements + self.weight_elements + self.output_elements

def GNN_Sparse_Workload(device=None, sparsity=0.80) -> WorkloadSpec:
    // Binary mask enforces configurable structural sparsity in adjacency A
    dense_adj = torch.randn(2048, 2048, device=device, dtype=torch.float32)
    mask = (torch.rand(2048, 2048, device=device) >= sparsity).to(torch.float32)
    adjacency = dense_adj * mask
    features = torch.randn(2048, 512, device=device, dtype=torch.float32)
    // Track sparsity of A and H separately so NPU does not average them
    return WorkloadSpec(..., sparsity_a=_measure_sparsity(adjacency),
                        sparsity_b=_measure_sparsity(features))
```

---

## 3. `hardware_engines.py` - Heterogeneous Accelerator Simulators

The `hardware_engines.py` module defines the abstract `AcceleratorEngine` base class and four concrete Domain-Specific Architecture (DSA) simulators: `GPUEngine`, `TPUSystolicEngine`, `NPUSparseEngine`, and `IPUBSPEngine`. Every engine performs two tasks: first, it executes the actual kernel math via PyTorch (using `torch.cuda.Event` with a warmup pass and synchronization to eliminate initialization bias) or NumPy; second, it produces an `ExecutionTelemetry` record capturing executed and skipped MACs, explicit DRAM reads and writes, and explicit SRAM reads and writes. The GPU model charges compulsory misses when working sets fit in L2 and capacity-spill refills otherwise. The TPU model applies weight-stationary VMEM reuse. The NPU model skips MACs and compressed operand reads using independent operand sparsities. The IPU model enforces the cold-start compulsory-miss lower bound on DLRM while converting inter-tile movement into cheap on-chip BSP SRAM exchanges.

```python
class GPUEngine(AcceleratorEngine):
    // Dense SIMT execution; spills to HBM only when working set exceeds L2
    if cache_ratio <= 1.0:
        weight_refills = 1.0               // Fits in L2: compulsory misses only
        input_refills = 1.0
    else:
        // Capacity spills increase DRAM refills as sqrt(footprint / L2)
        weight_refills = min(12.0, 1.0 + 1.5 * math.sqrt(cache_ratio - 1.0))
        input_refills = min(6.0, 1.0 + 0.6 * math.sqrt(cache_ratio - 1.0))
    dram_reads = int(input_elements * input_refills + weight_elements * weight_refills)
    dram_writes = int(output_elements)     // Explicit output writeback to HBM

class NPUSparseEngine(AcceleratorEngine):
    // Independent operand sparsity: MAC executes only if both A and B != 0
    active_mac_frac = max(0.0, 1.0 - s_a) * max(0.0, 1.0 - s_b)
    executed_macs = int(round(nominal_macs * active_mac_frac))
    skipped_macs = nominal_macs - executed_macs
    // Add 2% CSR/bitmap metadata read overhead for sparse operands
    dram_reads = int(input_elements * active_a + weight_elements * active_b + meta)

class IPUBSPEngine(AcceleratorEngine):
    // Enforce compulsory cold-start bound (>= 1.0x unique_rows) on DLRM
    dram_reads = int(unique_rows * embed_dim * (1.0 + spill_ratio) + total_lookups)
    // Inter-tile messages transfer via on-chip SRAM Exchange without DRAM
    exchange_reads = int(total_lookups * embed_dim * 0.85)
    sram_reads = int(total_lookups * embed_dim * 0.50 + exchange_reads)
```

---

## 4. `profiler.py` - Energy Model, Roofline & Conservation Audit

The `profiler.py` module transforms raw `ExecutionTelemetry` objects into quantitative `ProfileResult` records and enforces formal mathematical invariants. It applies the Chapter 7 energy equations by separating compute energy, on-chip SRAM read/write energy, and off-chip DRAM read/write energy, scaling byte transfers relative to the 4-byte FP32 reference word. It then calculates Operational Intensity (FLOPs divided by total DRAM bytes), attainable Roofline throughput, and bottleneck classification (Memory-Bound vs. Compute-Bound relative to the 66.67 FLOPs/Byte HBM ridge point). In addition, `annotate_verdicts` computes GPU-relative energy savings for every workload, while `audit_invariants` verifies four strict conservation rules across all 16 workload-engine pairs: energy additivity, MAC conservation, the compulsory-miss lower bound for dense cold-start runs, and exact Roofline equation consistency.

```python
class RooflineProfiler:
    def profile(self, telemetry: ExecutionTelemetry) -> ProfileResult:
        // Total energy = MAC + SRAM (R+W) + DRAM (R+W), scaled by word width
        scale = telemetry.element_bytes / float(self.config.BYTES_PER_ELEMENT_FP32)
        mac_energy_pj = float(telemetry.executed_macs) * self.config.MAC_PJ
        sram_energy_pj = (telemetry.sram_reads * self.config.SRAM_READ_PJ
                          + telemetry.sram_writes * self.config.SRAM_WRITE_PJ) * scale
        dram_energy_pj = (telemetry.dram_reads * self.config.DRAM_READ_PJ
                          + telemetry.dram_writes * self.config.DRAM_WRITE_PJ) * scale
        total_energy_pj = mac_energy_pj + sram_energy_pj + dram_energy_pj

        // Operational Intensity (FLOPs/Byte) and Roofline ceiling
        total_flops = float(telemetry.executed_macs * telemetry.flops_per_mac)
        dram_bytes = int(telemetry.bytes_from_dram + telemetry.bytes_to_dram)
        oi = total_flops / max(1.0, float(dram_bytes))
        roof = min(self.config.PEAK_THROUGHPUT_GFLOPS, oi * self.config.HBM_BANDWIDTH_GBPS)
        bottleneck = "Compute-Bound" if oi >= self.ridge_point else "Memory-Bound"
        ...

    def audit_invariants(self, results: List[ProfileResult]) -> Dict[str, Any]:
        // Check 1: E_total == E_mac + E_sram + E_dram
        // Check 2: executed_macs + skipped_macs == nominal_macs
        // Check 3: traffic_amplification >= 1.0 for dense cold-start runs
        // Check 4: OI and attainable_gflops match Roofline equations
```

---

## 5. `main.py` - Command-Line Orchestrator & Reporter

The `main.py` module provides the reproducible command-line entry point for HeteroDSA-Pro. It automatically detects the strongest available compute backend (CUDA GPU via PyTorch, PyTorch CPU, or NumPy fallback) and exposes concise flags via `argparse`: `--audit` prints the 16-rule mathematical verification report, `--json` outputs machine-readable results for external scripts, `--sparsity` sweeps the GNN adjacency zero fraction, and `--no-kernel` skips live tensor execution for instant analytical sweeps. Its formatting helpers convert large counters into compact SI units (K, M, G, T) and render an aligned Markdown comparison table alongside the optimal lowest-energy architecture summary per workload. Because this module decouples orchestration from modeling, it runs identically on a developer laptop, inside Docker, or during automated grading.

```python
def main() -> None:
    // Parse CLI options for audit output, JSON export, sparsity, and timing
    parser = argparse.ArgumentParser(description="HeteroDSA-Pro Profiler")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-kernel", action="store_true")
    parser.add_argument("--sparsity", type=float, default=0.80)
    args = parser.parse_args()

    // Build all 4 workloads, 4 accelerator engines, and Roofline profiler
    device = select_device()
    workloads = build_all_workloads(device, gnn_sparsity=args.sparsity)
    engines = build_all_engines(device, config=DEFAULT_CONFIG)
    profiler = RooflineProfiler(DEFAULT_CONFIG)

    // Execute the full 4x4 matrix and run conservation-law audit
    all_results = [profiler.profile(eng.execute(wl, not args.no_kernel))
                   for wl in workloads for eng in engines]
    profiler.annotate_verdicts(all_results)
    audit = profiler.audit_invariants(all_results)
```

---

## 6. `server.py` - FastAPI Backend & REST API

The `server.py` module exposes the Python simulation engine over HTTP using FastAPI and Uvicorn, powering the interactive Web UI served at port 8000 (both locally and inside Docker). It defines a validated `SimulationRequest` Pydantic schema covering energy costs, bandwidth ceilings, peak compute throughput, cache and SRAM capacities, metadata overhead, GNN sparsity, and optional live kernel timing. To keep slider interactions instantaneous, generated workload tensors are cached by rounded sparsity value so repeated parameter sweeps avoid reallocating large matrices. Endpoints include `GET /` (serves `static/index.html`), `GET /api/health` (reports active CUDA or CPU backend status), `GET /api/defaults`, and `POST /api/simulate` (returns full configuration metadata, all 16 profiled runs, per-workload winners, and the live 16/16 conservation audit result).

```python
@app.post("/api/simulate")
def simulate(req: SimulationRequest) -> JSONResponse:
    // Construct immutable HardwareConfig from interactive UI slider values
    cfg = HardwareConfig(
        DRAM_READ_PJ=req.dram_read_pj,
        DRAM_WRITE_PJ=req.dram_read_pj,
        HBM_BANDWIDTH_GBPS=req.hbm_bandwidth_gbps,
        PEAK_THROUGHPUT_GFLOPS=req.peak_throughput_tflops * 1000.0,
        ...
    )
    // Reuse cached tensors for fast slider sweeps; re-run all 4x4 pairs
    workloads = _get_workloads(req.gnn_sparsity)
    engines = build_all_engines(_DEVICE, config=cfg)
    profiler = RooflineProfiler(cfg)
    all_results = [profiler.profile(eng.execute(wl, req.run_real_kernel))
                   for wl in workloads for eng in engines]

    // Annotate verdicts, check all 16 invariants, and pick lowest-energy winners
    profiler.annotate_verdicts(all_results)
    audit = profiler.audit_invariants(all_results)
    return JSONResponse({"config": cfg.to_dict(), "results": ..., "audit": audit})
```

---

## 7. `tests/test_verification.py` - Automated Verification Suite

The `tests/test_verification.py` module contains nine automated unit tests built with Python's standard `unittest` framework to formally guard against regressions in workload math and hardware modeling. The first class, `TestWorkloadGeometry`, verifies exact MAC counts, tensor element counts, `flops_per_mac` conventions (confirming 2 for Conv2D/Attention/GNN and 1 for DLRM reduction), separate operand sparsity measurement, and compulsory-miss byte bounds. The second class, `TestConservationAndRooflineInvariants`, verifies that all 16 conservation audit invariants pass simultaneously, that the IPU DLRM model strictly obeys the cold-start unique-row lower bound, that a GPU whose L2 cache fits the working set incurs zero spurious refills, that the NPU handles independent 50%/50% operand sparsity as exactly 25% active MACs, and that total energy responds monotonically to higher DRAM cost and higher sparsity.

```python
class TestConservationAndRooflineInvariants(unittest.TestCase):
    def test_all_16_audit_invariants_pass(self) -> None:
        // All 4x4 (workload x engine) runs must satisfy every physical law
        audit = self.profiler.audit_invariants(results)
        self.assertEqual(audit["total_checked"], 16)
        self.assertTrue(audit["all_passed"])

    def test_ipu_dlrm_respects_compulsory_miss_bound(self) -> None:
        // Cold-start IPU must fetch every unique embedding row at least once
        tel = IPUBSPEngine(config=self.cfg).execute(wl, run_real_kernel=False)
        self.assertGreaterEqual(tel.dram_reads, wl.unique_rows * 128)
        self.assertGreaterEqual(res.traffic_amplification, 1.0)

    def test_npu_independent_operand_sparsity_exactness(self) -> None:
        // 50% zero A and 50% zero B -> (1 - 0.5) * (1 - 0.5) = 25% active MACs
        tel = NPUSparseEngine(config=self.cfg).execute(wl, run_real_kernel=False)
        self.assertEqual(tel.executed_macs, 250_000)
        self.assertEqual(tel.skipped_macs, 750_000)
```

---

## 8. `static/index.html` - Interactive 3-Step Web UI

The `static/index.html` file implements the complete browser interface using lightweight HTML, CSS, and vanilla JavaScript with zero external frontend dependencies. Its layout is organized into a clean 3-step workflow: selecting a workload (`CNN_Dense`, `LLM_Attention`, `GNN_Sparse`, or `DLRM_Embedding`), tuning four hardware sliders (`DRAM Cost`, `GNN Sparsity`, `HBM Bandwidth`, and `Peak Compute`), and running verification or exporting results as `CSV` or a 1-page printable `PDF` summary. The **Benchmark** tab renders an SVG stacked energy chart (with a labeled G pJ Y-axis and 150 pJ GPU baseline reference line) and a log-log Roofline plot with separated overlapping dots and hover tooltips. The **Chip Flow & Table** tab provides interactive microarchitectural visualizers for all four engines, complete with `Step Wave`, `Auto Play`, and `Reset` controls plus a clickable 16-row telemetry table.

```javascript
// Send slider parameters to FastAPI /api/simulate and refresh every visual
async function runSim(realKernel = false) {
    const res = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            dram_read_pj: parseFloat(dramEl.value),
            gnn_sparsity: parseFloat(spEl.value) / 100.0,
            hbm_bandwidth_gbps: parseFloat(bwEl.value),
            peak_throughput_tflops: parseFloat(pkEl.value),
            run_real_kernel: realKernel,
        }),
    });
    state = await res.json();
    renderAll(realKernel);
}

// Draw stacked MAC/SRAM/DRAM bars anchored to a fixed 150 pJ GPU reference line
function renderEnergyBars(group) {
    const maxE = Math.max(actualMax * 1.08, DEFAULT_GPU_E[selIdx] * 1.45);
    // Each bar is clickable to jump straight to that chip's execution visualizer
}

// Reset stops Auto Play, returns all 4 chip visualizers to step 0, clears highlights
function resetFlow() {
    if (autoTimer) { clearInterval(autoTimer); autoTimer = null; }
    stepNum = 0;
    document.querySelectorAll(".arch").forEach(a => a.classList.remove("hl"));
}

// Minimal zero-dependency PDF export via a clean printable summary popup
document.getElementById("btn-pdf").onclick = () => {
    const win = window.open("", "_blank", "width=900,height=700");
    win.document.write(buildPrintableSummaryHTML(state));
    win.document.close();
    setTimeout(() => win.print(), 200);
};
```
