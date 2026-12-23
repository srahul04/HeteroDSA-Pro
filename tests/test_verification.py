"""
HeteroDSA-Pro: Formal Mathematical & Architectural Verification Suite
=====================================================================

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest
from dataclasses import replace

from config import DEFAULT_CONFIG, HardwareConfig
from hardware_engines import (
    GPUEngine,
    IPUBSPEngine,
    NPUSparseEngine,
    TPUSystolicEngine,
    build_all_engines,
)
from profiler import RooflineProfiler
from workloads import (
    CNN_Dense_Workload,
    DLRM_Embedding_Workload,
    GNN_Sparse_Workload,
    LLM_Attention_Workload,
    WorkloadSpec,
    build_all_workloads,
)


class TestWorkloadGeometry(unittest.TestCase):
    """Verify exact shapes, MAC counts, FLOP conventions, and footprints."""

    def test_cnn_exact_macs_and_footprint(self) -> None:
        wl = CNN_Dense_Workload(batch=16)
        self.assertEqual(wl.nominal_macs, 16 * 128 * 56 * 56 * 64 * 3 * 3)
        self.assertEqual(wl.flops_per_mac, 2)
        self.assertEqual(wl.input_elements, 16 * 64 * 56 * 56)
        self.assertEqual(wl.weight_elements, 128 * 64 * 3 * 3)
        self.assertEqual(wl.output_elements, 16 * 128 * 56 * 56)
        self.assertEqual(wl.total_footprint_bytes, wl.compulsory_miss_bytes)

    def test_llm_attention_exact_macs(self) -> None:
        wl = LLM_Attention_Workload(seq_len=512)
        self.assertEqual(wl.nominal_macs, 8 * 16 * 512 * 512 * 64)
        self.assertEqual(wl.flops_per_mac, 2)

    def test_gnn_sparsity_separation(self) -> None:
        wl = GNN_Sparse_Workload(sparsity=0.80)
        self.assertEqual(wl.nominal_macs, 2048 * 2048 * 512)
        self.assertAlmostEqual(wl.sparsity_a, 0.80, delta=0.01)
        self.assertAlmostEqual(wl.sparsity_b, 0.0, delta=1e-4)

    def test_dlrm_embedding_flops_and_unique_rows(self) -> None:
        wl = DLRM_Embedding_Workload(batch_size=2048)
        self.assertEqual(wl.flops_per_mac, 1)  # Pure reduction add, not FMA
        self.assertEqual(wl.nominal_macs, 2048 * 64 * 128)
        self.assertGreater(wl.unique_rows, 0)
        self.assertLessEqual(wl.unique_rows, wl.input_elements)
        self.assertLess(wl.compulsory_miss_bytes, wl.total_footprint_bytes)


class TestConservationAndRooflineInvariants(unittest.TestCase):
    """Verify all H&P Ch. 7 mathematical invariants across the 4x4 matrix."""

    def setUp(self) -> None:
        self.cfg = DEFAULT_CONFIG
        self.workloads = build_all_workloads(gnn_sparsity=0.80)
        self.engines = build_all_engines(config=self.cfg)
        self.profiler = RooflineProfiler(self.cfg)

    def test_all_16_audit_invariants_pass(self) -> None:
        results = []
        for wl in self.workloads:
            for eng in self.engines:
                results.append(self.profiler.profile(eng.execute(wl, run_real_kernel=False)))
        self.profiler.annotate_verdicts(results)
        audit = self.profiler.audit_invariants(results)
        self.assertEqual(audit["total_checked"], 16)
        self.assertTrue(audit["all_passed"], f"Audit failed: {audit}")

    def test_ipu_dlrm_respects_compulsory_miss_bound(self) -> None:
        wl = DLRM_Embedding_Workload(batch_size=2048)
        tel = IPUBSPEngine(config=self.cfg).execute(wl, run_real_kernel=False)
        res = self.profiler.profile(tel)
        self.assertGreaterEqual(tel.dram_reads, wl.unique_rows * 128)
        self.assertGreaterEqual(res.traffic_amplification, 1.0)

    def test_gpu_no_spurious_refills_when_fits_in_l2(self) -> None:
        wl = GNN_Sparse_Workload(sparsity=0.0)
        big_l2 = replace(self.cfg, GPU_L2_CACHE_BYTES=128 * 1024 * 1024)
        tel = GPUEngine(config=big_l2).execute(wl, run_real_kernel=False)
        self.assertEqual(tel.dram_reads, wl.input_elements + wl.weight_elements)
        self.assertEqual(tel.dram_writes, wl.output_elements)

    def test_npu_independent_operand_sparsity_exactness(self) -> None:
        wl = WorkloadSpec(
            name="Synthetic_50_50",
            category="Synthetic",
            description="Test both operands 50% sparse.",
            operation_type="matmul",
            tensor_a=None,
            tensor_b=None,
            nominal_macs=1_000_000,
            element_bytes=4,
            input_elements=10_000,
            weight_elements=10_000,
            output_elements=1_000,
            reuse_factor=10.0,
            target_sparsity=0.5,
            measured_sparsity=0.5,
            sparsity_a=0.5,
            sparsity_b=0.5,
            flops_per_mac=2,
        )
        tel = NPUSparseEngine(config=self.cfg).execute(wl, run_real_kernel=False)
        # Expected active MAC fraction = (1 - 0.5) * (1 - 0.5) = 0.25
        self.assertEqual(tel.executed_macs, 250_000)
        self.assertEqual(tel.skipped_macs, 750_000)

    def test_monotonicity_dram_energy_and_sparsity(self) -> None:
        wl_low = GNN_Sparse_Workload(sparsity=0.20)
        wl_high = GNN_Sparse_Workload(sparsity=0.80)
        npu = NPUSparseEngine(config=self.cfg)
        r_low = self.profiler.profile(npu.execute(wl_low, run_real_kernel=False))
        r_high = self.profiler.profile(npu.execute(wl_high, run_real_kernel=False))
        self.assertLess(r_high.total_energy_pj, r_low.total_energy_pj)

        cfg_2x_dram = replace(self.cfg, DRAM_READ_PJ=300.0, DRAM_WRITE_PJ=300.0)
        r_base = RooflineProfiler(self.cfg).profile(
            TPUSystolicEngine(config=self.cfg).execute(wl_high, run_real_kernel=False)
        )
        r_double = RooflineProfiler(cfg_2x_dram).profile(
            TPUSystolicEngine(config=cfg_2x_dram).execute(wl_high, run_real_kernel=False)
        )
        self.assertGreater(r_double.dram_energy_pj, r_base.dram_energy_pj * 1.99)


if __name__ == "__main__":
    unittest.main()
