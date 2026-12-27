"""
HeteroDSA-Pro: AI Workload Generators (Dual-Backend: PyTorch + NumPy Fallback)
==============================================================================

Constructs four canonical Deep Learning and Graph/Recommendation workloads:

1. ``CNN_Dense_Workload``: High compute intensity, dense weight reuse (ResNet Conv2D).
2. ``LLM_Attention_Workload``: High memory traffic, sequential QK^T attention access.
3. ``GNN_Sparse_Workload``: Structural sparsity in the graph adjacency matrix (default 80%).
4. ``DLRM_Embedding_Workload``: Massive memory footprint, irregular gather, very low OI.

Backend Policy:
---------------
- Uses **PyTorch** (CUDA GPU when available, else CPU) if ``torch`` is installed.
- Seamlessly falls back to **NumPy** if ``torch`` is unavailable in the environment,
  preserving identical shapes, FLOP/MAC counts, byte footprints, and sparsity semantics.

Audit Fixes Applied:
--------------------
- Separates ``sparsity_a`` and ``sparsity_b`` per operand so ``NPUSparseEngine`` never
  conflates dense weights with sparse inputs (or vice versa).
- Explicitly records ``flops_per_mac`` (2 for true FMA operations; 1 for pure
  embedding vector accumulation/reduction in DLRM).
- Explicitly tracks ``unique_embedding_rows`` for exact compulsory-miss lower bounds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised in torch-free environments
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


@dataclass
class WorkloadSpec:
    """Encapsulates tensors and exact analytical footprint metadata for one workload."""

    name: str
    category: str
    description: str
    operation_type: str
    tensor_a: Any
    tensor_b: Any
    nominal_macs: int
    element_bytes: int
    input_elements: int
    weight_elements: int
    output_elements: int
    reuse_factor: float
    target_sparsity: float
    measured_sparsity: float
    sparsity_a: float = 0.0
    sparsity_b: float = 0.0
    flops_per_mac: int = 2
    unique_rows: int = 0
    backend: str = "numpy"
    op_params: Dict[str, int] = field(default_factory=dict)

    @property
    def total_flops(self) -> int:
        return self.nominal_macs * self.flops_per_mac

    @property
    def input_bytes(self) -> int:
        return self.input_elements * self.element_bytes

    @property
    def weight_bytes(self) -> int:
        return self.weight_elements * self.element_bytes

    @property
    def output_bytes(self) -> int:
        return self.output_elements * self.element_bytes

    @property
    def total_footprint_bytes(self) -> int:
        """Aggregate size (in bytes) of input, weight, and output tensors."""
        return self.input_bytes + self.weight_bytes + self.output_bytes

    @property
    def compulsory_miss_elements(self) -> int:
        """
        Theoretical minimum off-chip elements (cold-cache compulsory misses)
        assuming full on-chip reuse and non-fused output writeback.
        """
        if self.operation_type == "embedding_gather":
            embed_dim = int(self.tensor_b.shape[1])
            return self.input_elements + self.unique_rows * embed_dim + self.output_elements
        return self.input_elements + self.weight_elements + self.output_elements

    @property
    def compulsory_miss_bytes(self) -> int:
        return self.compulsory_miss_elements * self.element_bytes

    @property
    def theoretical_max_oi(self) -> float:
        """Upper-bound Operational Intensity (FLOPs/Byte) with perfect on-chip reuse."""
        return float(self.total_flops) / max(1.0, float(self.compulsory_miss_bytes))


def _measure_sparsity(tensor: Any) -> float:
    """Compute the exact fraction of zero entries in a PyTorch tensor or NumPy array."""
    if HAS_TORCH and isinstance(tensor, torch.Tensor):
        total = tensor.numel()
        if total == 0:
            return 0.0
        nonzero = int(torch.count_nonzero(tensor).item())
        return float(total - nonzero) / float(total)
    arr = np.asarray(tensor)
    if arr.size == 0:
        return 0.0
    nonzero = int(np.count_nonzero(arr))
    return float(arr.size - nonzero) / float(arr.size)


def _use_torch(device: Any) -> bool:
    return HAS_TORCH and device is not None and isinstance(device, torch.device)


def CNN_Dense_Workload(device: Any = None, batch: int = 16) -> WorkloadSpec:
    """
    Generate a ResNet-style dense 2D convolution workload.

    Shape (ResNet stage 2/3 analog):
        - Activations X: (N=batch, C_in=64, H=56, W=56)
        - Filters W:     (C_out=128, C_in=64, K_h=3, K_w=3)
        - Output Y:      (N=batch, C_out=128, H_out=56, W_out=56)
    """
    c_in, h, w = 64, 56, 56
    c_out, k_h, k_w = 128, 3, 3
    stride, padding = 1, 1

    h_out = (h + 2 * padding - k_h) // stride + 1
    w_out = (w + 2 * padding - k_w) // stride + 1

    if _use_torch(device):
        torch.manual_seed(42)
        activations = torch.randn(batch, c_in, h, w, device=device, dtype=torch.float32)
        weights = torch.randn(c_out, c_in, k_h, k_w, device=device, dtype=torch.float32)
        backend = "torch"
    else:
        rng = np.random.default_rng(42)
        activations = rng.standard_normal((batch, c_in, h, w), dtype=np.float32)
        weights = rng.standard_normal((c_out, c_in, k_h, k_w), dtype=np.float32)
        backend = "numpy"

    # Compute total 2D convolution MACs: batch * out_channels * H_out * W_out * in_channels * K_h * K_w
    nominal_macs = batch * c_out * h_out * w_out * c_in * k_h * k_w
    input_elems = int(activations.numel() if backend == "torch" else activations.size)
    weight_elems = int(weights.numel() if backend == "torch" else weights.size)
    output_elems = batch * c_out * h_out * w_out
    # Each filter weight is reused across every batch item and spatial output pixel
    reuse_factor = float(batch * h_out * w_out)
    sparsity_a = _measure_sparsity(activations)
    sparsity_b = _measure_sparsity(weights)

    return WorkloadSpec(
        name="CNN_Dense (ResNet Conv2D)",
        category="Compute-Dense",
        description="Dense 3x3 convolution with high spatial and batch weight reuse.",
        operation_type="conv2d",
        tensor_a=activations,
        tensor_b=weights,
        nominal_macs=nominal_macs,
        element_bytes=4,
        input_elements=input_elems,
        weight_elements=weight_elems,
        output_elements=output_elems,
        reuse_factor=reuse_factor,
        target_sparsity=0.0,
        measured_sparsity=(sparsity_a + sparsity_b) / 2.0,
        sparsity_a=sparsity_a,
        sparsity_b=sparsity_b,
        flops_per_mac=2,
        backend=backend,
        op_params={"stride": stride, "padding": padding},
    )


def LLM_Attention_Workload(device: Any = None, seq_len: int = 512) -> WorkloadSpec:
    """
    Generate a Transformer Multi-Head Self-Attention score kernel (Q @ K^T).

    Shape:
        - Query Q: (B=8, H=16, S=seq_len, D=64)
        - Key K:   (B=8, H=16, S=seq_len, D=64)
        - Scores:  (B=8, H=16, S=seq_len, S=seq_len)
    """
    batch, heads, head_dim = 8, 16, 64

    if _use_torch(device):
        torch.manual_seed(43)
        query = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=torch.float32)
        key = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=torch.float32)
        key_t = key.transpose(-2, -1)
        backend = "torch"
    else:
        rng = np.random.default_rng(43)
        query = rng.standard_normal((batch, heads, seq_len, head_dim), dtype=np.float32)
        key = rng.standard_normal((batch, heads, seq_len, head_dim), dtype=np.float32)
        key_t = np.swapaxes(key, -2, -1)
        backend = "numpy"

    # Batched Q @ K^T across all attention heads: B * H * S * S * D
    nominal_macs = batch * heads * seq_len * seq_len * head_dim
    input_elems = int(query.numel() if backend == "torch" else query.size)
    weight_elems = int(key.numel() if backend == "torch" else key.size)
    output_elems = batch * heads * seq_len * seq_len
    # Each key vector is reused across seq_len query tokens
    reuse_factor = float(seq_len)
    sparsity_a = _measure_sparsity(query)
    sparsity_b = _measure_sparsity(key)

    return WorkloadSpec(
        name="LLM_Attention (Q @ K^T)",
        category="Memory-Intensive",
        description="Multi-head self-attention score matrix with heavy KV-cache traffic.",
        operation_type="matmul",
        tensor_a=query,
        tensor_b=key_t,
        nominal_macs=nominal_macs,
        element_bytes=4,
        input_elements=input_elems,
        weight_elements=weight_elems,
        output_elements=output_elems,
        reuse_factor=reuse_factor,
        target_sparsity=0.0,
        measured_sparsity=(sparsity_a + sparsity_b) / 2.0,
        sparsity_a=sparsity_a,
        sparsity_b=sparsity_b,
        flops_per_mac=2,
        backend=backend,
    )


def GNN_Sparse_Workload(device: Any = None, sparsity: float = 0.80) -> WorkloadSpec:
    """
    Generate a Graph Neural Network (GNN) message-passing workload (A @ H).

    Shape:
        - Adjacency A: (V=2048, V=2048) with configurable zero fraction (default 80%)
        - Features H:  (V=2048, F=512) dense
        - Output:      (V=2048, F=512)
    """
    num_nodes, feat_dim = 2048, 512
    sparsity = float(min(0.99, max(0.0, sparsity)))

    # Apply binary mask to enforce exact structural sparsity in adjacency matrix A
    if _use_torch(device):
        torch.manual_seed(44)
        dense_adj = torch.randn(num_nodes, num_nodes, device=device, dtype=torch.float32)
        mask = (torch.rand(num_nodes, num_nodes, device=device) >= sparsity).to(torch.float32)
        adjacency = dense_adj * mask
        features = torch.randn(num_nodes, feat_dim, device=device, dtype=torch.float32)
        backend = "torch"
    else:
        rng = np.random.default_rng(44)
        dense_adj = rng.standard_normal((num_nodes, num_nodes), dtype=np.float32)
        mask = (rng.random((num_nodes, num_nodes), dtype=np.float32) >= sparsity).astype(np.float32)
        adjacency = dense_adj * mask
        features = rng.standard_normal((num_nodes, feat_dim), dtype=np.float32)
        backend = "numpy"

    nominal_macs = num_nodes * num_nodes * feat_dim
    input_elems = int(adjacency.numel() if backend == "torch" else adjacency.size)
    weight_elems = int(features.numel() if backend == "torch" else features.size)
    output_elems = num_nodes * feat_dim
    reuse_factor = float(feat_dim)
    sparsity_a = _measure_sparsity(adjacency)
    sparsity_b = _measure_sparsity(features)

    return WorkloadSpec(
        name=f"GNN_Sparse (A @ H, {int(round(sparsity * 100))}% Zero)",
        category="Sparse Graph",
        description=f"Graph adjacency aggregation with ~{sparsity * 100:.0f}% exact zero entries.",
        operation_type="sparse_matmul",
        tensor_a=adjacency,
        tensor_b=features,
        nominal_macs=nominal_macs,
        element_bytes=4,
        input_elements=input_elems,
        weight_elements=weight_elems,
        output_elements=output_elems,
        reuse_factor=reuse_factor,
        target_sparsity=sparsity,
        measured_sparsity=sparsity_a,
        sparsity_a=sparsity_a,
        sparsity_b=sparsity_b,
        flops_per_mac=2,
        backend=backend,
    )


def DLRM_Embedding_Workload(device: Any = None, batch_size: int = 2048) -> WorkloadSpec:
    """
    Generate a Deep Learning Recommendation Model (DLRM) embedding lookup workload.

    Shape:
        - Embedding Table E: (num_embeddings=500,000, dim=128) -> ~256 MB FP32
        - Lookup Indices I:  (batch=batch_size, lookups_per_sample=64)

    Note on FLOPs (Audit Fix):
        EmbeddingBag sum reduction executes 1 addition per fetched scalar element,
        NOT a multiply-accumulate pair, so ``flops_per_mac = 1``.
    """
    num_embeddings, embed_dim = 500_000, 128
    lookups_per_sample = 64

    if _use_torch(device):
        torch.manual_seed(45)
        indices = torch.randint(
            0, num_embeddings, (batch_size, lookups_per_sample), device=device, dtype=torch.long
        )
        embedding_table = torch.randn(num_embeddings, embed_dim, device=device, dtype=torch.float32)
        unique_rows = int(torch.unique(indices).numel())
        input_elems = int(indices.numel())
        weight_elems = int(embedding_table.numel())
        backend = "torch"
    else:
        rng = np.random.default_rng(45)
        indices = rng.integers(0, num_embeddings, size=(batch_size, lookups_per_sample), dtype=np.int64)
        embedding_table = rng.standard_normal((num_embeddings, embed_dim), dtype=np.float32)
        unique_rows = int(np.unique(indices).size)
        input_elems = int(indices.size)
        weight_elems = int(embedding_table.size)
        backend = "numpy"

    total_lookups = batch_size * lookups_per_sample
    nominal_macs = total_lookups * embed_dim  # 1 add per gathered value
    output_elems = batch_size * embed_dim
    reuse_factor = 1.0

    return WorkloadSpec(
        name="DLRM_Embedding (Table Gather)",
        category="Memory-Bound Gather",
        description="Massive embedding table (~256 MB) with irregular low-OI lookups.",
        operation_type="embedding_gather",
        tensor_a=indices,
        tensor_b=embedding_table,
        nominal_macs=nominal_macs,
        element_bytes=4,
        input_elements=input_elems,
        weight_elements=weight_elems,
        output_elements=output_elems,
        reuse_factor=reuse_factor,
        target_sparsity=0.0,
        measured_sparsity=0.0,
        sparsity_a=0.0,
        sparsity_b=0.0,
        flops_per_mac=1,
        unique_rows=unique_rows,
        backend=backend,
    )


def build_all_workloads(
    device: Any = None,
    gnn_sparsity: float = 0.80,
    cnn_batch: int = 16,
    llm_seq_len: int = 512,
    dlrm_batch: int = 2048,
    skip_timing: bool = False,
) -> List[WorkloadSpec]:
    """Instantiate and return all four benchmark workloads on the given device."""
    _ = skip_timing
    return [
        CNN_Dense_Workload(device, batch=cnn_batch),
        LLM_Attention_Workload(device, seq_len=llm_seq_len),
        GNN_Sparse_Workload(device, sparsity=gnn_sparsity),
        DLRM_Embedding_Workload(device, batch_size=dlrm_batch),
    ]
