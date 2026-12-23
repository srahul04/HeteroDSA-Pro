"""
HeteroDSA-Pro: AI Workload Generators
=====================================

This module constructs four canonical Deep Learning and Graph/Recommendation
workloads as real PyTorch tensors allocated on the target compute device
(CUDA GPU, e.g., NVIDIA RTX 4050, with automatic CPU fallback if unavailable).

Each workload captures a distinct point in the Roofline space (Hennessy &
Patterson, Chapter 7):

1. ``CNN_Dense_Workload``: High compute intensity, dense weight reuse (ResNet Conv2D).
2. ``LLM_Attention_Workload``: High memory traffic, sequential QK^T attention access.
3. ``GNN_Sparse_Workload``: 80% structural sparsity in the graph adjacency matrix.
4. ``DLRM_Embedding_Workload``: Massive memory footprint, irregular gather, very low OI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import torch


@dataclass
class WorkloadSpec:
    """
    Encapsulates PyTorch tensors and analytical footprint metadata for one workload.

    Attributes:
        name: Human-readable workload identifier shown in reports.
        category: Architectural class (e.g., "Compute-Dense", "Sparse Graph").
        description: Brief presentation-ready description of the kernel.
        operation_type: Dispatch key ("conv2d", "matmul", "sparse_matmul", "embedding_gather").
        tensor_a: Primary input/activation/query/index tensor on the target device.
        tensor_b: Weight/key/adjacency/embedding-table tensor on the target device.
        nominal_macs: Total dense Multiply-Accumulate operations required.
        element_bytes: Bytes per tensor element (e.g., 4 for FP32, 2 for FP16).
        input_elements: Number of scalar elements in the primary input tensor.
        weight_elements: Number of scalar elements in the weight/table tensor.
        output_elements: Number of scalar elements produced by the kernel.
        reuse_factor: Number of times each weight/filter element is reused across outputs.
        target_sparsity: Intended fraction of zero elements in the primary sparse operand.
        measured_sparsity: Exact runtime-measured zero fraction across operands.
        op_params: Optional keyword parameters (e.g., stride/padding for Conv2D).
    """

    name: str
    category: str
    description: str
    operation_type: str
    tensor_a: torch.Tensor
    tensor_b: torch.Tensor
    nominal_macs: int
    element_bytes: int
    input_elements: int
    weight_elements: int
    output_elements: int
    reuse_factor: float
    target_sparsity: float
    measured_sparsity: float
    op_params: Dict[str, int] = field(default_factory=dict)

    @property
    def total_footprint_bytes(self) -> int:
        """Aggregate size (in bytes) of input, weight, and output tensors."""
        return (self.input_elements + self.weight_elements + self.output_elements) * self.element_bytes


def _measure_sparsity(tensor: torch.Tensor) -> float:
    """Compute the exact fraction of zero entries in a PyTorch tensor."""
    total = tensor.numel()
    if total == 0:
        return 0.0
    nonzero = int(torch.count_nonzero(tensor).item())
    return float(total - nonzero) / float(total)


def CNN_Dense_Workload(device: torch.device) -> WorkloadSpec:
    """
    Generate a ResNet-style dense 2D convolution workload.

    Shape (ResNet stage 2/3 analog):
        - Activations X: (N=16, C_in=64, H=56, W=56)
        - Filters W:     (C_out=128, C_in=64, K_h=3, K_w=3)
        - Output Y:      (N=16, C_out=128, H_out=56, W_out=56)

    Architectural Profile:
        High arithmetic intensity with massive spatial and batch weight reuse.
        Every filter weight is reused across ``N * H_out * W_out`` output positions,
        making this the canonical benchmark for Weight-Stationary TPU systolic arrays.
    """
    batch, c_in, h, w = 16, 64, 56, 56
    c_out, k_h, k_w = 128, 3, 3
    stride, padding = 1, 1

    h_out = (h + 2 * padding - k_h) // stride + 1
    w_out = (w + 2 * padding - k_w) // stride + 1

    torch.manual_seed(42)
    activations = torch.randn(batch, c_in, h, w, device=device, dtype=torch.float32)
    weights = torch.randn(c_out, c_in, k_h, k_w, device=device, dtype=torch.float32)

    nominal_macs = batch * c_out * h_out * w_out * c_in * k_h * k_w
    input_elems = activations.numel()
    weight_elems = weights.numel()
    output_elems = batch * c_out * h_out * w_out
    reuse_factor = float(batch * h_out * w_out)
    measured_sparsity = (_measure_sparsity(activations) + _measure_sparsity(weights)) / 2.0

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
        measured_sparsity=measured_sparsity,
        op_params={"stride": stride, "padding": padding},
    )


def LLM_Attention_Workload(device: torch.device) -> WorkloadSpec:
    """
    Generate a Transformer Multi-Head Self-Attention score kernel (Q @ K^T).

    Shape (decoder/prefill slice sized safely for RTX 4050 6 GB VRAM):
        - Query Q: (B=8, H=16, S=512, D=64)
        - Key K:   (B=8, H=16, S=512, D=64)
        - Scores:  (B=8, H=16, S=512, S=512)

    Architectural Profile:
        Sequential, high-volume memory movement over KV tensors with moderate
        per-element reuse compared to Conv2D. Frequently memory-bandwidth bound
        on traditional SIMT GPUs without flash/on-chip tiling.
    """
    batch, heads, seq_len, head_dim = 8, 16, 512, 64

    torch.manual_seed(43)
    query = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=torch.float32)
    key = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=torch.float32)

    nominal_macs = batch * heads * seq_len * seq_len * head_dim
    input_elems = query.numel()
    weight_elems = key.numel()
    output_elems = batch * heads * seq_len * seq_len
    reuse_factor = float(seq_len)
    measured_sparsity = (_measure_sparsity(query) + _measure_sparsity(key)) / 2.0

    return WorkloadSpec(
        name="LLM_Attention (Q @ K^T)",
        category="Memory-Intensive",
        description="Multi-head self-attention score matrix with heavy KV-cache traffic.",
        operation_type="matmul",
        tensor_a=query,
        tensor_b=key.transpose(-2, -1),
        nominal_macs=nominal_macs,
        element_bytes=4,
        input_elements=input_elems,
        weight_elements=weight_elems,
        output_elements=output_elems,
        reuse_factor=reuse_factor,
        target_sparsity=0.0,
        measured_sparsity=measured_sparsity,
    )


def GNN_Sparse_Workload(device: torch.device) -> WorkloadSpec:
    """
    Generate a Graph Neural Network (GNN) message-passing workload (A @ H).

    Shape:
        - Adjacency A: (V=2048, V=2048) with **80% exact zeros**
        - Features H:  (V=2048, F=512)
        - Output:      (V=2048, F=512)

    Architectural Profile:
        Highly sparse structural matrix multiplication. Dense architectures
        waste ~80% of their MAC cycles and DRAM reads fetching and multiplying
        zeros, whereas NPU zero-skipping hardware skips both compute and reads.
    """
    num_nodes, feat_dim = 2048, 512
    sparsity = 0.80

    torch.manual_seed(44)
    dense_adj = torch.randn(num_nodes, num_nodes, device=device, dtype=torch.float32)
    mask = (torch.rand(num_nodes, num_nodes, device=device) >= sparsity).to(torch.float32)
    adjacency = dense_adj * mask
    features = torch.randn(num_nodes, feat_dim, device=device, dtype=torch.float32)

    nominal_macs = num_nodes * num_nodes * feat_dim
    input_elems = adjacency.numel()
    weight_elems = features.numel()
    output_elems = num_nodes * feat_dim
    reuse_factor = float(feat_dim)
    measured_sparsity = _measure_sparsity(adjacency)

    return WorkloadSpec(
        name="GNN_Sparse (A @ H, 80% Zero)",
        category="Sparse Graph",
        description="Graph adjacency aggregation with ~80% zero entries.",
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
        measured_sparsity=measured_sparsity,
    )


def DLRM_Embedding_Workload(device: torch.device) -> WorkloadSpec:
    """
    Generate a Deep Learning Recommendation Model (DLRM) embedding lookup workload.

    Shape:
        - Embedding Table E: (num_embeddings=500,000, dim=128) -> ~256 MB FP32
        - Lookup Indices I:  (batch=2048, lookups_per_sample=64) -> 131,072 gathers

    Architectural Profile:
        Massive memory footprint with irregular random gather access and almost
        zero arithmetic intensity (1 add/accumulation per fetched element).
        Even architectures with large on-chip SRAM must spill cold rows from DRAM,
        exemplifying the severe memory-bound regime of recommendation models.
    """
    num_embeddings, embed_dim = 500_000, 128
    batch_size, lookups_per_sample = 2048, 64

    torch.manual_seed(45)
    indices = torch.randint(0, num_embeddings, (batch_size, lookups_per_sample), device=device, dtype=torch.long)
    embedding_table = torch.randn(num_embeddings, embed_dim, device=device, dtype=torch.float32)

    total_lookups = batch_size * lookups_per_sample
    # Each gathered embedding vector is summed/reduced (1 MAC-equivalent per fetched value)
    nominal_macs = total_lookups * embed_dim
    input_elems = total_lookups  # index scalars
    weight_elems = embedding_table.numel()  # entire table footprint (64M floats)
    output_elems = batch_size * embed_dim
    reuse_factor = 1.0  # irregular random gather -> minimal reuse
    measured_sparsity = 0.0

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
        measured_sparsity=measured_sparsity,
    )


def build_all_workloads(device: torch.device) -> List[WorkloadSpec]:
    """Instantiate and return all four benchmark workloads on the given device."""
    return [
        CNN_Dense_Workload(device),
        LLM_Attention_Workload(device),
        GNN_Sparse_Workload(device),
        DLRM_Embedding_Workload(device),
    ]
