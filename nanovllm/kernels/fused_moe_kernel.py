"""
Fused Mixture-of-Experts (MoE) Kernels for nano-vllm.
Contains pure Triton fallbacks (Grouped GEMM) and vLLM C++ operator integrations.
"""

import torch
import triton
import triton.language as tl

HAS_VLLM_FUSED_MOE = False
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64,  "BLOCK_K": 32}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 64,  "BLOCK_K": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32}, num_warps=8, num_stages=3),
    ],
    key=["N", "K"],
)
@triton.jit
def grouped_matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    m_ptr,
    offsets_ptr,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bg,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """
    Triton Grouped GEMM kernel for MoE routing.
    Executes multiple matrix multiplications of varying M sizes in a single grid.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_g = tl.program_id(2)  # Group ID (Expert ID)
    
    M = tl.load(m_ptr + pid_g)
    base_m = tl.load(offsets_ptr + pid_g)
    
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    b_base = b_ptr + pid_g * stride_bg
    
    k_iter = tl.cdiv(K, BLOCK_K)
    for k in range(0, k_iter):
        k_offsets = k * BLOCK_K + offs_k
        a_ptrs = a_ptr + (base_m + offs_m[:, None]) * stride_am + k_offsets[None, :] * stride_ak
        b_ptrs_g = b_base + k_offsets[:, None] * stride_bk + offs_n[None, :] * stride_bn
        
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (k_offsets[None, :] < K), other=0.0)
        b = tl.load(b_ptrs_g, mask=(k_offsets[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        
        acc += tl.dot(a, b)
        
    c = acc.to(OUT_DTYPE)
    c_ptrs = c_ptr + (base_m + offs_m[:, None]) * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def grouped_triton_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    m_sizes: torch.Tensor,
    offsets: torch.Tensor,
):
    """
    Python wrapper for the Triton Grouped GEMM kernel.
    Args:
        a: Hidden states, sorted by expert. Shape: [num_tokens, hidden_size]
        b: Expert weights. Shape: [num_experts, hidden_size, intermediate_size]
        m_sizes: Tensor containing the number of tokens routed to each expert.
        offsets: Prefix sum offsets for each expert in the sorted `a` tensor.
    """
    N = b.size(1) # Note: b is transposed internally in Qwen3, so dim 1 is output size
    K = b.size(2) # dim 2 is input size
    
    if a.numel() == 0:
        return torch.empty((0, N), device=a.device, dtype=a.dtype)
        
    max_m = int(m_sizes.max().item()) if m_sizes.numel() > 0 else 0
    if max_m == 0:
        return torch.zeros((a.size(0), N), device=a.device, dtype=a.dtype)
        
    c = torch.empty((a.size(0), N), device=a.device, dtype=a.dtype)
    out_dtype = tl.float16 if a.dtype == torch.float16 else tl.bfloat16
    
    grid = lambda META: (
        triton.cdiv(max_m, META["BLOCK_M"]),
        triton.cdiv(N, META["BLOCK_N"]),
        m_sizes.numel(),
    )
    
    grouped_matmul_kernel[grid](
        a,
        b,
        c,
        m_sizes,
        offsets,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(2), # Stride for input size (K)
        b.stride(1), # Stride for output size (N)
        c.stride(0),
        c.stride(1),
        OUT_DTYPE=out_dtype,
    )
    return c