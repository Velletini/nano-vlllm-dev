import torch
import triton
import triton.language as tl

@triton.jit
def _fused_linear_res_norm_kernel(
    x_ptr, w_ptr, res_ptr, gamma_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_res_m, stride_res_n,
    stride_om, stride_on,
    eps,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Program IDs
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # 1. 矩阵乘法计算 (GEMM)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        # 连续加载权重和输入，利用 A100 高带宽
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + (k + offs_k)[None, :] * stride_xk)
        w = tl.load(w_ptr + offs_n[None, :] * stride_wn + (k + offs_k)[:, None] * stride_wk)
        acc += tl.dot(x, w)

    # 2. 融合 Residual Add
    res_ptrs = res_ptr + offs_m[:, None] * stride_res_m + offs_n[None, :] * stride_res_n
    res = tl.load(res_ptrs)
    acc += res  # 直接在寄存器里加

    # 3. 融合 RMSNorm (计算均方根)
    # 假设 BLOCK_N 等于 Hidden_Size 或进行规约，这里简化为整行处理
    # 实际上在推理中 M=1 或很小，我们直接对整行做计算
    row_var = tl.sum(acc * acc, axis=1) / N
    inv_std = tl.math.rsqrt(row_var + eps)
    acc = acc * inv_std[:, None]

    # 4. 乘上归一化权重 (Gamma)
    gamma = tl.load(gamma_ptr + offs_n[None, :])
    acc = acc * gamma

    # 5. 写回显存 (仅此一次写操作)
    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty))

def triton_fused_linear_res_norm(x, weight, residual, gamma, eps=1e-6):
    M, K = x.shape
    N, _ = weight.shape
    
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    
    # 针对 A100 的典型配置
    BLOCK_M = 16
    BLOCK_N = N # 假设单行可以处理完，或在 N 上分块
    BLOCK_K = 32
    
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    
    _fused_linear_res_norm_kernel[grid](
        x, weight, residual, gamma, out,
        M, N, K,
        x.stride(0), x.stride(1),
        weight.stride(0), weight.stride(1),
        residual.stride(0), residual.stride(1),
        out.stride(0), out.stride(1),
        eps,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=8, num_stages=3
    )
    return out