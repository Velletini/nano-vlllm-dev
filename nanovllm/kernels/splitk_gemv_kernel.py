import torch
import triton
import triton.language as tl

@triton.jit
def split_k_gemv_kernel(
    x_ptr, w_ptr, out_workspace_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wk, stride_wn,  # 这里的 strides 已经适配了 PyTorch 的 [N, K] 权重
    stride_om, stride_ok_split, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)  # Split-K 维度，让 GPU 的 SM 满载！

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # 边界保护
    mask_m = offs_m < M
    mask_n = offs_n < N

    # 当前 Split 块在 K 维度上的起点和终点
    k_start = pid_k * BLOCK_K
    k_end = tl.minimum((pid_k + 1) * BLOCK_K, K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    LOOP_K: tl.constexpr = 64
    for k in range(k_start, k_end, LOOP_K):
        offs_k = k + tl.arange(0, LOOP_K)
        
        mask_k = offs_k < K
        mask_x = mask_m[:, None] & mask_k[None, :]
        mask_w = mask_k[:, None] & mask_n[None, :]
        
        # 加载 X [M, K]
        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        x = tl.load(x_ptrs, mask=mask_x, other=0.0)
        
        # 加载 W (逻辑上是 [K, N]，通过步长映射到了实际的 [N, K])
        w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
        w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        
        # 矩阵乘加
        acc += tl.dot(x, w)

    # 写入工作区 Workspace [M, SPLIT_K, N]
    mask_out = mask_m[:, None] & mask_n[None, :]
    out_ptrs = out_workspace_ptr + offs_m[:, None] * stride_om + pid_k * stride_ok_split + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_workspace_ptr.dtype.element_ty), mask=mask_out)


def triton_split_k_gemv(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, split_k: int = 4) -> torch.Tensor:
    """
    针对小 Batch Size 优化的 Split-K GEMV
    x: [..., K]
    weight: [N, K] (PyTorch 默认 Linear 权重格式)
    """
    orig_shape = x.shape
    x_2d = x.view(-1, orig_shape[-1])
    M, K = x_2d.shape
    N, K_w = weight.shape
    assert K == K_w, f"维度不匹配: X的K={K}, Weight的K={K_w}"

    # 动态 Block 调优
    BLOCK_M = triton.next_power_of_2(M) if M < 16 else 16
    BLOCK_N = 128
    
    # 保证 K 分块合理
    BLOCK_K = triton.cdiv(K, split_k)
    BLOCK_K = triton.next_power_of_2(BLOCK_K) if BLOCK_K > 0 else 64

    # 分配中间工作区，安全规约
    workspace = torch.empty((M, split_k, N), device=x.device, dtype=x.dtype)

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), split_k)

    # 神仙操作：反转 PyTorch 权重的 Stride，实现 X @ W^T 的底层零拷贝
    stride_wk = weight.stride(1)
    stride_wn = weight.stride(0)

    split_k_gemv_kernel[grid](
        x_2d, weight, workspace,
        M, N, K,
        x_2d.stride(0), x_2d.stride(1),
        stride_wk, stride_wn,
        workspace.stride(0), workspace.stride(1), workspace.stride(2),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K
    )

    # 沿 split_k 维度求和得出最终结果
    out = torch.sum(workspace, dim=1)
    if bias is not None:
        out += bias

    # 恢复原始 batch 形状
    return out.view(*orig_shape[:-1], N)