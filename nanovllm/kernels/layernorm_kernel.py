import torch
import triton
import triton.language as tl

@triton.jit
def _rms_norm_fused_add_kernel(
    # 指针参数
    x_ptr,          # 输入 X 的指针 (通常是 Attention 的输出)
    residual_ptr,   # 残差输入的指针 (skip connection)
    w_ptr,          # 权重 Gamma 的指针
    out_ptr,        # 归一化后输出的指针
    
    # 步长 (Stride)
    stride_x_row,   # X 每一行的步长 (通常是 hidden_size)
    stride_res_row, 
    stride_out_row,
    
    # 常量
    N_COLS,         # Hidden Size
    eps,            # Epsilon
    BLOCK_SIZE: tl.constexpr, # 块大小，必须是 2 的幂
):
    # 1. 确定当前处理的是哪一行 (Row)
    row_idx = tl.program_id(0)
    
    # 2. 计算指针位置
    # 定位到当前行的起始位置
    x_row_ptr = x_ptr + row_idx * stride_x_row
    res_row_ptr = residual_ptr + row_idx * stride_res_row
    out_row_ptr = out_ptr + row_idx * stride_out_row
    
    # 生成列的偏移量 [0, 1, 2, ... BLOCK_SIZE-1]
    col_offsets = tl.arange(0, BLOCK_SIZE)
    # 掩码：防止 hidden_size 不是 2 的幂时越界
    mask = col_offsets < N_COLS

    # 3. 加载数据 (Load)
    # 使用 other=0.0 处理越界部分的 padding
    x = tl.load(x_row_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_row_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)

    # 4. Fused Computation (核心融合逻辑)
    # Step A: Residual Add (残差相加)
    # 这一步算出的结果既要用于 Norm，也要写回 Residual 给下一层用
    x_new = x + res 
    
    # Step B: 写回更新后的 Residual (Crucial Step!)
    # 在 Transformer 架构中，这个相加后的结果是下一层的 Skip Connection
    tl.store(res_row_ptr + col_offsets, x_new.to(tl.float16), mask=mask)

    # Step C: 计算方差 (Mean of Squares)
    x_sq = x_new * x_new
    # tl.sum 在 SRAM 中利用 Shared Memory 快速归约
    mean_sq = tl.sum(x_sq, axis=0) / N_COLS
    
    # Step D: 计算 Rsqrt (Reciprocal Square Root)
    rsqrt = tl.rsqrt(mean_sq + eps)
    
    # Step E: Normalize & Scale
    out = x_new * rsqrt * w

    # 5. Store Output (写回)
    tl.store(out_row_ptr + col_offsets, out.to(tl.float16), mask=mask)


def apply_fused_rms_norm(x, residual, weight, eps):
    """
    Python Wrapper: 负责计算 Grid 大小并启动 Kernel
    """
    # 确保输入连续，避免 stride 问题 (在 Infra 优化中很重要)
    # x = x.contiguous()
    # residual = residual.contiguous()
    
    M, N = x.shape
    # 动态计算 Block Size，取大于 N 的最小 2 的幂
    BLOCK_SIZE = triton.next_power_of_2(N)
    
    # Heuristic: 如果 N 太大超过 GPU Block 上限 (如 A100 是 4096/8192 依配置而定)
    # 这里假设 hidden_size < 8192，如果更大需要做 Split-K 优化，面试一般不考那么深
    
    # 分配输出空间
    out = torch.empty_like(x)
    
    # 启动 Grid: 一维 Grid，有多少行就有多少个 Program
    grid = (M, )
    
    _rms_norm_fused_add_kernel[grid](
        x, residual, weight, out,
        x.stride(0), residual.stride(0), out.stride(0),
        N, eps,
        BLOCK_SIZE=BLOCK_SIZE
    )
    
    return out, residual # 注意：这里的 residual 已经是原地更新过的值了