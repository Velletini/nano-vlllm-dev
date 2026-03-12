import torch
import triton
import triton.language as tl

@triton.jit
def _silu_and_mul_kernel(
    x_ptr,      # 输入数据的指针 (形状 [Batch, 2 * Hidden_Size])
    out_ptr,    # 输出数据的指针 (形状 [Batch, Hidden_Size])
    stride_x_batch, # 输入的 batch stride
    stride_out_batch, # 输出的 batch stride
    n_cols,     # 输出的列数 (即 Hidden_Size，不是 2 * Hidden)
    BLOCK_SIZE: tl.constexpr,
):
    # 1. Program ID 对应行号 (Batch 维度)
    pid = tl.program_id(0)
    
    # 2. 定位到当前行的起始位置
    # 输入行起始
    x_row_start_ptr = x_ptr + pid * stride_x_batch
    # 输出行起始
    out_row_start_ptr = out_ptr + pid * stride_out_batch
    
    # 3. 处理列 (Hidden Dimension)
    # 因为 Hidden Size 可能很大 (如 11008)，超过一个 Block (1024/2048)
    # 所以我们需要在 Kernel 内部循环处理，或者由 Grid 处理。
    # 这里为了简单和通用，采用 Block 循环处理一行。
    
    for offset in range(0, n_cols, BLOCK_SIZE):
        # 生成偏移量
        cols = offset + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        
        # ==================================================
        # 核心逻辑：利用指针偏移模拟 chunk
        # ==================================================
        
        # 1. 加载 Gate 部分 (前一半)
        # 指针位置：x_row_start + cols
        gate_ptr = x_row_start_ptr + cols
        gate = tl.load(gate_ptr, mask=mask, other=0.0).to(tl.float32)
        
        # 2. 加载 Value 部分 (后一半)
        # 指针位置：x_row_start + cols + n_cols (偏移半个总宽度)
        val_ptr = x_row_start_ptr + cols + n_cols 
        val = tl.load(val_ptr, mask=mask, other=0.0).to(tl.float32)
        
        # 3. 计算 SiLU ( x * sigmoid(x) )
        # Triton 的 tl.sigmoid 精度通常足够
        silu_gate = gate * tl.sigmoid(gate)
        
        # 4. 计算最终结果
        out = silu_gate * val
        
        # 5. 写回结果
        tl.store(out_row_start_ptr + cols, out.to(tl.float16), mask=mask)

def apply_silu_and_mul(x):
    """
    Args:
        x: Input tensor [Batch, 2 * Hidden_Size] or flattened
    """
    # 形状检查
    rows = x.shape[:-1].numel() # 展平前面的维度
    total_cols = x.shape[-1]
    
    # 因为是 chunk(2)，所以输出维度是输入的一半
    hidden_size = total_cols // 2
    
    # 分配输出
    out = torch.empty(x.shape[:-1] + (hidden_size,), dtype=x.dtype, device=x.device)
    
    # Grid: 每一行启动一个 Kernel
    grid = (rows,)
    
    # Block Size 启发式选择
    BLOCK_SIZE = 1024
    # 如果 hidden_size 很大，Triton 内部会循环；如果很小，会有 mask 保护
    
    _silu_and_mul_kernel[grid](
        x, out,
        x.stride(0) if x.dim() > 1 else x.stride(0), # 简单的 stride 处理
        out.stride(0) if out.dim() > 1 else out.stride(0),
        hidden_size,
        BLOCK_SIZE=BLOCK_SIZE
    )
    
    return out