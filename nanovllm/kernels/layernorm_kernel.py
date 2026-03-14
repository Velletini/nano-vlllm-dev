import torch
import triton
import triton.language as tl

# ===================================================================
# 1. 基础 RMSNorm Kernel (不带残差融合)
# ===================================================================
@triton.jit
def _rms_norm_kernel(
    x_ptr,           
    weight_ptr,      
    out_ptr,         
    stride_x_row,    
    stride_out_row,  
    hidden_size,     
    eps,             
    BLOCK_SIZE: tl.constexpr, 
):
    row_idx = tl.program_id(0)
    x_row_ptr = x_ptr + row_idx * stride_x_row
    out_row_ptr = out_ptr + row_idx * stride_out_row

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < hidden_size

    # 优化点：使用 tl.float32 保证精度，并利用掩码防止越界
    x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    var = tl.sum(x * x, axis=0) / hidden_size
    rsqrt = tl.math.rsqrt(var + eps)
    out = x * rsqrt * weight

    tl.store(out_row_ptr + cols, out.to(x_ptr.dtype.element_ty), mask=mask)

# ===================================================================
# 2. 融合残差的 Fused Add-RMSNorm Kernel (性能核心！)
# ===================================================================
@triton.jit
def _fused_add_rms_norm_kernel(
    x_ptr,           
    residual_ptr,    # 残差指针 (会被原地更新)
    weight_ptr,      
    out_ptr,         
    stride_x_row,    
    stride_res_row,  
    stride_out_row,  
    hidden_size,     
    eps,             
    BLOCK_SIZE: tl.constexpr, 
):
    row_idx = tl.program_id(0)
    x_row_ptr = x_ptr + row_idx * stride_x_row
    res_row_ptr = residual_ptr + row_idx * stride_res_row
    out_row_ptr = out_ptr + row_idx * stride_out_row

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < hidden_size

    # 从显存同时加载 X 和 Residual
    x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    residual = tl.load(res_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # 1. 融合 Add 逻辑
    fused_x = x + residual
    
    # 2. 【极其重要】原地写回 Residual！省去了一次庞大的显存 Write 开销
    tl.store(res_row_ptr + cols, fused_x.to(residual_ptr.dtype.element_ty), mask=mask)

    # 3. 融合 RMSNorm 逻辑
    var = tl.sum(fused_x * fused_x, axis=0) / hidden_size
    rsqrt = tl.math.rsqrt(var + eps)
    out = fused_x * rsqrt * weight

    # 4. 写回 Norm 后的结果
    tl.store(out_row_ptr + cols, out.to(x_ptr.dtype.element_ty), mask=mask)


# ===================================================================
# 3. Python 调度包装函数
# ===================================================================
def _get_num_warps(block_size: int) -> int:
    """
    根据处理的元素数量动态计算需要的 warps（线程束）数量。
    A100 上对于 4096 维度，默认的 4 warps (128 threads) 太小了，
    提升到 8 或 16 warps 能够显著增加显存访问的并行度。
    """
    if block_size >= 8192:
        return 16
    elif block_size >= 4096:
        return 8
    else:
        return 4

def apply_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    hidden_size = orig_shape[-1]
    
    x_flat = x.reshape(-1, hidden_size)
    num_tokens = x_flat.shape[0]

    out_flat = torch.empty_like(x_flat)
    BLOCK_SIZE = triton.next_power_of_2(hidden_size)
    num_warps = _get_num_warps(BLOCK_SIZE)

    grid = (num_tokens,)
    _rms_norm_kernel[grid](
        x_flat, weight, out_flat,
        x_flat.stride(0), out_flat.stride(0),
        hidden_size, eps,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps, # 注入优化后的线程束数量
    )

    return out_flat.reshape(orig_shape)

def apply_fused_rms_norm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """
    执行 x = x + residual, 并进行 RMSNorm。
    返回 (norm后的张量, 更新后的residual张量)
    """
    orig_shape = x.shape
    hidden_size = orig_shape[-1]
    
    x_flat = x.reshape(-1, hidden_size)
    res_flat = residual.reshape(-1, hidden_size)
    num_tokens = x_flat.shape[0]

    out_flat = torch.empty_like(x_flat)
    BLOCK_SIZE = triton.next_power_of_2(hidden_size)
    num_warps = _get_num_warps(BLOCK_SIZE)

    grid = (num_tokens,)
    _fused_add_rms_norm_kernel[grid](
        x_flat, res_flat, weight, out_flat,
        x_flat.stride(0), res_flat.stride(0), out_flat.stride(0),
        hidden_size, eps,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps, # 注入优化后的线程束数量
    )

    return out_flat.reshape(orig_shape), residual