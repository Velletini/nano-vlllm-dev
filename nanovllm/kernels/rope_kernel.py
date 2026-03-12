import torch
import triton
import triton.language as tl

@triton.jit
def _rope_kernel(
    # --- 指针参数 ---
    q_ptr,      # Query 指针
    k_ptr,      # Key 指针
    cos_ptr,    # Cos/Sin Cache 指针 (通常 cos 和 sin 在同一个 buffer)
    sin_ptr,    # (同上，如果是 cat 在一起的，传同一个指针即可)
    q_out_ptr,  # Output Q
    k_out_ptr,  # Output K
    positions_ptr, # Position IDs 指针
    
    # --- Stride (步长) ---
    stride_q_batch, stride_q_head, stride_q_dim,
    stride_k_batch, stride_k_head, stride_k_dim,
    stride_cos_row, stride_cos_dim,
    
    # --- 常量参数 (关键修复点) ---
    # 必须显式传入 HALF_DIM 并标记为 constexpr，否则 tl.arange 会报错
    HALF_DIM: tl.constexpr, 
    BLOCK_SIZE: tl.constexpr,
):
    # 1. 获取 Program ID (Batch, Head)
    pid_batch = tl.program_id(0)
    pid_head = tl.program_id(1)
    
    # 2. 获取当前 Batch 对应的 Position ID
    # 假设 positions 是 [Batch] 形状
    pos_idx = tl.load(positions_ptr + pid_batch)
    
    # 3. 计算 Q/K 数据的行偏移 (Row Offset)
    q_row_off = pid_batch * stride_q_batch + pid_head * stride_q_head
    k_row_off = pid_batch * stride_k_batch + pid_head * stride_k_head
    
    # 4. 计算 Cos/Sin 数据的行偏移
    # Cos/Sin Cache 通常是 [Max_Pos, Head_Dim]
    cos_row_off = pos_idx * stride_cos_row
    
    # 5. 生成列偏移 (0 到 HALF_DIM)
    # 这里的 BLOCK_SIZE 应该等于 HALF_DIM
    offs = tl.arange(0, BLOCK_SIZE)
    
    # ====================================================
    # 核心逻辑：分别读取向量的前半部分 (x1) 和后半部分 (x2)
    # ====================================================
    
    # 指针计算
    # Q/K 前半部分
    q_ptr_1 = q_ptr + q_row_off + offs * stride_q_dim
    k_ptr_1 = k_ptr + k_row_off + offs * stride_k_dim
    
    # Q/K 后半部分 (偏移 HALF_DIM)
    q_ptr_2 = q_ptr + q_row_off + (offs + HALF_DIM) * stride_q_dim
    k_ptr_2 = k_ptr + k_row_off + (offs + HALF_DIM) * stride_k_dim
    
    # Cos/Sin 指针
    # 假设 cache = cat([cos, sin], dim=-1)
    # cos 在前 [0:HALF], sin 在后 [HALF:Dim]
    cos_ptr_loc = cos_ptr + cos_row_off + offs * stride_cos_dim
    sin_ptr_loc = sin_ptr + cos_row_off + (offs + HALF_DIM) * stride_cos_dim

    # 6. Load Data (一次性读入 SRAM)
    q1 = tl.load(q_ptr_1)
    q2 = tl.load(q_ptr_2)
    k1 = tl.load(k_ptr_1)
    k2 = tl.load(k_ptr_2)
    c = tl.load(cos_ptr_loc)
    s = tl.load(sin_ptr_loc)
    
    # 7. Compute (旋转公式)
    # y1 = x1 * cos - x2 * sin
    # y2 = x2 * cos + x1 * sin
    q_out_1 = q1 * c - q2 * s
    q_out_2 = q2 * c + q1 * s
    k_out_1 = k1 * c - k2 * s
    k_out_2 = k2 * c + k1 * s
    
    # 8. Store (写回)
    # 计算输出指针
    q_out_ptr_1 = q_out_ptr + q_row_off + offs * stride_q_dim
    q_out_ptr_2 = q_out_ptr + q_row_off + (offs + HALF_DIM) * stride_q_dim
    
    k_out_ptr_1 = k_out_ptr + k_row_off + offs * stride_k_dim
    k_out_ptr_2 = k_out_ptr + k_row_off + (offs + HALF_DIM) * stride_k_dim
    
    tl.store(q_out_ptr_1, q_out_1)
    tl.store(q_out_ptr_2, q_out_2)
    tl.store(k_out_ptr_1, k_out_1)
    tl.store(k_out_ptr_2, k_out_2)


def apply_rope_triton(q, k, cos_sin_cache, positions):
    """
    Args:
        q: [Batch, Num_Heads, Head_Dim] or [Total_Tokens, Num_Heads, Head_Dim]
        k: [Batch, Num_KV_Heads, Head_Dim]
        cos_sin_cache: [Max_Pos, Head_Dim] containing cat(cos, sin)
        positions: [Batch] or [Total_Tokens]
    """
    # 1. 确保数据在 GPU 上且连续 (最佳实践)
    # 如果已经是连续的，这步开销很小；如果不是，Triton 可能会算错 stride
    # q = q.contiguous() 
    # k = k.contiguous()
    
    BATCH = q.shape[0]
    HEAD_NUM = q.shape[1]
    HEAD_DIM = q.shape[2]
    
    # 计算 HALF_DIM 并作为常量传入
    HALF_DIM = HEAD_DIM // 2
    
    # 创建输出 Tensor
    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)
    
    # 2. 定义 Grid
    # 每个 Block 处理一个 Head 的旋转 (Block Size = HALF_DIM)
    grid = (BATCH, HEAD_NUM)
    
    # 3. 启动 Kernel
    _rope_kernel[grid](
        q, k, cos_sin_cache, cos_sin_cache, # cos/sin 用同一个 buffer
        q_out, k_out, positions,
        
        # Strides
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        cos_sin_cache.stride(0), cos_sin_cache.stride(1),
        
        # Constants
        HALF_DIM=HALF_DIM,      # <--- 这里是修复的关键
        BLOCK_SIZE=HALF_DIM     # Block Size 设置为半个维度长，通常是 64 (for 128 dim)
    )
    
    return q_out, k_out