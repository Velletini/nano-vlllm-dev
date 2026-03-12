import torch
import triton
import triton.language as tl
import math

@triton.jit
def paged_flash_decode_stage1(
    Q, K, V, Block_Tables, Context_Lens, Mid_O, Mid_LSE,
    stride_q_bs, stride_q_h, stride_q_d,
    stride_k_t, stride_k_h, stride_k_d,
    stride_v_t, stride_v_h, stride_v_d,
    stride_bt_bs, stride_bt_loc,
    stride_mo_bs, stride_mo_h, stride_mo_c, stride_mo_d,
    stride_ml_bs, stride_ml_h, stride_ml_c,
    sm_scale, block_size: tl.constexpr, head_dim: tl.constexpr, 
    BLOCK_N: tl.constexpr, num_kv_heads: tl.constexpr, num_heads: tl.constexpr
):
    """
    阶段 1：带有 Paged KV Cache 映射的 Split-K 局部 Attention 计算
    Grid: (batch_size * num_heads, num_chunks)
    """
    batch_head_idx = tl.program_id(0)
    chunk_idx = tl.program_id(1)

    batch_idx = batch_head_idx // num_heads
    head_idx = batch_head_idx % num_heads
    # 支持 GQA/MQA 的 Head 映射
    kv_head_idx = head_idx // (num_heads // num_kv_heads)

    seq_len = tl.load(Context_Lens + batch_idx)

    # 逻辑 Token 的范围
    start_n = chunk_idx * BLOCK_N
    logical_n = start_n + tl.arange(0, BLOCK_N)
    mask_n = logical_n < seq_len

    # PagedAttention: 逻辑索引 -> 物理索引
    logical_block_idx = logical_n // block_size
    block_offset = logical_n % block_size

    # 读取页表获取物理 Block ID
    bt_ptrs = Block_Tables + batch_idx * stride_bt_bs + logical_block_idx * stride_bt_loc
    phys_block_idx = tl.load(bt_ptrs, mask=mask_n, other=0)
    
    # 计算物理 Token 索引
    phys_token_idx = phys_block_idx * block_size + block_offset

    offs_d = tl.arange(0, head_dim)
    
    # 构建内存指针
    q_ptrs = Q + batch_idx * stride_q_bs + head_idx * stride_q_h + offs_d * stride_q_d
    k_ptrs = K + phys_token_idx[:, None] * stride_k_t + kv_head_idx * stride_k_h + offs_d[None, :] * stride_k_d
    v_ptrs = V + phys_token_idx[:, None] * stride_v_t + kv_head_idx * stride_v_h + offs_d[None, :] * stride_v_d

    # 数据加载 (间接寻址)
    q = tl.load(q_ptrs)
    k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
    v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

    # Q * K^T
    qk = tl.sum(q[None, :] * k, axis=1) * sm_scale
    qk = tl.where(mask_n, qk, float("-inf"))

    # 计算局部的 Max 和 LSE (Log-Sum-Exp)
    m_i = tl.max(qk, axis=0)
    p_i = tl.exp(qk - m_i)
    l_i = tl.sum(p_i, axis=0)
    lse_i = m_i + tl.math.log(l_i)

    # 局部 V 规约
    p_i_normalized = p_i / l_i
    o_i = tl.sum(p_i_normalized[:, None] * v, axis=0)

    # 存储中间结果
    mo_ptrs = Mid_O + batch_idx * stride_mo_bs + head_idx * stride_mo_h + chunk_idx * stride_mo_c + offs_d * stride_mo_d
    ml_ptrs = Mid_LSE + batch_idx * stride_ml_bs + head_idx * stride_ml_h + chunk_idx * stride_ml_c
    
    tl.store(mo_ptrs, o_i)
    tl.store(ml_ptrs, lse_i)


@triton.jit
def paged_flash_decode_stage2(
    Mid_O, Mid_LSE, Out, Context_Lens,
    stride_mo_bs, stride_mo_h, stride_mo_c, stride_mo_d,
    stride_ml_bs, stride_ml_h, stride_ml_c,
    stride_o_bs, stride_o_h, stride_o_d,
    head_dim: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr, num_heads: tl.constexpr
):
    """
    阶段 2：全局规约 (Global Reduction)
    Grid: (batch_size * num_heads)
    """
    batch_head_idx = tl.program_id(0)
    batch_idx = batch_head_idx // num_heads
    head_idx = batch_head_idx % num_heads

    seq_len = tl.load(Context_Lens + batch_idx)
    if seq_len == 0:
        return

    # 计算该序列实际有多少个 Chunk
    seq_chunks = (seq_len + BLOCK_N - 1) // BLOCK_N

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < seq_chunks
    offs_d = tl.arange(0, head_dim)

    mo_ptrs = Mid_O + batch_idx * stride_mo_bs + head_idx * stride_mo_h + offs_c[:, None] * stride_mo_c + offs_d[None, :] * stride_mo_d
    ml_ptrs = Mid_LSE + batch_idx * stride_ml_bs + head_idx * stride_ml_h + offs_c * stride_ml_c

    # 加载各 Chunk 的局部输出和 LSE
    mid_o = tl.load(mo_ptrs, mask=mask_c[:, None], other=0.0)
    mid_lse = tl.load(ml_ptrs, mask=mask_c, other=float("-inf"))

    # 全局 LSE 归一化
    global_max = tl.max(mid_lse, axis=0)
    weights = tl.exp(mid_lse - global_max)
    weights = tl.where(mask_c, weights, 0.0)
    
    weights_normalized = weights / tl.sum(weights, axis=0)
    
    # 最终输出合并
    out_val = tl.sum(weights_normalized[:, None] * mid_o, axis=0)

    # 存储最终结果
    o_ptrs = Out + batch_idx * stride_o_bs + head_idx * stride_o_h + offs_d * stride_o_d
    tl.store(o_ptrs, out_val)


def flash_decode_paged_kv(q, k_cache, v_cache, block_tables, context_lens, block_size, sm_scale):
    """
    Python 调度 Wrapper
    q: [batch_size, num_heads, head_dim]
    k_cache/v_cache: [max_num_tokens, num_kv_heads, head_dim] (或者展平的物理 Token 池)
    block_tables: [batch_size, max_blocks_per_seq]
    context_lens: [batch_size]
    """
    batch_size, num_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    
    # 动态获取当前 Batch 最大序列长度来决定 Chunk 数量
    max_seq_len = context_lens.max().item()
    BLOCK_N = 128 
    max_num_chunks = math.ceil(max_seq_len / BLOCK_N)
    
    # 分配中间显存
    mid_o = torch.empty((batch_size, num_heads, max_num_chunks, head_dim), dtype=torch.float32, device=q.device)
    mid_lse = torch.empty((batch_size, num_heads, max_num_chunks), dtype=torch.float32, device=q.device)
    out = torch.empty_like(q)

    # 阶段 1：发射 Grid
    grid_stage1 = (batch_size * num_heads, max_num_chunks)
    paged_flash_decode_stage1[grid_stage1](
        q, k_cache, v_cache, block_tables, context_lens, mid_o, mid_lse,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        block_tables.stride(0), block_tables.stride(1),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        sm_scale, block_size, head_dim, BLOCK_N, num_kv_heads, num_heads
    )

    # 阶段 2：发射 Grid
    BLOCK_C = triton.next_power_of_2(max_num_chunks)
    grid_stage2 = (batch_size * num_heads, )
    paged_flash_decode_stage2[grid_stage2](
        mid_o, mid_lse, out, context_lens,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        head_dim, BLOCK_N, BLOCK_C, num_heads
    )

    return out