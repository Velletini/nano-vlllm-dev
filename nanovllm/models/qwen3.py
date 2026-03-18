import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist
from transformers import Qwen3Config

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import (
    QKVParallelLinear, 
    MergedColumnParallelLinear, 
    RowParallelLinear,
    ReplicatedLinear  # 用于 Router
)
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead

# 新增: 仅导入你纯 Triton 实现的算子
from nanovllm.kernels.fused_moe_kernel import grouped_triton_matmul


class Qwen3Attention(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float = 10000,
        rope_scaling: tuple | None = None,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size() if dist.is_initialized() else 1
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q_by_head = q.view(-1, self.num_heads, self.head_dim)
        q_by_head = self.q_norm(q_by_head)
        q = q_by_head.view(q.shape)
        k_by_head = k.view(-1, self.num_kv_heads, self.head_dim)
        k_by_head = self.k_norm(k_by_head)
        k = k_by_head.view(k.shape)
        q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v)
        output = self.o_proj(o)
        return output


class Qwen3MLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        reduce_results: bool = True,  # 控制是否立即 All-Reduce
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=reduce_results,  # 传入开关
        )
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x


# ============= MoE 相关组件 =============

class Qwen3MoeTopKRouter(ReplicatedLinear):
    """Qwen3 MoE Top-K 路由器"""
    def __init__(self, hidden_size: int, num_experts: int, top_k: int, renormalize: bool = True):
        super().__init__(hidden_size, num_experts, bias=False)
        self.top_k = top_k
        self.renormalize = renormalize
    
    def logits(self, hidden_states: torch.Tensor):
        return super().forward(hidden_states)

    def forward(self, hidden_states: torch.Tensor):
        logits = self.logits(hidden_states)
        if self.renormalize:
            topk_logits, topk_indices = torch.topk(logits, self.top_k, dim=-1)
            topk_weights = F.softmax(topk_logits, dim=-1, dtype=torch.float32)
        else:
            scores = F.softmax(logits, dim=-1, dtype=torch.float32)
            topk_weights, topk_indices = torch.topk(scores, self.top_k, dim=-1)
        
        return topk_weights, topk_indices


class Qwen3MoeSparseMoeBlock(nn.Module):
    """Qwen3 MoE 稀疏块 (纯 Triton 自研实现)"""
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = getattr(config, "num_experts_per_tok", 2)
        self.moe_intermediate_size = getattr(config, "moe_intermediate_size", config.intermediate_size)
        self.shared_expert_intermediate_size = getattr(config, "shared_expert_intermediate_size", None)
        
        renormalize = getattr(config, "norm_topk_prob", True)
        
        # Router
        self.gate = Qwen3MoeTopKRouter(self.hidden_size, self.num_experts, self.top_k, renormalize=renormalize)
        
        # Experts (模块列表，为了能被 loader.py 正确访问到)
        self.experts = nn.ModuleList([
            Qwen3MLP(self.hidden_size, self.moe_intermediate_size, config.hidden_act, reduce_results=False)
            for _ in range(self.num_experts)
        ])
        
        # 提取权重的形状进行堆叠，用于 fused kernels
        gate_out, gate_in = self.experts[0].gate_up_proj.weight.shape
        down_out, down_in = self.experts[0].down_proj.weight.shape
        
        self.expert_gate_up_weight = nn.Parameter(torch.empty(self.num_experts, gate_out, gate_in))
        self.expert_down_weight = nn.Parameter(torch.empty(self.num_experts, down_out, down_in))
        
        # 将 nn.ModuleList 中专家的权重引用到堆叠的张量上
        for expert_idx, expert in enumerate(self.experts):
            expert.gate_up_proj.weight = nn.Parameter(self.expert_gate_up_weight[expert_idx])
            expert.gate_up_proj.weight.weight_loader = expert.gate_up_proj.weight_loader
            if hasattr(expert.gate_up_proj, "parallel_loader"):
                expert.gate_up_proj.weight.parallel_loader = expert.gate_up_proj.parallel_loader
            
            expert.down_proj.weight = nn.Parameter(self.expert_down_weight[expert_idx])
            expert.down_proj.weight.weight_loader = expert.down_proj.weight_loader
            if hasattr(expert.down_proj, "parallel_loader"):
                expert.down_proj.weight.parallel_loader = expert.down_proj.parallel_loader
        
        # 共享专家
        if self.shared_expert_intermediate_size is not None:
            self.shared_expert = Qwen3MLP(
                self.hidden_size, 
                self.shared_expert_intermediate_size, 
                config.hidden_act,
                reduce_results=False  # 关闭单独 Reduce，统一在最后 Reduce
            )
            self.shared_expert_gate = nn.Linear(self.hidden_size, 1, bias=False)
        else:
            self.shared_expert = None
            self.shared_expert_gate = None

    def forward(self, hidden_states: torch.Tensor):
        # 1. 计算 Shared Expert
        if self.shared_expert is not None:
            shared_output = self.shared_expert(hidden_states)
            if self.shared_expert_gate is not None:
                shared_output = torch.sigmoid(self.shared_expert_gate(hidden_states)) * shared_output
        else:
            shared_output = None
        
        # 2. 计算 Routed Experts (纯 Triton 实现)
        original_shape = hidden_states.shape
        hidden_states_flat = hidden_states.view(-1, self.hidden_size)
        
        # 路由
        routing_weights, routing_indices = self.gate(hidden_states_flat)
        final_output = torch.zeros_like(hidden_states_flat)
        
        num_tokens = hidden_states_flat.size(0)
        expert_ids = routing_indices.reshape(-1)
        token_ids = torch.arange(num_tokens, device=hidden_states_flat.device).repeat_interleave(self.top_k)
        weights = routing_weights.reshape(-1).to(hidden_states_flat.dtype)
        
        # 按照 Expert ID 排序，使得相同专家的 Token 连续，方便 Triton 的 Grouped GEMM 处理
        order = torch.argsort(expert_ids)
        expert_ids = expert_ids[order]
        token_ids = token_ids[order]
        weights = weights[order]
        
        x_sorted = hidden_states_flat[token_ids]
        unique_experts, counts = torch.unique_consecutive(expert_ids, return_counts=True)
        offsets = (torch.cumsum(counts, dim=0) - counts).to(torch.int32)
        
        # 调用 Triton Grouped GEMM: Gate & Up Proj
        gate_out = grouped_triton_matmul(
            x_sorted,
            self.expert_gate_up_weight[unique_experts],
            counts.to(torch.int32),
            offsets,
        )
        
        x1, x2 = gate_out.chunk(2, dim=-1)
        act = F.silu(x1) * x2
        act = act * weights.unsqueeze(-1)
        
        # 调用 Triton Grouped GEMM: Down Proj
        expert_output = grouped_triton_matmul(
            act,
            self.expert_down_weight[unique_experts],
            counts.to(torch.int32),
            offsets,
        )
        
        # 将计算结果根据原始 Token ID 写回
        final_output.index_add_(0, token_ids, expert_output.to(final_output.dtype))
        
        final_output = final_output.view(original_shape)
        
        if shared_output is not None:
            final_output = final_output + shared_output
            
        # 所有专家结果累加完毕后，进行一次统一的 All-Reduce (仅在 TP > 1 时触发)
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(final_output)
            
        return final_output


# ============= 层级分支 =============

class Qwen3DecoderLayer(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
        layer_idx: int = 0,
    ) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', False),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        
        # --- 动态分支判断逻辑 ---
        mlp_only_layers = getattr(config, "mlp_only_layers", [])
        decoder_sparse_step = getattr(config, "decoder_sparse_step", 1)
        
        self.use_moe = (
            getattr(config, "num_experts", 0) > 0
            and layer_idx not in mlp_only_layers
            and (layer_idx + 1) % decoder_sparse_step == 0
        )
        
        if self.use_moe:
            # 路由到纯 Triton MoE 模块
            self.mlp = Qwen3MoeSparseMoeBlock(config)
        else:
            # 维持原有的 Dense 模块
            self.mlp = Qwen3MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                reduce_results=True,  # Dense 层需要立即 Reduce
            )
            
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3Model(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            Qwen3DecoderLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3ForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: Qwen3Config
    ) -> None:
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.model(input_ids, positions)
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.lm_head(hidden_states)
        return logits