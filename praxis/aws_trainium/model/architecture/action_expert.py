import torch
import torch.nn.functional as F
from torch import nn
import math
from praxis.aws_trainium.model.neuron.attention import masked_attention
from praxis.aws_trainium.model.contract import CHUNK_FRAMES, CHUNK_TOKENS, ENCODER_GLOBAL_TOKENS, MAX_HISTORY

class EmbedTimesteps(nn.Module):

    def __init__(self, frequency_embedding_size: int, dim_out: int, max_period: float=10000, bias_last: bool=True):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.max_period = max_period
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, dim_out), nn.SiLU(), nn.Linear(dim_out, dim_out, bias=bias_last))

    def timestep_embedding(self, timesteps: torch.Tensor, frequency_embedding_size: int) -> torch.Tensor:
        half = frequency_embedding_size // 2
        freqs = torch.exp(-math.log(self.max_period) * torch.arange(start=0, end=half, device=timesteps.device, dtype=torch.float32) / half).to(dtype=timesteps.dtype)
        args = timesteps.unsqueeze(-1) * freqs.unsqueeze(0)
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(dtype=self.mlp[0].weight.dtype)
        return embedding

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        embedding = self.timestep_embedding(timesteps, self.frequency_embedding_size)
        return self.mlp(embedding)

def pad_target_taps(taps, target_chunk):
    """Encoder taps padded to the depth-3 layout: zero rows between the global and trunk rows.

    Taps keep the target chunk last, so the padding gives every depth the same
    velocity input shapes. The encoder graph calls this, so the padding costs no
    separate device program; depth-3 taps pass through untouched.
    """
    padding = (MAX_HISTORY - target_chunk) * CHUNK_TOKENS
    if not padding:
        return list(taps)
    first = taps[0]
    zeros = first.new_zeros((first.shape[0], padding, first.shape[2]))
    return [torch.cat((tap[:, :ENCODER_GLOBAL_TOKENS], zeros, tap[:, ENCODER_GLOBAL_TOKENS:]), dim=1) for tap in taps]

def _batch_view(value):
    # Rebuild the size-1 batch dim so its stride no longer encodes the source
    # tensor's row count; Dynamo guards every stride, size-1 dims included.
    return value[0][None]

def rms_norm(x: torch.Tensor, dim: int=-1, eps: float=0.0001) -> torch.Tensor:
    mean_sq = torch.mean(x ** 2, dim=dim, keepdim=True, dtype=torch.float32)
    scale = torch.rsqrt(mean_sq + eps)
    output = x.to(torch.float32) * scale
    return output.to(x.dtype)

class AdaLN(nn.Module):

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor, adaln_embeddings: torch.Tensor) -> torch.Tensor:
        if adaln_embeddings.ndim == 2:
            adaln_embeddings = adaln_embeddings.unsqueeze(1)
        scale = self.proj(F.silu(adaln_embeddings))
        return ((1 + scale.float()) * rms_norm(tokens)).to(dtype=tokens.dtype)

class _ActionTauEncoder(nn.Module):

    def __init__(self, action_patch_dim: int, dim: int):
        super().__init__()
        self.w1 = nn.Linear(action_patch_dim, dim)
        self.tau = EmbedTimesteps(frequency_embedding_size=256, dim_out=dim)
        self.w2 = nn.Linear(2 * dim, dim)
        self.w3 = nn.Linear(dim, dim)

    def forward(self, actions: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        a = self.w1(actions)
        t = self.tau(tau).to(a.dtype)
        assert t.shape[:2] == a.shape[:2], (t.shape, a.shape)
        x = F.silu(self.w2(torch.cat([a, t], dim=-1)))
        return self.w3(x)

class ActionExpertBlock(nn.Module):

    def __init__(self, *, dim: int, num_heads: int, head_dim: int, is_cross: bool, kv_dim: int):
        super().__init__()
        self.is_cross = is_cross
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner = num_heads * head_dim
        self.adaln_attn = AdaLN(dim)
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(kv_dim if is_cross else dim, 2 * inner, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)
        self.adaln_mlp = AdaLN(dim)
        hidden = 4 * dim
        self.mlp_in = nn.Linear(dim, 2 * hidden)
        self.mlp_out = nn.Linear(hidden, dim)

    def forward(module, x, adaln, *, kv_source, mask):
        b, q_len, _ = x.shape
        h = module.adaln_attn(x, adaln)
        q = module.to_q(h)
        kv_input = kv_source if module.is_cross else h
        if kv_input is None:
            raise ValueError('Cross-attention requires trunk features')
        k, v = module.to_kv(kv_input).chunk(2, dim=-1)

        def split(value):
            return value.reshape(b, value.shape[1], module.num_heads, module.head_dim).transpose(1, 2)

        def rms(value):
            variance = torch.mean(value ** 2, dim=-1, keepdim=True, dtype=torch.float32)
            return (value.float() * torch.rsqrt(variance + 0.0001)).to(value.dtype)
        attn = masked_attention(rms(split(q)), rms(split(k)), split(v), mask[None, None])
        x = x + module.to_out(attn.transpose(1, 2).reshape(b, q_len, -1))
        first, second = module.mlp_in(module.adaln_mlp(x, adaln)).chunk(2, dim=-1)
        return x + module.mlp_out(torch.nn.functional.gelu(first, approximate='tanh') * second)

class ActionExpert(nn.Module):

    def __init__(self, *, action_patch_dim: int, proprio_patch_dim: int, trunk_dim: int, dim: int=1024, num_layers: int=16, num_heads: int=16, head_dim: int=64, num_future_per_chunk: int=8, max_chunks: int=16, max_action_tokens: int=64, tap_norm: bool=True, clean_only_conditioning: bool=False):
        super().__init__()
        assert num_layers % 2 == 0, f'num_layers must be even (cross/self pairs): {num_layers}'
        self.num_cross_layers = num_layers // 2
        self.action_patch_dim = action_patch_dim
        self.clean_only_conditioning = clean_only_conditioning
        self.action_encoder = _ActionTauEncoder(action_patch_dim, dim)
        self.timestep_embedder = EmbedTimesteps(frequency_embedding_size=256, dim_out=dim)
        self.action_pos = nn.Embedding(max_action_tokens, dim)
        self.future_tokens = nn.Parameter(torch.zeros(num_future_per_chunk, dim))
        self.future_chunk_embed = nn.Embedding(max_chunks, dim)
        self.proprio_token = nn.Parameter(torch.zeros(1, dim))
        self.embed_proprio = nn.Linear(proprio_patch_dim, dim) if proprio_patch_dim > 0 else None
        self.tap_proj = nn.Linear(trunk_dim, dim, bias=False)
        self.text_proj = nn.Linear(trunk_dim, dim, bias=False)
        self.tap_norm_scale: nn.Parameter | None = nn.Parameter(torch.ones(trunk_dim)) if tap_norm else None
        self.blocks = nn.ModuleList([ActionExpertBlock(dim=dim, num_heads=num_heads, head_dim=head_dim, is_cross=i % 2 == 0, kv_dim=dim) for i in range(num_layers)])
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-06)
        self.head = nn.Linear(dim, action_patch_dim)
        # All-true masks, sliced per call. As a graph input the mask keeps masked
        # attention unfolded; an in-graph constant mask folds into an exp pattern
        # that neuronx-cc fails to legalize (NCC_ILSA902).
        mask_shape = (1 + num_future_per_chunk + CHUNK_FRAMES, ENCODER_GLOBAL_TOKENS + (MAX_HISTORY + 1) * CHUNK_TOKENS)
        self.register_buffer('_attention_mask', torch.empty(mask_shape, dtype=torch.bool), persistent=False)

    def initialize_runtime_buffers(self, device):
        self._attention_mask = torch.ones(self._attention_mask.shape, dtype=torch.bool).to(device)
        # Per-depth graph inputs, so one velocity graph serves every history depth:
        # the cross mask hides the zero rows that left-pad trunk taps to the depth-3
        # layout, and index tensors select the chunk's embedding rows.
        self._depth_inputs = []
        for depth in range(MAX_HISTORY + 1):
            cross_mask = torch.ones(self._attention_mask.shape, dtype=torch.bool)
            cross_mask[:, ENCODER_GLOBAL_TOKENS:ENCODER_GLOBAL_TOKENS + (MAX_HISTORY - depth) * CHUNK_TOKENS] = False
            positions = torch.arange(depth * CHUNK_FRAMES, (depth + 1) * CHUNK_FRAMES)
            self._depth_inputs.append(tuple(value.to(device) for value in (cross_mask, positions, torch.tensor([depth]))))

    def forward(module, *, actions, proprio, time, target_chunk, trunk_features, global_tokens, projection_cache=None):
        if type(target_chunk) is not int or target_chunk not in range(MAX_HISTORY + 1):
            raise ValueError('target_chunk must be an integer in [0, 3]')
        if actions.shape[1] != CHUNK_FRAMES or proprio.shape[1] != 1:
            raise ValueError('Expected one action chunk and current boundary')
        if len(trunk_features) != module.num_cross_layers:
            raise ValueError('Missing source encoder tap features')
        if module.clean_only_conditioning:
            raise ValueError('Target pruning implements the trained noised-video conditioning, not the clean-only ablation')
        if any(feat.shape[1] != (MAX_HISTORY + 1) * CHUNK_TOKENS for feat in trunk_features):
            raise ValueError('Trunk taps must arrive padded by pad_target_taps')
        cross_mask, positions, chunk = module._depth_inputs[target_chunk]
        return module.velocity(actions=actions, proprio=_batch_view(proprio), time=time,
            trunk_features=[_batch_view(feat) for feat in trunk_features], global_tokens=_batch_view(global_tokens),
            cross_mask=cross_mask, positions=positions, chunk=chunk, projection_cache=projection_cache)

    def velocity(module, *, actions, proprio, time, trunk_features, global_tokens, cross_mask, positions, chunk, projection_cache):
        b, _, _ = actions.shape
        selected = actions.to(global_tokens.dtype)
        tau = torch.full((b, CHUNK_FRAMES), time, device=selected.device)
        act = module.action_encoder(selected, tau)
        act = act + module.action_pos(positions)[None].to(act.dtype)
        future = module.future_tokens[None].expand(b, -1, -1)
        future = future + module.future_chunk_embed(chunk)[None].to(future.dtype)
        prop = module.proprio_token[None].expand(b, 1, -1).to(act.dtype)
        if module.embed_proprio is not None:
            prop = prop + module.embed_proprio(proprio.to(prop.dtype))
        x = torch.cat((prop, future.to(act.dtype), act), dim=1)
        adaln = module.timestep_embedder(torch.full((b, x.shape[1]), time, device=x.device)).to(x.dtype)
        text_kv = projection_cache.project_text(module, global_tokens)
        self_mask = module._attention_mask[:x.shape[1], :x.shape[1]]
        cross_index = 0
        for block in module.blocks:
            if block.is_cross:
                feat = trunk_features[cross_index]
                feat = projection_cache.project_tap(module, cross_index, feat)
                kv = torch.cat((text_kv.to(feat.dtype), feat), dim=1)
                x = block(x, adaln, kv_source=kv, mask=cross_mask)
                cross_index += 1
            else:
                x = block(x, adaln, kv_source=None, mask=self_mask)
        return module.head(module.norm_out(x[:, -CHUNK_FRAMES:])).reshape(b, CHUNK_FRAMES, module.action_patch_dim)
