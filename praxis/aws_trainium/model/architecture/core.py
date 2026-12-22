from __future__ import annotations
from typing import Any
import einops
import torch
from torch import Tensor, nn
from praxis.aws_trainium.model import contract
from praxis.aws_trainium.model.contract import TRUNK_DIM, ENCODER_TAP_BLOCKS, FUTURE_SHAPE, REGISTER_TOKENS, POLICY_WORKERS
from praxis.aws_trainium.model.neuron.parallel import (ShardSpec, set_shard_spec, check_row_operands, row_parallel_finish,
                                   sp_gather, sp_kwargs)

HEAD_DIM, QUERY_HEADS, KV_HEADS = 128, 24, 8
DENSE_FFN_DIM = 11520
ENCODER_LAYERS, DECODER_LAYERS = 14, 6
ENCODER_DENSE_LAYERS, DECODER_DENSE_LAYERS = 2, 1

def _require_neuron_setup(*args, **kwargs):
    raise RuntimeError('Call configure_neuron_model before constructing the model')

FlexSDPA = RoPECacheBuilder = EPMoE = _require_neuron_setup

def modulate(x: torch.Tensor, mu: torch.Tensor, var: torch.Tensor):
    return (x.float() * var.float() + mu.float()).to(x.dtype)

class CompactModulation(nn.Linear):

    def forward(self, x, conditioning):
        """Modulate the decoder state ``x`` [1, R + 4N, C] with the projection of ``conditioning``.

        ``conditioning`` is compact, [1, R + N, C]: the R registers, then one row per 2x2
        spatial block of the decoder grid (N = frames * height * width at latent resolution).
        Each block's mean and scale apply to its four rows of x.
        """
        batch, rows, channels = x.shape
        _, _, frames, height, width = FUTURE_SHAPE
        registers = REGISTER_TOKENS
        if (conditioning.shape != (batch, registers + frames * height * width, channels)
                or channels != self.in_features or self.out_features != 2 * channels
                or rows != registers + frames * height * width * 4):
            raise ValueError('Require fixed compact decoder conditioning and state')
        projected = nn.functional.linear(conditioning, self.weight, self.bias)
        mean, scale = projected.chunk(2, dim=-1)
        scale = 1 + scale  # Preserve BF16 rounding before FP32 modulation.
        first = modulate(x[:, :registers], mean[:, :registers], scale[:, :registers])
        mean = mean[:, registers:].reshape(batch, frames, height, 1, width, 1, channels)
        scale = scale[:, registers:].reshape(batch, frames, height, 1, width, 1, channels)
        spatial = x[:, registers:].reshape(batch, frames, height, 2, width, 2, channels)
        last = modulate(spatial, mean, scale).reshape(batch, rows - registers, channels)
        return torch.cat((first, last), dim=1)

class TimestepEmbedding(nn.Module):

    def __init__(self, dim: int=128):
        super().__init__()
        self.freqs: Tensor
        self.phases: Tensor
        self.register_buffer('freqs', torch.randn(1, dim))
        self.register_buffer('phases', torch.rand(1, dim))

    def forward(self, x: Tensor) -> Tensor:
        with torch.no_grad():
            x = modulate(x[..., None], self.phases, self.freqs)
            x = (x * 2 * torch.pi).cos() * 0.5
        return x

class RMSNorm(nn.Module):

    def __init__(self, normalized_shape, *, eps=1e-06, cast_input_dtype=None):
        super().__init__()
        self.normalized_shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        self.eps = eps
        self.cast_input_dtype = cast_input_dtype
        self.weight = nn.Parameter(torch.zeros(self.normalized_shape))

    def forward(self, x):
        weight = self.weight
        if self.cast_input_dtype is not None:
            orig_dtype = x.dtype
            x = x.to(self.cast_input_dtype)
            weight = weight.to(self.cast_input_dtype)
        weight = 1 + weight
        out = torch.nn.functional.rms_norm(x, self.normalized_shape, weight=weight, eps=self.eps)
        if self.cast_input_dtype is not None:
            out = out.to(orig_dtype)
        return out

class ApplyRoPE(nn.Module):

    def forward(self, q: Tensor, k: Tensor, rope_cache: Tensor) -> tuple[Tensor, Tensor]:
        orig_dtype = q.dtype
        q0, q1 = q.float().chunk(2, dim=-1)
        k0, k1 = k.float().chunk(2, dim=-1)
        batch, heads, seq_len, half_head_size = q0.shape
        if rope_cache.ndim == 3:
            rope_cache0, rope_cache1 = (part[None, :, :, None] for part in rope_cache.float())
        else:
            rope_cache0, rope_cache1 = rope_cache.float().chunk(2, dim=-1)
        assert rope_cache0.shape[1] == seq_len and rope_cache0.shape[2] == half_head_size and (rope_cache0.shape[3] == 1), f'rope_cache0.shape={rope_cache0.shape!r} seq_len={seq_len!r} half_head_size={half_head_size!r}'
        rope_cache0 = rope_cache0.reshape(-1, 1, seq_len, half_head_size)
        rope_cache1 = rope_cache1.reshape(-1, 1, seq_len, half_head_size)
        q_out = torch.stack([q0 * rope_cache0 - q1 * rope_cache1, q1 * rope_cache0 + q0 * rope_cache1], dim=-2)
        k_out = torch.stack([k0 * rope_cache0 - k1 * rope_cache1, k1 * rope_cache0 + k0 * rope_cache1], dim=-2)
        q = q_out.flatten(-2).to(orig_dtype)
        k = k_out.flatten(-2).to(orig_dtype)
        return (q, k)

def _tp_weight(rows: int, cols: int, *, dim: int) -> nn.Parameter:
    # A rank-local [out, in] weight that holds one of POLICY_WORKERS slices along dim.
    weight = nn.Parameter(torch.empty(rows, cols))
    return set_shard_spec(weight, ShardSpec(dim=dim, size=(rows, cols)[dim], num_shards=POLICY_WORKERS))

class MultiheadAttention(nn.Module):
    """Gated GQA attention, sharded by head across the policy TP group.

    Q/K/V and the gate are column-parallel; the output projection is row-parallel
    and all-reduces its BF16 partial before the replicated FP32 bias.
    """
    # Model parameter name -> unchanged checkpoint key, relative to this module.
    CHECKPOINT_KEYS = {'q_proj_weight': 'in_proj.q_weight', 'k_proj_weight': 'in_proj.k_weight',
                       'v_proj_weight': 'in_proj.v_weight', 'gate_proj_weight': 'gate_proj.weight',
                       'o_proj_weight': 'out_proj.weight', 'o_proj_bias': 'out_proj.bias'}

    def __init__(self, *, context_parallel=False):
        super().__init__()
        self._context_parallel = context_parallel
        if type(context_parallel) is not bool:
            raise ValueError("context_parallel must be bool")
        if QUERY_HEADS % POLICY_WORKERS or KV_HEADS % POLICY_WORKERS:
            raise ValueError('Both query and KV head counts must divide TP degree')
        self.head_size = HEAD_DIM
        degree = 1 if context_parallel else POLICY_WORKERS
        self.num_heads = QUERY_HEADS // degree
        self.kv_num_heads = KV_HEADS // degree
        self.apply_rope = ApplyRoPE()
        self.rope_after_norm = False
        q_dim, kv_dim = self.num_heads * HEAD_DIM, self.kv_num_heads * HEAD_DIM
        make_weight = (lambda rows, cols, dim: nn.Parameter(torch.empty(rows, cols))) if context_parallel else _tp_weight
        self.q_proj_weight = make_weight(q_dim, TRUNK_DIM, dim=0)
        self.k_proj_weight = make_weight(kv_dim, TRUNK_DIM, dim=0)
        self.v_proj_weight = make_weight(kv_dim, TRUNK_DIM, dim=0)
        self.sdpa = FlexSDPA()
        self.gate_proj_weight = make_weight(self.num_heads, TRUNK_DIM, dim=0)
        self.q_norm = RMSNorm(HEAD_DIM, cast_input_dtype=torch.float32)
        self.k_norm = RMSNorm(HEAD_DIM, cast_input_dtype=torch.float32)
        self.o_proj_weight = make_weight(TRUNK_DIM, q_dim, dim=1)
        self.o_proj_bias = nn.Parameter(torch.empty(TRUNK_DIM))
        self.kv_bias = None
        # nkilib kernel objects, built by prepare_kernels() at compile time
        # (when weights are real). None = disabled / stock path.
        self._qkv_kernel = None
        self._outproj_kernel = None
        self._gated_oproj_kernel = None
        self._rope_norm_kernel = None

    def qkv_proj(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        q = nn.functional.linear(x, self.q_proj_weight)
        k = nn.functional.linear(x, self.k_proj_weight)
        v = nn.functional.linear(x, self.v_proj_weight)
        return (q, k, v)

    def gate(self, x: Tensor) -> Tensor:
        return nn.functional.linear(x, self.gate_proj_weight)

    def o_proj(self, x: Tensor, sp_len: int | None=None) -> Tensor:
        # sp_len: x holds all sp_len rows; reduce-scatter so each rank keeps its token shard.
        check_row_operands(x, self.o_proj_weight)
        partial = nn.functional.linear(x, self.o_proj_weight).float()
        if self._context_parallel:
            return (partial + self.o_proj_bias.float()).to(x.dtype)
        return row_parallel_finish(partial, self.o_proj_bias, x.dtype, sp_len=sp_len)

    def prepare_kernels(self):
        """Build the QKV / output-projection kernels from this module's own
        loaded weights, gated by contract.ENABLED_FEATURES. Called from
        compile_regions (weights real), mirroring the MoE compile hook; no
        .forward reassignment.
        """
        if contract.ENABLED_FEATURES.get('qkv_projection_kernel'):
            if self._context_parallel:
                from praxis.aws_trainium.model.neuron.decoder_cp import SeparateFullQKV, reject_prepared_reload
                self._qkv_kernel = SeparateFullQKV(self.q_proj_weight, self.k_proj_weight, self.v_proj_weight, self.head_size)
                if not getattr(self, "_cp_reload_guard", False):
                    self.register_load_state_dict_pre_hook(reject_prepared_reload)
                    self._cp_reload_guard = True
            else:
                from praxis.aws_trainium.model.neuron.qkv_nkilib import build_fused_qkv
                self._qkv_kernel = build_fused_qkv(self)
        if getattr(self, '_encoder_rope_norm_enabled', False):
            from praxis.aws_trainium.model.neuron.kernels.rope_norm_kernel import build_rope_norm
            self._rope_norm_kernel = build_rope_norm(self)
        if getattr(self, '_encoder_gated_oproj_enabled', False):
            from praxis.aws_trainium.model.neuron.kernels.gated_oproj_kernel import build_gated_output_projection
            if self._context_parallel:
                raise ValueError('Decoder gated projection is excluded')
            self._gated_oproj_kernel = build_gated_output_projection(self)
        if contract.ENABLED_FEATURES.get('output_projection_kernel'):
            from praxis.aws_trainium.model.neuron.outproj_nkilib import build_fused_outproj
            self._outproj_kernel = build_fused_outproj(self)
        return self

    # The two projection entry points below are shared by forward() (decoder
    # blocks) and the encoder prefix helpers (prefix_cache._project/_attend,
    # encoder_preparation), so every attention path uses the same kernels.

    def project_qkv(self, x: Tensor, *, split=True) -> tuple[Tensor, Tensor, Tensor] | Tensor:
        """QKV projection: the fused kernel when built, else qkv_proj."""
        if self._qkv_kernel is not None:
            return self._qkv_kernel(x) if split else self._qkv_kernel(x, split=False)
        values = self.qkv_proj(x)
        return values if split else torch.cat(values, dim=-1)

    def attend_and_project(self, x: Tensor, q: Tensor, k: Tensor, v: Tensor, *,
                           sp_len: int | None=None, **sdpa_kwargs) -> Tensor:
        """Gated attention + output projection (+ TP all-reduce).

        q/k/v are [B, h, S, D] after RoPE / QK-norm; the gate comes from x,
        the rows q was projected from. With sp_len, x holds all sp_len rows and
        the output projection reduce-scatters to this rank's token shard.
        """
        if self._gated_oproj_kernel is not None:
            if self._context_parallel or sp_len is None:
                raise ValueError('Gated output candidate requires encoder SP exit')
            pieces = self.sdpa.region_outputs(q, k, v, **sdpa_kwargs)
            partial = self._gated_oproj_kernel(pieces, x, self.gate_proj_weight)
            return row_parallel_finish(partial, self.o_proj_bias, q.dtype, sp_len=sp_len)
        g = einops.rearrange(self.gate(x).sigmoid(), 'b s h -> b h s 1')
        attn = self.sdpa(q, k, v, **sdpa_kwargs) * g      # [B, N, S, D]
        if self._outproj_kernel is not None:
            # The kernel gives the rank-local o_proj partial; finish it like o_proj.
            return row_parallel_finish(self._outproj_kernel(attn), self.o_proj_bias, attn.dtype, sp_len=sp_len)
        return self.o_proj(einops.rearrange(attn, 'b h s d -> b s (h d)'), sp_len=sp_len)

    def forward(self, x: Tensor, rope_cache: Tensor | None=None, extra_kwargs: dict[str, Any] | None=None) -> Tensor:
        if extra_kwargs is None:
            extra_kwargs = {}
        q, k, v = self.project_qkv(x)
        hs = self.head_size
        q = einops.rearrange(q, 'b s (h d) -> b h s d', d=hs)
        k = einops.rearrange(k, 'b s (h d) -> b h s d', d=hs)
        v = einops.rearrange(v, 'b s (h d) -> b h s d', d=hs)
        q, k = self.apply_rope(q, k, rope_cache)
        q, k = self.q_norm(q), self.k_norm(k)
        if self._context_parallel:
            from praxis.aws_trainium.model.neuron.decoder_cp import canonical_kv
            k, v = canonical_kv(k, v)
        return self.attend_and_project(x, q, k, v, **extra_kwargs)

class SwiGLUFFN(nn.Module):
    """Dense SwiGLU FFN, sharded along the hidden dimension across the policy TP group.

    The up projections (a, b) are column-parallel; the down projection is
    row-parallel and all-reduces its BF16 partial.
    """
    # Model parameter name -> unchanged checkpoint key, relative to this module.
    CHECKPOINT_KEYS = {'a_weight': '0.linear.a_weight', 'b_weight': '0.linear.b_weight',
                       'down_weight': '1.weight'}

    def __init__(self, *, context_parallel=False):
        super().__init__()
        self._context_parallel = context_parallel
        if type(context_parallel) is not bool:
            raise ValueError("context_parallel must be bool")
        if DENSE_FFN_DIM % POLICY_WORKERS:
            raise ValueError('Dense hidden features must divide TP degree')
        hidden = DENSE_FFN_DIM // (1 if context_parallel else POLICY_WORKERS)
        make_weight = (lambda rows, cols, dim: nn.Parameter(torch.empty(rows, cols))) if context_parallel else _tp_weight
        self.a_weight = make_weight(hidden, TRUNK_DIM, dim=0)
        self.b_weight = make_weight(hidden, TRUNK_DIM, dim=0)
        self.down_weight = make_weight(TRUNK_DIM, hidden, dim=1)
        self._mlp_kernel = None

    def prepare_kernels(self):
        """Build the dense-FFN MLP kernel from this module's own loaded
        weights, gated by contract.ENABLED_FEATURES. Called from
        compile_regions; no .forward reassignment.
        """
        if contract.ENABLED_FEATURES.get('mlp_projection_kernel'):
            from praxis.aws_trainium.model.neuron.mlp_nkilib import build_fused_mlp
            self._mlp_kernel = build_fused_mlp(self)
        return self

    def forward(self, x, sp_len: int | None=None):
        # sp_len: x is this rank's token shard of an sp_len-row sequence. Gather at the
        # column-parallel entry, reduce-scatter at the row-parallel exit. The FFN is
        # token-wise, so it keeps the pad rows: no slice after the gather, no pad before
        # the reduce-scatter.
        if sp_len is not None:
            x = sp_gather(x, sp_len, keep_padding=True)
        if self._mlp_kernel is not None:
            # The kernel gives the rank-local down-projection partial; finish it the same way.
            return row_parallel_finish(self._mlp_kernel(x), None, x.dtype, sp_len=sp_len)
        a = nn.functional.linear(x, self.a_weight)
        b = nn.functional.linear(x, self.b_weight)
        h = nn.functional.silu(a) * b
        check_row_operands(h, self.down_weight)
        partial = nn.functional.linear(h, self.down_weight).float()
        if self._context_parallel:
            return partial.to(h.dtype)
        return row_parallel_finish(partial, None, h.dtype, sp_len=sp_len)

class TransformerBlock(nn.Module):

    def __init__(self, index, *, dense, context_parallel=False):
        super().__init__()
        self._context_parallel = context_parallel
        self._cp8_moe = context_parallel and not dense
        self.register_buffer('s', torch.tensor(1 / (index + 1) ** 0.5))
        self.ln_in = RMSNorm(TRUNK_DIM, cast_input_dtype=torch.float32)
        self.mha = MultiheadAttention(context_parallel=context_parallel)
        self.ln_out = RMSNorm(TRUNK_DIM, cast_input_dtype=torch.float32)
        self.ffn = SwiGLUFFN(context_parallel=context_parallel) if dense else EPMoE()

    def forward(self, x, rope_cache=None, extra_kwargs=None, x_cross_mod=None):
        if extra_kwargs is None:
            extra_kwargs = {}
        attn_input = x_cross_mod if x_cross_mod is not None else x
        x = x + self.mha(self.ln_in(attn_input) * self.s, rope_cache, extra_kwargs)
        if self._cp8_moe:
            from praxis.aws_trainium.model.neuron.decoder_cp import forward_moe
            x = x + forward_moe(self, x)
        else:
            x = x + self.ffn_branch(x)
        return x

    def ffn_branch(self, x, sp_len=None):
        """Return ``ffn(ln_out(x) * s)``. An FFN that sets ``fuses_input_norm`` (the MXFP8 MoE)
        runs ln_out and the scale in its own kernel.

        With ``sp_len`` (encoder sequence parallelism), x is this rank's token shard and so is
        the result. The norm runs on the shard, except in the fused kernel, which gathers x
        and normalizes every row.
        """
        if getattr(self.ffn, 'fuses_input_norm', False):
            return self.ffn.forward_fused_norm(x, self.ln_out, self.s, **sp_kwargs(sp_len))
        return self.ffn(self.ln_out(x) * self.s, **sp_kwargs(sp_len))

class PolicyTransformer(nn.Module):

    def __init__(self, *, decoder=False):
        super().__init__()
        self.rope_cache_builder = RoPECacheBuilder(
            dim=HEAD_DIM, effective_dim=64, base=26000000, efficient_cache_max=1000000)
        layers = DECODER_LAYERS if decoder else ENCODER_LAYERS
        dense_layers = DECODER_DENSE_LAYERS if decoder else ENCODER_DENSE_LAYERS
        from praxis.aws_trainium.model.neuron.decoder_cp import enabled
        self._context_parallel = decoder and enabled()
        self.blocks = nn.ModuleList([TransformerBlock(i, dense=i < dense_layers, context_parallel=self._context_parallel) for i in range(layers)])
        self.modulators = nn.ModuleList([
            CompactModulation(TRUNK_DIM, 2 * TRUNK_DIM) for _ in range(DECODER_LAYERS)
        ]) if decoder else None
        self.tap_blocks = () if decoder else ENCODER_TAP_BLOCKS
        self.tap_features = []
        self.tap_block0_input = None

    def block_forward(self, index, x, rope_cache, x_mod, extra_kwargs):
        if self.modulators is not None:
            if self._context_parallel:
                from praxis.aws_trainium.model.neuron.decoder_cp import modulate_local
                rows = getattr(self, '_cp_modulation_rows', None)
                if rows is None:
                    raise RuntimeError('Decoder CP8 needs decoder_cp.prepare_model before its forward')
                x = modulate_local(self.modulators[index], x, x_mod, rows)
            else:
                x = self.modulators[index](x, x_mod)
        return self.blocks[index](x, rope_cache, extra_kwargs, x_cross_mod=None)
