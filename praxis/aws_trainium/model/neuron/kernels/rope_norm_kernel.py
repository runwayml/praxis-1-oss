"""RoPE + QK RMSNorm kernel for the policy attention (contract qk_rope_norm_kernel).

MultiheadAttention projects Q/K/V into one BSD tensor [S, (h + 2 kv) * d] (the QKV kernel's
output), then rotates and normalizes Q and K per head. In the framework that glue runs as
XLA ops whose layouts (the strided head views, the interleaved RoPE table) cost transposes
before attention_cte. qk_rope_norm reads the BSD projection and the contiguous (cos, sin)
RoPE table, does RoPE and the QK RMSNorm in FP32, and writes head-major q [h, S, d],
k [kv, S, d], v [kv, S, d]: the layout attention_cte reads (tp_q / tp_k True).

Rounding: the compiled model keeps ApplyRoPE's FP32 result through the FP32 QK norm
(neuronx-cc elides the BF16 cast between them) and rounds once to BF16. The kernel does the
same, so it matches the compiled framework path bit for bit up to rsqrt ulps (not eager
PyTorch, which rounds after RoPE).
"""
import nki
import nki.isa as nisa
import nki.language as nl

_TILE = 128


@nki.jit
def qk_rope_norm(qkv, rope, q_gamma, k_gamma, num_q_heads, num_kv_heads, eps):
    """RoPE and QK RMSNorm of a BSD QKV projection, written head-major for attention_cte.

    qkv [S, I] BF16 (Q | K | V heads first, any further columns ignored); rope [2, S, d/2] FP32
    (cos, sin); q_gamma / k_gamma [1, d] FP32 (the RMSNorm scale 1 + w). Returns q [h, S, d],
    k [kv, S, d], v [kv, S, d] in BF16. The two LNC2 cores take alternate 128-row tiles.
    """
    tokens, width = qkv.shape
    _, _, half = rope.shape
    dim = 2 * half
    rotated = num_q_heads + num_kv_heads
    heads = rotated + num_kv_heads
    if not (dim == q_gamma.shape[1] == k_gamma.shape[1] and heads * dim <= width):
        raise ValueError('qk_rope_norm: inconsistent QKV width')
    programs, program = nl.num_programs(0), nl.program_id(0)
    q_out = nl.ndarray((num_q_heads, tokens, dim), dtype=qkv.dtype, buffer=nl.shared_hbm)
    k_out = nl.ndarray((num_kv_heads, tokens, dim), dtype=qkv.dtype, buffer=nl.shared_hbm)
    v_out = nl.ndarray((num_kv_heads, tokens, dim), dtype=qkv.dtype, buffer=nl.shared_hbm)
    gamma = nl.ndarray((_TILE, rotated, dim), dtype=nl.float32, buffer=nl.sbuf)
    for head in range(rotated):
        source = q_gamma if head < num_q_heads else k_gamma
        nisa.dma_copy(dst=gamma[:, head, :], src=source.ap(pattern=[[0, _TILE], [1, dim]], offset=0))

    for index, start in enumerate(range(0, tokens, _TILE)):
        if index % programs != program:
            continue
        size = min(_TILE, tokens - start)
        values = nl.ndarray((_TILE, heads, dim), dtype=qkv.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=values[0:size], src=qkv.ap(pattern=[[width, size], [dim, heads], [1, dim]],
                                                     offset=start * width))
        cos = nl.ndarray((_TILE, half), dtype=nl.float32, buffer=nl.sbuf)
        sin = nl.ndarray((_TILE, half), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cos[0:size], src=rope[0, start:start + size, :])
        nisa.dma_copy(dst=sin[0:size], src=rope[1, start:start + size, :])
        cos_v = cos[0:size].expand_dim(1).broadcast(1, rotated)
        sin_v = sin[0:size].expand_dim(1).broadcast(1, rotated)
        low, high = values[0:size, 0:rotated, 0:half], values[0:size, 0:rotated, half:dim]
        # x0 * c - x1 * s and x1 * c + x0 * s in FP32.
        roped = nl.ndarray((_TILE, rotated, dim), dtype=nl.float32, buffer=nl.sbuf)
        terms = []
        for data, trig in ((low, cos_v), (high, sin_v), (high, cos_v), (low, sin_v)):
            term = nl.ndarray((_TILE, rotated, half), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=term[0:size], data1=data, data2=trig, op=nl.multiply)
            terms.append(term)
        nisa.tensor_tensor(dst=roped[0:size, :, 0:half], data1=terms[0][0:size], data2=terms[1][0:size], op=nl.subtract)
        nisa.tensor_tensor(dst=roped[0:size, :, half:dim], data1=terms[2][0:size], data2=terms[3][0:size], op=nl.add)
        # RMSNorm per head in FP32: x * rsqrt(mean(x^2) + eps) * (1 + w), rounded once to BF16.
        squares = nl.ndarray((_TILE, rotated, dim), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=squares[0:size], data1=roped[0:size], data2=roped[0:size], op=nl.multiply)
        sums = nl.ndarray((_TILE, rotated), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=sums[0:size], data=squares[0:size], op=nl.add, axis=2)
        scale = nl.ndarray((_TILE, rotated), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=scale[0:size], op=nl.rsqrt, data=sums[0:size], scale=1.0 / dim, bias=eps)
        normed = nl.ndarray((_TILE, rotated, dim), dtype=qkv.dtype, buffer=nl.sbuf)
        for head in range(rotated):
            nisa.scalar_tensor_tensor(dst=normed[0:size, head, :], data=roped[0:size, head, :], op0=nl.multiply,
                                      operand0=scale[0:size, head:head + 1], op1=nl.multiply,
                                      operand1=gamma[0:size, head, :])
        nisa.dma_copy(dst=q_out.ap(pattern=[[dim, size], [tokens * dim, num_q_heads], [1, dim]], offset=start * dim),
                      src=normed[0:size, 0:num_q_heads, :])
        nisa.dma_copy(dst=k_out.ap(pattern=[[dim, size], [tokens * dim, num_kv_heads], [1, dim]], offset=start * dim),
                      src=normed[0:size, num_q_heads:rotated, :])
        nisa.dma_copy(dst=v_out.ap(pattern=[[dim, size], [tokens * dim, num_kv_heads], [1, dim]], offset=start * dim),
                      src=values[0:size, rotated:heads, :])
    return q_out, k_out, v_out



def _make_native_call():
    from torch_neuronx import wrap_nki
    return wrap_nki(qk_rope_norm)


def _stamp(value):
    return (id(value), value._version, tuple(value.shape), value.dtype, value.device)


def reject_prepared_reload(*args):
    raise RuntimeError('Prepared RoPE/norm requires a fresh attention module')


class FusedRoPENorm:
    """Pinned PR29 kernel, with frozen loaded policy encoder norm scales only.

    The original QKV projection, source positions, attention and output finish
    are retained. Compiler-specific intermediate rounding needs native proof.
    """
    def __init__(self, attention):
        import math
        import torch
        q, k = attention.q_norm, attention.k_norm
        weights = (q.weight, k.weight)
        device = attention.q_proj_weight.device
        if (attention.rope_after_norm or attention.kv_bias is not None
                or attention.head_size != _TILE or attention._context_parallel
                or attention.num_heads != 3 or attention.kv_num_heads != 1
                or attention._qkv_kernel is None
                or q.cast_input_dtype != torch.float32 or k.cast_input_dtype != torch.float32
                or q.normalized_shape != (_TILE,) or k.normalized_shape != (_TILE,)
                or q.eps != k.eps or not math.isfinite(q.eps) or q.eps <= 0
                or any(w.device.type == 'meta' or w.device != device or w.requires_grad
                       or w.dtype != torch.bfloat16 or w.shape != (_TILE,) for w in weights)):
            raise ValueError('Require frozen loaded BF16 TP8 encoder norms, d128, Q3/KV1, FP32 norm and RoPE-before-norm')
        self.attention = attention
        self.num_heads, self.kv_num_heads = attention.num_heads, attention.kv_num_heads
        self.eps = q.eps
        self.q_gamma = (1 + q.weight.detach().cpu().float())[None].to(device)
        self.k_gamma = (1 + k.weight.detach().cpu().float())[None].to(device)
        self._source_stamps = tuple(_stamp(w) for w in weights)
        self._gamma_stamps = tuple(_stamp(w) for w in (self.q_gamma, self.k_gamma))
        self._call = _make_native_call()
        self.encoder_only = True
        attention.register_load_state_dict_pre_hook(reject_prepared_reload)

    def validate_loaded_weights(self):
        q, k = self.attention.q_norm, self.attention.k_norm
        if (tuple(_stamp(w) for w in (q.weight, k.weight)) != self._source_stamps
                or tuple(_stamp(w) for w in (self.q_gamma, self.k_gamma)) != self._gamma_stamps
                or q.eps != self.eps or k.eps != self.eps):
            raise RuntimeError('Prepared RoPE/norm weights are stale; construct a fresh model')

    def __call__(self, qkv, rope):
        import torch
        if (qkv.ndim != 3 or qkv.shape[0] != 1 or qkv.shape[-1] != 640
                or qkv.dtype != torch.bfloat16 or qkv.device != self.q_gamma.device
                or rope.ndim != 3 or tuple(rope.shape) != (2, qkv.shape[1], 64)
                or rope.dtype != torch.float32 or rope.device != qkv.device):
            raise ValueError('Require BF16 [1,S,640] QKV and matching contiguous FP32 [2,S,64] RoPE')
        rope = rope.contiguous()
        q, k, v = self._call[2](qkv[0], rope, self.q_gamma, self.k_gamma,
                               self.num_heads, self.kv_num_heads, self.eps)
        return q[None], k[None], v[None]


def build_rope_norm(attention):
    return FusedRoPENorm(attention)


def pack_rope_table(rope):
    """Reorder the exact existing trigonometric values on CPU, with no math."""
    import torch
    if (rope.ndim != 4 or rope.shape[0] != 1 or tuple(rope.shape[-2:]) != (64, 2)
            or rope.dtype != torch.float32):
        raise ValueError('Require original policy FP32 [1,S,64,2] RoPE table')
    return rope.detach().cpu()[0].movedim(-1, 0).contiguous().to(rope.device)


def configure_model(model):
    from praxis.aws_trainium.model import contract
    enabled = contract.ENABLED_FEATURES.get('encoder_rope_norm_kernel', False)
    if type(enabled) is not bool:
        raise ValueError('encoder_rope_norm_kernel must be bool')
    if enabled and (not contract.ENABLED_FEATURES.get('encoder_sequence_parallel')
            or not contract.ENABLED_FEATURES.get('qkv_projection_kernel')):
        raise ValueError('Encoder RoPE/norm requires selected SP and QKV projection kernel')
    encoder = model.denoiser.encoder
    for block in encoder.core.blocks:
        block.mha._encoder_rope_norm_enabled = enabled
    if enabled:
        # Keep the source position IDs and prepared table untouched. Only the
        # selected per-depth encoder tables change physical layout at setup.
        encoder._encoder_rope_norm_reuse_tables = {
            depth: pack_rope_table(rope[:, len(plan.source_indices)-plan.chunk_tokens:])
            for depth, (plan, rope) in encoder._target_plans.items()}
        encoder._target_plans = {depth: (plan, pack_rope_table(rope))
                                 for depth, (plan, rope) in encoder._target_plans.items()}
    for block in model.denoiser.decoder.decoder.core.blocks:
        if getattr(block.mha, '_encoder_rope_norm_enabled', False):
            raise ValueError('Decoder RoPE/norm fusion is outside this candidate')


def bind_request_guards(model):
    owners = tuple(block.mha._rope_norm_kernel for block in model.denoiser.encoder.core.blocks
                   if block.mha._rope_norm_kernel is not None)
    if owners and len(owners) != 14:
        raise ValueError('Require all14 encoder RoPE/norm modules')
    model._encoder_rope_norm_owners = owners
    for owner in owners:
        owner.validate_loaded_weights()


def execution_witness(model, expected):
    owners = getattr(model, '_encoder_rope_norm_owners', ())
    if len(owners) != (14 if expected else 0):
        raise ValueError('Encoder RoPE/norm activation differs')
    for block in model.denoiser.encoder.core.blocks:
        owner = block.mha._rope_norm_kernel
        if (owner is not None) is not expected:
            raise ValueError('Partial encoder RoPE/norm activation')
        if owner is not None:
            if owner not in owners or owner.attention is not block.mha or not owner.encoder_only:
                raise ValueError('Foreign RoPE/norm scales')
            owner.validate_loaded_weights()
    if any(block.mha._rope_norm_kernel is not None for block in model.denoiser.decoder.decoder.core.blocks):
        raise ValueError('Decoder RoPE/norm fusion was enabled')
    return dict(enabled=expected, encoder_modules=len(owners), decoder_enabled=False,
        position_ids='unchanged policy source IDs', rope_table='same FP32 trig values in [2,S,64] layout',
        qk_compute='PR29 FP32 RoPE and RMSNorm, one BF16 output',
        compiled_reference_equivalence_required=True, request_stale_weight_guards=True)
