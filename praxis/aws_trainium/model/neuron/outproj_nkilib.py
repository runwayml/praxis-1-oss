"""nkilib output-projection kernel integration (option 1).

Replaces the attention output projection (o_proj) with the nkilib
`output_projection_cte` kernel. In the model, MultiheadAttention ends with:

    x = sdpa(q, k, v) * g          # [B, N, S, D]  (b h s d)
    x = rearrange(x, 'b h s d -> b s (h d)')  # [B, S, N*D]
    x = o_proj(x)                  # [B, S, H]

o_proj is row-parallel: o_proj_weight holds only the rank-local heads,
[H, N_local*D] with N_local = QUERY_HEADS/tp. Each rank computes a PARTIAL
[B, S, H] and parallel.tp_all_reduce sums the partials across ranks.

The output projection stays SHARDED: this kernel computes exactly the rank-local
partial (local N heads, local weight) and returns it. MultiheadAttention then
applies parallel.row_parallel_finish (TP all-reduce + bias), the same exit as the
stock o_proj, so the cross-rank reduction is preserved. The kernel ALSO shards the hidden
dim H across the 2 LNC cores internally (requires H % LNC == 0) — unlike the MLP
kernel it does NOT shard batch*sequence, so an odd prefill S (2201) is fine; no
sequence padding is needed.

Kernel I/O (output_projection_cte):
  attention [B, N, D, S]  (so we transpose the sdpa output S<->D)
  weight    [N*D, H]      (o_proj_weight is [H, N*D] -> transpose)
  -> out    [B, S, H]     (the rank-local partial, pre-reduce)
"""
import torch

_OUTPROJ_H_LNC_MULTIPLE = 2  # kernel shards H across LNC cores: needs H % 2 == 0


def _make_outproj_call():
    from torch_neuronx import wrap_nki
    from nkilib.core.output_projection.output_projection_cte.output_projection_cte import (
        output_projection_cte,
    )
    kernel = wrap_nki(output_projection_cte)

    def call(attn_bnds, weight_ndh):
        return kernel[2](attn_bnds, weight_ndh)

    return call


class FusedOutputProjection:
    """Drop-in replacement for the attention out_proj using output_projection_cte.

    Takes the SDPA output in [B, N, S, D] (the model's `b h s d` layout, already
    multiplied by the gate) and returns the rank-local partial [B, S, H] of
    `o_proj(rearrange(x))`, before the TP all-reduce and the bias. The caller
    finishes it with parallel.row_parallel_finish.
    """

    def __init__(self, weight_ho, *, head_size):
        if weight_ho.dtype != torch.bfloat16:
            raise ValueError('output-projection kernel requires BF16 weight')
        H, ND = weight_ho.shape
        if ND % head_size:
            raise ValueError('out_proj in-features must be head_size-aligned')
        if H % _OUTPROJ_H_LNC_MULTIPLE:
            raise ValueError(f'H={H} must be divisible by LNC={_OUTPROJ_H_LNC_MULTIPLE}')
        self.H = H
        self.num_heads = ND // head_size  # rank-LOCAL head count (sharded)
        self.head_size = head_size
        self._call = _make_outproj_call()
        # kernel wants weight [N*D, H]; o_proj_weight is [H, N*D].
        self._weight = weight_ho.t().contiguous()

    def __call__(self, x_bnsd):
        # x_bnsd: [B, N_local, S, D] (sdpa output * gate, pre-rearrange).
        attn_bnds = x_bnsd.transpose(2, 3).contiguous()   # [B, N, D, S]
        return self._call(attn_bnds, self._weight)         # [B, S, H] local partial


def build_fused_outproj(attention):
    """Build a FusedOutputProjection from a loaded TP-sharded attention module.

    ``attention`` is a MultiheadAttention whose o_proj_weight holds the
    rank-local heads. Called from MultiheadAttention.prepare_kernels at compile
    time. No monkey-patching: the attention module owns and calls the returned
    object on its SDPA output, then finishes the partial itself.
    """
    weight = getattr(attention, 'o_proj_weight', None)
    if weight is None or weight.shape[1] != attention.num_heads * attention.head_size:
        raise RuntimeError('build_fused_outproj requires a TP-sharded o_proj')
    if weight.device.type == 'meta':
        raise RuntimeError('build_fused_outproj requires loaded weights')
    return FusedOutputProjection(weight.data, head_size=attention.head_size)
