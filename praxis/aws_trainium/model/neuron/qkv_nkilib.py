"""nkilib fused-QKV kernel integration (option 1).

Replaces MultiheadAttention.qkv_proj's three separate F.linear calls with the nkilib
`qkv` CTE kernel. On the TP8-sharded model each rank's local projection is
tiny (local Q dim = num_q_heads*d_head, local KV dim = num_kv_heads*d_head):
with TP8 the fused I = (3 + 2*1)*128 = 640, well under the kernel's I<=4096
cap, so one kernel call always suffices. A config with I > 4096 (only the
unsharded I = 5120 case) is rejected rather than split.

The kernel returns BSD = [B, S, I] (Q|K|V concatenated along I). We slice it
back into (q, k, v) exactly as MultiheadAttention.qkv_proj does, so the rest of
MultiheadAttention (rearrange -> RoPE -> q/k norm -> sdpa) is unchanged.

Weight packing: model stores nn.Linear-style [out, in] weights
(q_proj_weight[nq*d, H], k_proj_weight[nkv*d, H], v_proj_weight[nkv*d, H]); the
kernel wants fused [H, I] with columns ordered Q then K then V, i.e.
cat([q_proj_weight, k_proj_weight, v_proj_weight], dim=0).T.
"""
import torch

_QKV_I_CAP = 4096  # kernel: weights.shape[1] (I) must be <= 4096


def _make_qkv_call():
    from torch_neuronx import wrap_nki
    from nkilib.core.qkv.qkv import qkv, QKVOutputLayout
    kernel = wrap_nki(qkv)

    def call(x, fused_w, d_head, num_q_heads, num_kv_heads):
        # Single opaque projection: treat the whole fused block as "q heads" so
        # the kernel just does input[B,S,H] @ fused_w[H,I] -> [B,S,I] (BSD). RoPE
        # and QK-norm stay in the framework for option 1.
        return kernel[2](
            x, fused_w,
            output_layout=QKVOutputLayout.BSD,
            d_head=d_head,
            num_q_heads=(num_q_heads + 2 * num_kv_heads),
            num_kv_heads=0,
        )

    return call


class FusedQKVProjection:
    """Drop-in replacement for MultiheadAttention.qkv_proj using the nkilib qkv kernel.

    Holds the host-packed fused weight(s) and splits the kernel output back to
    (q, k, v). Instantiated once per MultiheadAttention at setup; the module's
    forward delegates here.
    """

    def __init__(self, q_weight, k_weight, v_weight, *, head_size):
        if q_weight.dtype != torch.bfloat16 or k_weight.dtype != torch.bfloat16 or v_weight.dtype != torch.bfloat16:
            raise ValueError('QKV kernel requires BF16 projection weights')
        self.head_size = head_size
        H = q_weight.shape[1]
        self.q_dim = q_weight.shape[0]
        self.kv_dim = k_weight.shape[0]
        if v_weight.shape[0] != self.kv_dim or k_weight.shape[1] != H or v_weight.shape[1] != H:
            raise ValueError('QKV weight shapes are inconsistent')
        if self.q_dim % head_size or self.kv_dim % head_size:
            raise ValueError('QKV dims must be head_size-aligned')
        self.num_q_heads = self.q_dim // head_size
        self.num_kv_heads = self.kv_dim // head_size
        fused_I = self.q_dim + 2 * self.kv_dim
        if fused_I > _QKV_I_CAP:
            raise ValueError(f'fused QKV width {fused_I} > {_QKV_I_CAP}; the qkv kernel '
                             'supports one call only (TP8 gives 640)')
        self._call = _make_qkv_call()
        # Pack fused [H, I] (Q|K|V columns), contiguous, on host: no device programs.
        packed = torch.cat((q_weight.cpu(), k_weight.cpu(), v_weight.cpu()), dim=0).t().contiguous()
        self._fused_w = packed.to(q_weight.device)

    def __call__(self, x, *, split=True):
        out = self._call(x, self._fused_w, self.head_size, self.num_q_heads, self.num_kv_heads)
        if not split:
            return out
        q = out[:, :, : self.q_dim]
        k = out[:, :, self.q_dim : self.q_dim + self.kv_dim]
        v = out[:, :, self.q_dim + self.kv_dim :]
        return q, k, v


def build_fused_qkv(attention):
    """Build a FusedQKVProjection from a loaded MultiheadAttention (its own weights).

    Called from MultiheadAttention.prepare_kernels at compile time (when the
    rank-local head-sharded weights are real, not meta). No monkey-patching: the
    attention module owns and calls the returned object directly.
    """
    weights = [getattr(attention, name, None) for name in ('q_proj_weight', 'k_proj_weight', 'v_proj_weight')]
    if any(weight is None for weight in weights) or weights[0].shape[0] != attention.num_heads * attention.head_size:
        raise RuntimeError('build_fused_qkv requires a TP-sharded MultiheadAttention')
    if any(weight.device.type == 'meta' for weight in weights):
        raise RuntimeError('build_fused_qkv requires loaded weights')
    return FusedQKVProjection(*(weight.data for weight in weights), head_size=attention.head_size)
