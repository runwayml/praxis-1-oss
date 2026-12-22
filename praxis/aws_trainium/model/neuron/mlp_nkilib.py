"""nkilib fused-MLP kernel integration (option 1).

Replaces the dense SwiGLU FFN's gate/up/down matmuls with the nkilib `mlp`
CTE kernel, which fuses silu(x @ gate) * (x @ up) @ down into one call.

On the TP8-sharded model the dense FFN is SwiGLUFFN with rank-local weights:
  gate = a_weight[I_local, H], up = b_weight[I_local, H]
  down = down_weight[H, I_local]   (row-parallel, I_local -> H)
with I_local = DENSE_FFN_DIM / tp = 11520 / 8 = 1440 < 4096, so the kernel
compiles single-program (no SPMD launch, no forced-shard divide-by-zero) just
like the per-rank QKV projection.

Row-parallel subtlety: the down projection is sharded across ranks, so the
kernel's fused `@ down` on each rank yields only a LOCAL PARTIAL [B, S, H].
The cross-rank all-reduce must still run in the framework afterwards. So the
kernel wrapper returns the local partial, and SwiGLUFFN finishes it with
parallel.row_parallel_finish, the same exit as its stock down projection.

Weight packing (model stores nn.Linear-style [out, in]):
  gate_w = a_weight.T          -> [H, I]
  up_w   = b_weight.T          -> [H, I]
  down_w = down_weight.T       -> [I, H]
"""
import torch

_MLP_I_CAP = 4096  # kernel forces intermediate-sharding (needs SPMD) above this
# For H<7168 / I<=4096 the kernel shards batch*sequence across the LNC cores
# (num_shards == LNC degree == 2) and requires (B*S) % num_shards == 0. Pad B*S
# up to this multiple and slice the padding back off after the (token-wise) FFN.
_BXS_SHARD_MULTIPLE = 2


def _make_mlp_call():
    from torch_neuronx import wrap_nki
    from nkilib.core.mlp.mlp import mlp
    kernel = wrap_nki(mlp)

    def call(x, gate_w, up_w, down_w):
        res = kernel[2](x, gate_w, up_w, down_w)
        return res[0] if isinstance(res, (list, tuple)) else res

    return call


class FusedDenseMLP:
    """Drop-in replacement for SwiGLUFFN.forward using nkilib mlp.

    Returns the row-parallel LOCAL PARTIAL [B, S, H], before the TP all-reduce.
    The caller finishes it with parallel.row_parallel_finish.
    """

    def __init__(self, gate_oi, up_oi, down_ho):
        if gate_oi.dtype != torch.bfloat16 or up_oi.dtype != torch.bfloat16 or down_ho.dtype != torch.bfloat16:
            raise ValueError('MLP kernel requires BF16 weights')
        I, H = gate_oi.shape
        if up_oi.shape != (I, H):
            raise ValueError('gate/up weight shapes must match')
        if down_ho.shape != (H, I):
            raise ValueError('down weight shape must be [H, I]')
        if I > _MLP_I_CAP:
            raise ValueError(
                f'local intermediate {I} > {_MLP_I_CAP}; nkilib mlp would force '
                'intermediate-sharding (SPMD launch) which this path does not do')
        self.H, self.I = H, I
        self._call = _make_mlp_call()
        # kernel wants gate[H,I], up[H,I], down[I,H]
        self._gate_w = gate_oi.t().contiguous()
        self._up_w = up_oi.t().contiguous()
        self._down_w = down_ho.t().contiguous()

    def __call__(self, x):
        # The nkilib mlp CTE kernel shards the batch*sequence dim across the 2
        # LNC cores (grid=(2,)) for these dims (H<7168, I<=4096), and asserts
        # (B*S) % num_shards == 0 (NCC_INKI016). The model's prefill sequence is
        # odd (e.g. 2201), so pad B*S up to the next multiple of 2 and slice the
        # extra token(s) back off. A dense SwiGLU FFN is token-independent, so
        # padding rows and dropping them is numerically exact.
        B, S, H = x.shape
        pad = (-(B * S)) % _BXS_SHARD_MULTIPLE
        if pad:
            x = torch.cat((x, x.new_zeros(B, pad, H)), dim=1)
        partial = self._call(x, self._gate_w, self._up_w, self._down_w)
        if pad:
            partial = partial[:, :S, :]
        return partial


def build_fused_mlp(dense):
    """Build a FusedDenseMLP from a loaded SwiGLUFFN (its own weights).

    ``dense`` holds the rank-local a_weight, b_weight and down_weight. Called
    from SwiGLUFFN.prepare_kernels at compile time. No monkey-patching: the
    dense module owns and calls the returned object, then finishes the partial
    itself. The FFN has no bias.
    """
    from praxis.aws_trainium.model import contract
    from praxis.aws_trainium.model.architecture.core import DENSE_FFN_DIM
    weights = [getattr(dense, name, None) for name in ('a_weight', 'b_weight', 'down_weight')]
    if any(weight is None for weight in weights) or weights[0].shape[0] * contract.POLICY_WORKERS != DENSE_FFN_DIM:
        raise RuntimeError('build_fused_mlp requires a TP-sharded dense FFN')
    if any(weight.device.type == 'meta' for weight in weights):
        raise RuntimeError('build_fused_mlp requires loaded weights')
    return FusedDenseMLP(*(weight.data for weight in weights))
