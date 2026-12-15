"""Gated output projection kernel for the policy attention (contract gated_output_projection_kernel).

MultiheadAttention ends with

    out = o_proj(rearrange(sdpa(q, k, v) * sigmoid(x Wg^T)[b, h, s, 1], 'b h s d -> b s (h d)'))

In the framework the gate's [S, h] -> [h, S, 1] broadcast and the head-major -> row-major
rearrangement compile to thousands of small transposes and copies around the projection.
gated_output_projection computes the rank-local o_proj partial directly from the
attention_cte outputs of each query region:

    out[s, :] = sum_h bf16(attn_h[s, :] * gate[h, s]) @ weight[h * d:(h + 1) * d, :]

attn is the attention_cte output (tp_out=False) of each query region (up to 6), [h, S_i, d],
passed as separate pieces so the regions are never concatenated; gate is the sigmoid gate
[h, S] (the layout its matmul produces); weight is o_proj_weight transposed, [h * d, H]. The
result is the BF16 partial that MultiheadAttention all-reduces before its bias
(row_parallel_finish).

The gate is applied by the PE transpose that the projection needs anyway: an attention tile
[s, d] (s on partitions) times diag(gate_h[s]) gives the gated tile transposed, [d, s], with
one BF16 rounding of attn * gate, as in the model. The heads then accumulate in PSUM. The two
LNC2 cores take alternate 128-row tiles.
"""
import nki
import nki.isa as nisa
import nki.language as nl
import torch

_TILE = 128
_CHUNK = 512
MAX_REGIONS = 6


@nki.jit
def gated_output_projection(weight, gate, attn0, attn1=None, attn2=None, attn3=None, attn4=None, attn5=None):
    pieces = [piece for piece in (attn0, attn1, attn2, attn3, attn4, attn5) if piece is not None]
    heads, _, dim = attn0.shape
    rows, hidden = weight.shape
    _, tokens = gate.shape
    if dim != _TILE or rows != heads * dim or hidden % _CHUNK:
        raise ValueError('gated_output_projection requires d 128 and H % 512 == 0')
    if gate.shape[0] != heads or sum(piece.shape[1] for piece in pieces) != tokens:
        raise ValueError('gated_output_projection: gate rows differ from the attention rows')
    programs, program = nl.num_programs(0), nl.program_id(0)
    out = nl.ndarray((tokens, hidden), dtype=attn0.dtype, buffer=nl.shared_hbm)

    # weight [h*d, H] -> SBUF [d, h, H]: one DMA, H contiguous.
    weights = nl.ndarray((dim, heads, hidden), dtype=weight.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=weights, src=weight.ap(pattern=[[hidden, dim], [dim * hidden, heads], [1, hidden]], offset=0))
    identity = nl.shared_identity_matrix(_TILE, dtype=attn0.dtype)

    tiles, offset = [], 0
    for piece in pieces:
        length = piece.shape[1]
        for start in range(0, length, _TILE):
            tiles.append((piece, start, min(_TILE, length - start), offset + start))
        offset += length

    for index, (piece, start, size, row) in enumerate(tiles):
        if index % programs != program:
            continue
        length = piece.shape[1]
        # gate[:, row:row + size] -> [size, h] (s on partitions), widened for the scalar operand.
        gate_raw = nl.ndarray((_TILE, heads), dtype=gate.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=gate_raw[0:size], src=gate.ap(pattern=[[1, size], [tokens, heads]], offset=row))
        gate_tile = nl.ndarray((_TILE, heads), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=gate_tile[0:size], src=gate_raw[0:size])
        # attn[:, start:start + size, :] -> [size, h, d]
        values = nl.ndarray((_TILE, heads, dim), dtype=attn0.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=values[0:size],
                      src=piece.ap(pattern=[[dim, size], [length * dim, heads], [1, dim]], offset=start * dim))
        gated = []
        for head in range(heads):
            scaled = nl.ndarray((_TILE, _TILE), dtype=attn0.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=scaled[0:size, 0:size], data=identity[0:size, 0:size],
                               op0=nl.multiply, operand0=gate_tile[0:size, head:head + 1])
            transposed = nl.ndarray((dim, _TILE), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=transposed[:, 0:size], stationary=values[0:size, head, :], moving=scaled[0:size, 0:size])
            rounded = nl.ndarray((dim, _TILE), dtype=attn0.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=rounded[:, 0:size], src=transposed[:, 0:size])
            gated.append(rounded)
        result = nl.ndarray((_TILE, hidden), dtype=attn0.dtype, buffer=nl.sbuf)
        for chunk in range(hidden // _CHUNK):
            columns = nl.ds(chunk * _CHUNK, _CHUNK)
            projected = nl.ndarray((_TILE, _CHUNK), dtype=nl.float32, buffer=nl.psum)
            for head in range(heads):
                nisa.nc_matmul(dst=projected[0:size], stationary=gated[head][:, 0:size],
                               moving=weights[:, head, columns], accumulate=head > 0)
            nisa.tensor_copy(dst=result[0:size, columns], src=projected[0:size])
        nisa.dma_copy(dst=out[row:row + size, :], src=result[0:size])
    return out


def reject_prepared_reload(*args):
    raise RuntimeError('Prepared gated output projection requires a fresh attention module')


def _stamp(value):
    return (id(value), value._version, tuple(value.shape), value.dtype, value.device)


def _make_native_call():
    from torch_neuronx import wrap_nki
    return wrap_nki(gated_output_projection)


class GatedOutputProjection:
    """PR31 kernel with frozen checkpoint-owned BF16 output weights.

    Gate GEMM orientation and head accumulation order differ from framework
    linear; all original BF16 rounding boundaries remain and require scoring.
    """
    def __init__(self, attention):
        weight=attention.o_proj_weight
        gate=attention.gate_proj_weight
        if (attention.head_size != _TILE or attention._context_parallel
                or weight.device.type=='meta' or weight.dtype!=torch.bfloat16
                or gate.dtype!=torch.bfloat16 or gate.device!=weight.device
                or weight.ndim!=2 or weight.shape[0]%_CHUNK
                or weight.shape[1]!=attention.num_heads*_TILE
                or gate.shape!=(attention.num_heads,weight.shape[0])
                or weight.requires_grad or gate.requires_grad):
            raise ValueError('Require frozen loaded BF16 TP encoder output/gate weights, d128 and H divisible by512')
        self.attention=attention
        self.weight=weight.detach().cpu().t().contiguous().to(weight.device)
        self._source_stamps=(_stamp(weight),_stamp(gate))
        self._packed_stamp=_stamp(self.weight)
        self._call=_make_native_call()
        self.encoder_only=True
        attention.register_load_state_dict_pre_hook(reject_prepared_reload)

    def validate_loaded_weights(self):
        """Host request guard; never runs inside the compiled numeric graph."""
        current=(_stamp(self.attention.o_proj_weight),_stamp(self.attention.gate_proj_weight))
        if current!=self._source_stamps or _stamp(self.weight)!=self._packed_stamp:
            raise RuntimeError('Prepared gated output weights are stale; construct a fresh model')

    def __call__(self, pieces, x, gate_weight):
        if (not 1<=len(pieces)<=MAX_REGIONS or x.ndim!=3 or x.shape[0]!=1
                or x.dtype!=torch.bfloat16 or gate_weight.dtype!=x.dtype
                or gate_weight.shape!=(self.attention.num_heads,x.shape[-1])
                or x.device!=self.weight.device or gate_weight.device!=x.device):
            raise ValueError('Gated output requires1..6 regions and matching BF16 encoder input/gate')
        if any(piece.ndim!=4 or piece.shape[:2]!=(1,self.attention.num_heads)
                or piece.shape[-1]!=_TILE or piece.shape[2]<1
                or piece.dtype!=x.dtype or piece.device!=x.device for piece in pieces):
            raise ValueError('Invalid BF16 attention query region')
        if sum(piece.shape[2]for piece in pieces)!=x.shape[1]:
            raise ValueError('Attention query regions must exactly cover the gate rows')
        gate=torch.matmul(gate_weight,x[0].t()).sigmoid()
        return self._call[2](self.weight,gate,*(piece[0]for piece in pieces))[None]


def build_gated_output_projection(attention):
    return GatedOutputProjection(attention)


def configure_model(model):
    from praxis.aws_trainium.model import contract
    enabled=contract.ENABLED_FEATURES.get('encoder_gated_output_projection_kernel',False)
    if type(enabled)is not bool:
        raise ValueError('encoder_gated_output_projection_kernel must be bool')
    if enabled and (not contract.ENABLED_FEATURES.get('encoder_sequence_parallel')
            or contract.ENABLED_FEATURES.get('output_projection_kernel')):
        raise ValueError('Encoder gated output candidate requires selected SP and original output projection disabled')
    for block in model.denoiser.encoder.core.blocks:
        block.mha._encoder_gated_oproj_enabled=enabled
    for block in model.denoiser.decoder.decoder.core.blocks:
        if getattr(block.mha,'_encoder_gated_oproj_enabled',False):
            raise ValueError('Decoder gated output projection is outside this candidate')


def bind_request_guards(model):
    owners=tuple(block.mha._gated_oproj_kernel for block in model.denoiser.encoder.core.blocks
                 if block.mha._gated_oproj_kernel is not None)
    if owners and len(owners)!=14:
        raise ValueError('Require all14 encoder gated output projection modules')
    model._encoder_gated_oproj_owners=owners
    for owner in owners:owner.validate_loaded_weights()
