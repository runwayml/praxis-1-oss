"""Isolated BF16 decoder CP8: sequence ownership, original row-max attention.

Encoder and action execution remain main. Decoder attention/dense weights are
replicated. Each rank holds the registers and its whole 2x2 parent rows. The MoE
keeps its TP8/EP8 arithmetic on the gathered rows of every rank and exits with a
reduce-scatter (forward_moe). The registers are not re-synchronized between
blocks: other ranks read only rank 0's, through the K/V gather (canonicalize), so
another rank's copy only feeds its own register rows, which the decoder output
drops. No routing shortcut, fixed shift, or precision flag exists.
"""
from dataclasses import dataclass
import torch
import torch.distributed as dist
from praxis.aws_trainium.model import contract
from .attention import AttentionRegion, PolicyMask
from .parallel_runtime import get_tp_group


@dataclass(frozen=True)
class DecoderCPLayout:
    degree: int
    globals: int
    spatial: int
    hidden: int
    width: int

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in
               (self.degree, self.globals, self.spatial, self.hidden, self.width)):
            raise ValueError('Require positive integer decoder CP geometry')
        if self.width % 2 or self.spatial % self.degree or self.local_spatial % (2*self.width):
            raise ValueError('Decoder CP8 requires whole 2x2 parent-row ownership; unsupported layout')

    @property
    def local_spatial(self): return self.spatial // self.degree
    @property
    def local_rows(self): return self.globals + self.local_spatial
    @property
    def canonical_rows(self): return self.globals + self.spatial
    @property
    def parent_rows(self): return self.local_spatial // (2*self.width)

    def _take_rows(self, value, rank, spatial_rows):
        """Keep the globals of ``value``, then the ``spatial_rows`` rows of ``rank``."""
        if type(rank) is not int or rank not in range(self.degree):
            raise ValueError('Invalid decoder CP rank')
        start = self.globals + rank*spatial_rows
        indices = torch.cat((torch.arange(self.globals, device=value.device),
                             torch.arange(start, start+spatial_rows, device=value.device)))
        return value.index_select(1, indices)

    def take(self, value, rank):
        if value.shape[0] != 1 or value.shape[1] != self.canonical_rows:
            raise ValueError('Require canonical decoder token axis')
        return self._take_rows(value, rank, self.local_spatial)

    def take_compact(self, conditioning, rank):
        """Keep the compact conditioning rows of ``rank``: the globals, then the 2x2 blocks of its rows.

        ``conditioning`` is [1, globals + spatial / 4, C], one row per 2x2 block. A rank owns
        whole 2x2 parent rows, so its blocks are one contiguous range of local_spatial / 4 rows.
        """
        if conditioning.shape[0] != 1 or conditioning.shape[1] != self.globals + self.spatial // 4:
            raise ValueError('Require compact decoder conditioning')
        return self._take_rows(conditioning, rank, self.local_spatial // 4)

    def canonicalize(self, gathered):
        if gathered.shape[0] != self.degree*self.local_rows:
            raise ValueError('Require rank-major gathered decoder rows')
        shaped = gathered.reshape(self.degree, self.local_rows, *gathered.shape[1:])
        return torch.cat((shaped[0, :self.globals],
            shaped[:, self.globals:].reshape(self.spatial, *gathered.shape[1:])), dim=0)

    def mask(self):
        return PolicyMask(self.local_rows, self.canonical_rows, (
            AttentionRegion(0, self.globals, ((0, self.globals),)),
            AttentionRegion(self.globals, self.local_rows, ((0, self.canonical_rows),))))


def enabled():
    value = contract.ENABLED_FEATURES.get('decoder_cp8', False)
    if type(value) is not bool: raise ValueError('decoder_cp8 must be bool')
    return value


def layout_from_contract():
    batch, channels, frames, height, width = contract.DECODER_SHAPE
    if batch != 1 or channels != 48 or height % 2 or frames != 6:
        raise ValueError('Require the trained policy decoder geometry')
    return DecoderCPLayout(contract.POLICY_WORKERS, contract.REGISTER_TOKENS,
                           frames*height*width, contract.TRUNK_DIM, width)


# Construct only when selected: default-off main also supports h9.
LAYOUT = layout_from_contract() if enabled() else None


def validate_configuration():
    if not enabled(): return
    if LAYOUT != layout_from_contract() or LAYOUT.degree not in (4, 8):
        raise ValueError('Decoder CP geometry changed after module initialization')
    required = dict(native_flash_attention=True, qkv_projection_kernel=True,
                    mlp_projection_kernel=False, output_projection_kernel=False,
                    moe_tp_degree=1, moe_kernel='nkilib_i', moe_nkilib_block_size=256)
    if any(contract.ENABLED_FEATURES.get(k) != v for k,v in required.items()):
        raise ValueError('Decoder CP requires original main BF16 TP8/EP8 kernels')
    forbidden = ('fp8', 'constant_shift', 'deferred', 'rs_border', 'kv_reuse', 'local_routing',
                 'encoder_step0_cp', 'action_head', 'action_composed')
    if any(v is True and any(token in k for token in forbidden)
           for k,v in contract.ENABLED_FEATURES.items()):
        raise ValueError('Decoder-only CP does not allow unrelated numerical/parallel shortcuts')


def native_gather(value):
    group = get_tp_group()
    if group.world_size != LAYOUT.degree: raise ValueError('Require existing eight-worker policy group')
    output = torch.empty((value.shape[0]*LAYOUT.degree, *value.shape[1:]),
                         dtype=value.dtype, device=value.device)
    dist.all_gather_into_tensor(output, value.contiguous(), group=group.device_group)
    return output


def canonical_kv(key, value):
    from praxis.aws_trainium.model.architecture.core import KV_HEADS, HEAD_DIM
    if key.shape != (1, KV_HEADS, LAYOUT.local_rows, HEAD_DIM) or value.shape != key.shape:
        raise ValueError('Require full-head local decoder K/V')
    packed = torch.stack((key[0], value[0]), dim=0).permute(2,0,1,3).contiguous()
    full = LAYOUT.canonicalize(native_gather(packed)).permute(1,2,0,3)
    return full[0].unsqueeze(0), full[1].unsqueeze(0)


def forward_moe(block, local):
    """Return the MoE branch of ``block`` for this rank's rows of the residual ``local``.

    The rank-major gather of every rank's rows (its registers + its spatial rows) is the SP
    layout of degree x local_rows rows, so the MoE runs through its SP exit
    (TransformerBlock.ffn_branch with sp_len): gather, the token-wise MoE on the gathered rows,
    reduce-scatter. Each rank gets back its own rows; its copy of the registers is summed over
    every rank's partial like any other row. The registers so run degree times (28 extra rows),
    and the exit moves half the bytes of the all-reduce of the canonical rows it replaces.
    """
    if local.shape != (1, LAYOUT.local_rows, LAYOUT.hidden): raise ValueError('Invalid CP MoE input')
    return block.ffn_branch(local, LAYOUT.degree * LAYOUT.local_rows)


def gather_projected_spatial(local):
    if local.shape != (1, LAYOUT.local_spatial, contract.DECODER_SHAPE[1]):
        raise ValueError('Require local projected spatial rows')
    return native_gather(local[0]).unsqueeze(0)


def modulation_rows():
    """The compact conditioning row of each local row (host, int64): the globals, then each
    spatial row's 2x2 block. Every rank owns whole parent rows, so the map is rank independent."""
    rows = list(range(LAYOUT.globals))
    for row in range(LAYOUT.local_spatial):
        pair, column = row // (2 * LAYOUT.width), row % LAYOUT.width
        rows.append(LAYOUT.globals + pair * (LAYOUT.width // 2) + column // 2)
    return torch.tensor(rows, dtype=torch.int64)


def modulate_local(module, x, conditioning, rows):
    """CompactModulation of this rank's rows ``x``; ``conditioning`` is its take_compact rows.

    ``rows`` (modulation_rows, on the device) selects each local row's mean and scale with
    index_select. Do not replace it with a (1, p, 2, w, 2, h) reshape-broadcast: fed by a
    residual add, neuronx-cc tiles that view along its size-1/2 dims (tens of thousands of
    1x128 and 2x128 transposes per call).
    """
    from praxis.aws_trainium.model.architecture.core import modulate
    p, w, h, g = LAYOUT.parent_rows, LAYOUT.width//2, LAYOUT.hidden, LAYOUT.globals
    if (x.shape != (1,LAYOUT.local_rows,LAYOUT.hidden) or conditioning.shape != (1,g+p*w,h)
            or module.in_features != LAYOUT.hidden or module.out_features != 2*LAYOUT.hidden):
        raise ValueError('Require aligned decoder local modulation')
    projected = torch.nn.functional.linear(conditioning,module.weight,module.bias)
    mean,scale = projected.chunk(2,dim=-1)
    scale = 1+scale  # Keep main's BF16 addition before FP32 modulation.
    return modulate(x, mean.index_select(1, rows), scale.index_select(1, rows))


class SeparateFullQKV:
    """Same nkilib BF16 projection; full5120 columns need three <=4096 calls."""
    def __init__(self,q,k,v,head_size):
        from .qkv_nkilib import _make_qkv_call, _QKV_I_CAP
        if (any(w.dtype != torch.bfloat16 or w.device.type == 'meta' for w in (q,k,v))
                or k.shape != v.shape or any(w.shape[1] != q.shape[1] for w in (k,v))
                or any(w.shape[0] % head_size or w.shape[0] > _QKV_I_CAP for w in (q,k,v))):
            raise ValueError('Require loaded full decoder BF16 projections within native capacity')
        self.head_size,self.q_heads,self.kv_heads = head_size,q.shape[0]//head_size,k.shape[0]//head_size
        self._call = _make_qkv_call()
        self._q,self._k,self._v = (w.detach().cpu().t().contiguous().to(w.device) for w in (q,k,v))
    def __call__(self,x):
        return (self._call(x,self._q,self.head_size,self.q_heads,0),
                self._call(x,self._k,self.head_size,self.kv_heads,0),
                self._call(x,self._v,self.head_size,self.kv_heads,0))


def reject_prepared_reload(module, *_args, **_kwargs):
    if module._qkv_kernel is not None:
        raise RuntimeError("Reloading decoder CP weights after kernel preparation requires a fresh model")


def prepare_model(model):
    if not enabled(): return
    validate_configuration()
    group = get_tp_group()
    if group.world_size != LAYOUT.degree or type(group.rank) is not int or group.rank not in range(LAYOUT.degree):
        raise ValueError('Require CP8 logical rank0..7 in the policy group')
    tower = model.denoiser.decoder.decoder
    if not tower.core._context_parallel: raise ValueError('Select CP before model construction')
    tower._cp_rank = group.rank
    device = next(tower.core.parameters()).device
    tower.core.register_buffer('_cp_modulation_rows', modulation_rows().to(device), persistent=False)
