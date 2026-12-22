from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.distributed as dist
from torch import Tensor, nn
from praxis.aws_trainium.model.contract import POLICY_WORKERS
from .parallel_runtime import get_tp_group

_SHARD_SPEC_ATTR = 'shard_spec'


# Follows the ShardSpec pattern of the Neuron vLLM plugin's weight loader. Changed:
# the parameter carries a readable ShardSpec, not a loader closure. The DCP planner
# in checkpoint.py reads it through tp_layout.
@dataclass(frozen=True)
class ShardSpec:
    """One parameter's tensor-parallel split: ``num_shards`` slices of ``size`` along ``dim``.

    Example:

        >>> ShardSpec(dim=0, size=384, num_shards=8)
        ShardSpec(dim=0, size=384, num_shards=8)
    """
    dim: int
    size: int
    num_shards: int


def set_shard_spec(param: nn.Parameter, spec: ShardSpec) -> nn.Parameter:
    """Attach ``spec`` to ``param`` and return ``param``.

    The attribute does not survive ``Module.to_empty``, so read it on meta.

    Example:

        >>> weight = set_shard_spec(nn.Parameter(torch.empty(384, 3072)), ShardSpec(0, 384, 8))
    """
    setattr(param, _SHARD_SPEC_ATTR, spec)
    return param


def get_shard_spec(param: Tensor) -> ShardSpec | None:
    """Return the ShardSpec of ``param``, or None for a replicated parameter.

    Example:

        >>> get_shard_spec(nn.Parameter(torch.empty(4)))  # replicated
    """
    return getattr(param, _SHARD_SPEC_ATTR, None)


def tp_all_reduce(x: Tensor) -> Tensor:
    """Sum ``x`` in place across the policy TP group and return it.

    Example:

        >>> partial = tp_all_reduce(partial)
    """
    dist.all_reduce(x, group=get_tp_group().device_group)
    return x


# Sequence parallelism on the same TP group (contract flag encoder_sequence_parallel, encoder_sp).
# The layout is [1, S, H], so both collectives work on the [S, H] view (dim 0 is the
# token axis): rank r owns the contiguous rows [r*S/d, (r+1)*S/d) of the sequence padded
# to a multiple of d, and a gather returns the rows in rank order. Both collectives move
# BF16 only. The caller passes the real length; the pad rows never leave this module
# except through sp_gather(keep_padding=True), for a token-wise consumer.
def get_sp_padded_len(real_len: int) -> int:
    """Round a token count up to a multiple of the TP degree.

    Example:

        >>> get_sp_padded_len(2201)
        2208
    """
    if type(real_len) is not int or real_len < 1:
        raise ValueError('Require a positive token count')
    return -(-real_len // POLICY_WORKERS) * POLICY_WORKERS


def pad_to_sp_len(x: Tensor, real_len: int) -> Tensor:
    """Pad the ``real_len`` token rows of ``[1, S, H]`` with zero rows to ``get_sp_padded_len``.

    A tensor that already holds the padded rows passes through unchanged.

    Example:

        >>> pad_to_sp_len(torch.zeros(1, 2201, 8), 2201).shape[1]
        2208
    """
    padded_len = get_sp_padded_len(real_len)
    if x.ndim != 3 or x.shape[0] != 1 or x.shape[1] not in (real_len, padded_len):
        raise ValueError('Require a [1, S, H] tensor with the real_len or the padded token rows')
    if x.shape[1] == padded_len:
        return x
    return torch.nn.functional.pad(x, (0, 0, 0, padded_len - real_len))


def tp_index() -> int:
    """Return this rank's index inside the policy TP group, on the host.

    Example:

        >>> tp_index()
        3
    """
    group = get_tp_group()
    return group.ranks.index(group.rank)


def sp_kwargs(sp_len):
    """Return the ``sp_len`` keyword for an attention or FFN call, or none when the stream is whole.

    Example:

        >>> block._prefix_reuse(x, rope, key, value, **sp_kwargs(None))  # the unsharded call
    """
    return {} if sp_len is None else {'sp_len': sp_len}


def sp_rank_tensor(device) -> Tensor:
    """Return this rank's TP index as an int64 ``[1]`` tensor, for sp_shard.

    A graph that slices with it holds no rank constant, so the ranks share one graph.

    Example:

        >>> core.register_buffer('_sp_rank', sp_rank_tensor(device), persistent=False)
    """
    return torch.tensor([tp_index()], dtype=torch.int64).to(device)


def sp_shard(x: Tensor, rank: Tensor) -> Tensor:
    """Pad a complete ``[1, S, H]`` sequence, then keep the token rows of rank ``rank``.

    ``rank`` is the sp_rank_tensor. No collective runs: every rank holds the whole sequence.

    Example:

        >>> sp_shard(embedding, rank).shape[1] == get_sp_padded_len(embedding.shape[1]) // 8
        True
    """
    if rank.shape != (1,) or rank.dtype != torch.int64:
        raise ValueError('Require the int64 [1] TP index of this rank')
    padded = pad_to_sp_len(x, x.shape[1])
    local = padded.shape[1] // POLICY_WORKERS
    return padded.reshape(POLICY_WORKERS, local, x.shape[2]).index_select(0, rank).reshape(1, local, x.shape[2])


def sp_gather(shard: Tensor, real_len: int, *, keep_padding: bool = False) -> Tensor:
    """All-gather the BF16 token shards of the TP group, then drop the pad rows.

    With ``keep_padding`` the pad rows stay. Use it for a token-wise consumer (the dense
    FFN): a pad row cannot change a real row there, and the row-parallel exit then needs
    no pad before its reduce-scatter. A pad row must never become an attention key.

    Example:

        >>> sp_gather(shard, 2201).shape[1], sp_gather(shard, 2201, keep_padding=True).shape[1]
        (2201, 2208)
    """
    if shard.ndim != 3 or shard.shape[0] != 1 or shard.shape[1] * POLICY_WORKERS != get_sp_padded_len(real_len):
        raise ValueError('Require the [1, S/8, H] shard of the declared sequence')
    if shard.dtype != torch.bfloat16:
        raise ValueError('Sequence-parallel gathers move BF16 only')
    _, rows, hidden = shard.shape
    output = torch.empty((POLICY_WORKERS * rows, hidden), dtype=shard.dtype, device=shard.device)
    dist.all_gather_into_tensor(output, shard.contiguous().reshape(rows, hidden),
                                group=get_tp_group().device_group)
    output = output.reshape(1, POLICY_WORKERS * rows, hidden)
    return output if keep_padding else output[:, :real_len]


def sp_scatter(partial: Tensor) -> Tensor:
    """Reduce-scatter a BF16 ``[1, S, H]`` partial sum over the TP group, keeping this rank's rows.

    ``S`` must already be padded to a multiple of the TP degree.

    Example:

        >>> sp_scatter(partial).shape[1] == partial.shape[1] // 8
        True
    """
    if partial.ndim != 3 or partial.shape[0] != 1 or partial.shape[1] % POLICY_WORKERS:
        raise ValueError('Require a [1, S, H] partial whose token count divides the TP degree')
    if partial.dtype != torch.bfloat16:
        raise ValueError('Sequence-parallel reduce-scatters move BF16 only')
    _, rows, hidden = partial.shape
    output = torch.empty((rows // POLICY_WORKERS, hidden), dtype=partial.dtype, device=partial.device)
    dist.reduce_scatter_tensor(output, partial.contiguous().reshape(rows, hidden),
                               op=dist.ReduceOp.SUM, group=get_tp_group().device_group)
    return output.reshape(1, rows // POLICY_WORKERS, hidden)


def row_parallel_finish(partial: Tensor, bias: Tensor | None, out_dtype: torch.dtype, *,
                        sp_len: int | None = None) -> Tensor:
    """Reduce an FP32 row-parallel partial in BF16, then add the replicated bias in FP32.

    With ``sp_len`` the reduction is a reduce-scatter, so each rank keeps its token rows.
    ``partial`` holds the ``sp_len`` real rows or the padded rows. Only the collective
    needs the padding, so the real rows are padded here, after the BF16 cast.

    Example:

        >>> out = row_parallel_finish(F.linear(x, weight).float(), bias, x.dtype)
        >>> shard = row_parallel_finish(F.linear(x, weight).float(), bias, x.dtype, sp_len=2201)
    """
    if sp_len is None:
        reduced = tp_all_reduce(partial.to(torch.bfloat16))
        expected = tuple(partial.shape)
    else:
        padded = pad_to_sp_len(partial.to(torch.bfloat16), sp_len)
        reduced = sp_scatter(padded)
        expected = (1, padded.shape[1] // POLICY_WORKERS, padded.shape[2])
    if (not isinstance(reduced, Tensor) or tuple(reduced.shape) != expected
            or reduced.dtype != torch.bfloat16 or reduced.device != partial.device):
        raise ValueError('TP reduction must preserve BF16 projection shape/device')
    reduced = reduced.float()
    if bias is not None:
        reduced = reduced + bias.float()
    return reduced.to(out_dtype)


def check_row_operands(x: Tensor, weight: Tensor) -> None:
    """Raise unless ``x`` and ``weight`` are matching BF16 row-projection operands.

    Example:

        >>> check_row_operands(x, self.o_proj_weight)
    """
    if (x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or x.device != weight.device or x.shape[-1] != weight.shape[1]):
        raise ValueError('Require matching BF16 row projection operands')
