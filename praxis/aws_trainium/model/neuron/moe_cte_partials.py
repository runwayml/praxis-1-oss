"""Routed partials through the nkilib moe_cte kernels, for each moe_tp_degree (EP8 to TP8).

* moe_kernel 'nkilib_b': bwmm_shard_on_block_hybrid (nkilib.experimental bwmm_shard_on_block_v2).
  Core 0 takes the first half of the blocks and core 1 the second half (HI_LO). Each core runs
  its first blocks in a static loop, and its last E / 2 blocks in a dynamic loop that stops at
  the first padding block. With skip_token, a -1 token slot does no token or output DMA. With
  skip_weight (moe_nkilib_skip_weight), a core does not load the weights again when its next
  block has the same expert, but it keeps one whole expert in SBUF. Without it, the kernel
  splits the intermediate size when an expert does not fit.
  On trn2 and trn3 with BF16 weights (test_tp8_moe), it passes at EP8 with block 256 and 512
  and at moe_tp_degree 2 with block 256. It fails to trace at block 128, runs out of SBUF at
  block 1024 and with skip_weight at EP8 (one expert is 23.6 MB), and returns wrong values at
  moe_tp_degree 4 and 8. None of this is enforced, because the SBUF budget differs with
  quantized weights.
* moe_kernel 'nkilib_i': blockwise_mm_baseline_shard_intermediate_hybrid (shard_on_I
  hybrid). It sums the block conditions and loops over the active blocks only. The two
  cores take half of the intermediate size of each block. It has no skip_weight, and it
  needs a block size of 256, 512 or 1024. A padding token slot holds T, the index of an
  extra zero row.

Both kernels accumulate the output in BF16, not in FP32 like the runway kernel.
"""
import nki
import nki.language as nl
import torch
# Keep the nkilib.core imports first: the nkilib.core.moe.moe_cte package imports
# bwmm_shard_on_block_v2, and an import of bwmm_shard_on_block_v2 before it is circular.
from nkilib.core.moe.moe_cte.bwmm_shard_on_I import blockwise_mm_baseline_shard_intermediate_hybrid
from nkilib.core.moe.moe_cte.moe_cte_utils import BlockShardStrategy, SkipMode
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from nkilib.experimental.moe.moe_cte.bwmm_shard_on_block_v2 import bwmm_shard_on_block_hybrid
from praxis.aws_trainium.model import contract
from .expert_parallel import _local_expert_lookup, routed_geometry
from .moe_mx_layout import local_routes

BLOCK_SIZE = 256


# SkipMode and BlockShardStrategy are NKI objects, not tensors, so a trace-mode wrapper builds
# them. The NKI frontend resolves the names of a kernel in its module globals, so this is top level.
# shard_conditions: the conditions of core 0's blocks, a 0, core 1's blocks and a 0 (HI_LO).
@nki.jit(mode='trace')
def moe_cte_shard_on_block(shard_conditions, hidden_states, expert_affinities_masked, gate_up_proj_weight,
                           down_proj_weight, token_position_to_id, block_to_expert, block_size, skip_weight):
    return bwmm_shard_on_block_hybrid(
        conditions=shard_conditions, hidden_states=hidden_states,
        expert_affinities_masked=expert_affinities_masked, gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight, block_size=block_size,
        token_position_to_id=token_position_to_id, block_to_expert=block_to_expert,
        activation_function=ActFnType.SiLU, skip_dma=SkipMode(skip_token=True, skip_weight=skip_weight),
        compute_dtype=nl.bfloat16, is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        block_sharding_strategy=BlockShardStrategy.HI_LO)


# The shard_on_I hybrid kernel has a SkipMode default, so it also takes a trace-mode wrapper.
# num_static_block 0: the kernel loops over sum(conditions) blocks, the active ones.
@nki.jit(mode='trace')
def moe_cte_shard_on_intermediate(conditions, hidden_states, expert_affinities_masked, gate_up_proj_weight,
                                  down_proj_weight, token_position_to_id, block_to_expert, block_size):
    return blockwise_mm_baseline_shard_intermediate_hybrid(
        conditions=conditions, hidden_states=hidden_states, expert_affinities_masked=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight, down_proj_weight=down_proj_weight, block_size=block_size,
        token_position_to_id=token_position_to_id, block_to_expert=block_to_expert, num_static_block=0,
        activation_function=ActFnType.SiLU, skip_dma=SkipMode(skip_token=False, skip_weight=False),
        compute_dtype=nl.bfloat16, is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE)


def expert_affinities(lookup, gates):
    """Return the ``[T, E]`` gate of each (token, local expert) route, zero off the route.

    ``lookup`` holds the 1-based route number of each (token, local expert) pair, or 0.

    Example:

        >>> expert_affinities(torch.tensor([[0, 2]], dtype=torch.int32), torch.tensor([[0.3, 0.7]]))
        tensor([[0.0000, 0.7000]])
    """
    selected = gates.gather(1, (lookup.to(torch.int64) - 1).clamp_min(0))
    return torch.where(lookup > 0, selected, torch.zeros_like(selected))


def make_nkilib_partials(moe_kernel, *, num_experts=128, tp_degree=1, block_size=BLOCK_SIZE, kernel=None,
                         mapper=None, skip_weight=False):
    """Return the routed-partials region of an nkilib moe_cte kernel for a routed TP degree.

    ``moe_kernel`` is 'nkilib_b' (shard_on_block) or 'nkilib_i' (shard_on_I).
    ``kernel`` stands in for ``wrap_nki`` of the kernel and ``mapper`` for
    ``routing.build_blockwise_mapping``, for CPU tests. The region returns the FP32
    partial of the routed experts, the same as ``make_runway_partials``. ``skip_weight``
    applies to 'nkilib_b' only.

    Example:

        >>> partials = torch.compile(make_nkilib_partials('nkilib_i', tp_degree=1), backend='neuron')
    """
    local_lookup = contract.ENABLED_FEATURES.get('moe_local_lookup', False)
    if type(local_lookup) is not bool:
        raise ValueError('moe_local_lookup must be a bool')
    if local_lookup and moe_kernel != 'nkilib_i':
        raise ValueError('Local expert routing requires the original BF16 nkilib_i path')
    if num_experts != contract.MOE_EXPERTS or block_size not in (128, 256, 512, 1024):
        raise ValueError('Require 128 experts and block size 128, 256, 512 or 1024')
    if moe_kernel == 'nkilib_i':
        return _make_nkilib_i_partials(num_experts, tp_degree, block_size, kernel, mapper, local_lookup)
    if moe_kernel != 'nkilib_b':
        raise ValueError(f"moe_kernel must be 'nkilib_b' or 'nkilib_i', not {moe_kernel!r}")
    if type(skip_weight) is not bool:
        raise ValueError('skip_weight must be a bool')
    return _make_nkilib_b_partials(num_experts, tp_degree, block_size, kernel, mapper, skip_weight)


def _make_nkilib_b_partials(num_experts, tp_degree, block_size, kernel, mapper, skip_weight):
    local_experts, hidden = routed_geometry(tp_degree)
    from praxis.aws_trainium.model.neuron.sparse_moe import _padded_sparse_tokens
    device_type = None
    if kernel is None:
        from torch_neuronx import wrap_nki
        kernel, device_type = wrap_nki(moe_cte_shard_on_block), 'neuron'
    if mapper is None:
        from praxis.aws_trainium.model.neuron.routing import build_blockwise_mapping as mapper
    compute, build_blockwise_mapping = kernel, mapper

    def native(flat, physical, gates, gate_up, down, owned_expert_ids=None):
        tokens, channels = flat.shape
        if ((device_type is not None and flat.device.type != device_type)
                or channels != 3072 or down.shape != (local_experts, hidden, channels)
                or gate_up.shape != (local_experts, channels, 2 * hidden) or physical.shape != (tokens, 8)
                or gates.shape != physical.shape or physical.dtype not in (torch.int32, torch.int64)
                or any(w.dtype != torch.bfloat16 for w in (flat, gates, gate_up, down))
                or any(w.device != flat.device for w in (physical, gates, gate_up, down))):
            raise ValueError('Require native BF16 EP x TP geometry')
        if (owned_expert_ids is None or owned_expert_ids.shape != (local_experts,)
                or owned_expert_ids.dtype != torch.int64 or owned_expert_ids.device != flat.device):
            raise ValueError('Require validated device-local physical expert ownership')
        lookup = _local_expert_lookup(physical, num_experts, owned_expert_ids)
        padded = _padded_sparse_tokens(tokens)
        if padded != tokens:
            flat = torch.cat((flat, torch.zeros(padded - tokens, channels, device=flat.device, dtype=flat.dtype)))
            lookup = torch.cat((lookup, torch.zeros(padded - tokens, local_experts, device=flat.device, dtype=torch.int32)))
            gates = torch.cat((gates, torch.zeros(padded - tokens, 8, device=gates.device, dtype=gates.dtype)))
        _, indices, block_experts, conditions = build_blockwise_mapping(
            lookup.float(), local_experts, 8, block_size, moe_group=None, tp_degree=1)
        # The trailing padding blocks have -1 tokens, expert E - 1 and condition 0. Pad to an
        # even block count, so the two halves have one length. The active blocks are a prefix,
        # so they are a prefix of each half too, which the dynamic loop of each core needs.
        if block_experts.shape[0] % 2:
            indices = torch.cat((indices, torch.full((block_size,), -1, device=indices.device, dtype=indices.dtype)))
            block_experts = torch.cat((block_experts, torch.full((1,), local_experts - 1, device=block_experts.device,
                                                                 dtype=block_experts.dtype)))
            conditions = torch.cat((conditions, torch.zeros(1, device=conditions.device, dtype=conditions.dtype)))
        halves = conditions.to(torch.int32).reshape(2, -1)
        shard_conditions = torch.cat((halves, torch.zeros(2, 1, device=halves.device, dtype=torch.int32)),
                                     dim=1).reshape(-1)
        affinities = expert_affinities(lookup, gates).reshape(-1, 1)
        output = compute[2](shard_conditions=shard_conditions, hidden_states=flat,
            expert_affinities_masked=affinities, gate_up_proj_weight=gate_up.reshape(local_experts, channels, 2, hidden),
            down_proj_weight=down, token_position_to_id=indices.to(torch.int32),
            block_to_expert=block_experts.to(torch.int32).reshape(-1, 1), block_size=block_size,
            skip_weight=skip_weight)
        # The output is [T, 2, H + E]. Both cores reduce into [:, 0, :H].
        return output[:tokens, 0, :channels].float()
    return native


def _make_nkilib_i_partials(num_experts, tp_degree, block_size, kernel, mapper, local_expert_routing=False):
    if block_size % 256:
        raise ValueError("moe_kernel 'nkilib_i' needs moe_nkilib_block_size 256, 512 or 1024")
    local_experts, hidden = routed_geometry(tp_degree)
    from praxis.aws_trainium.model.neuron.sparse_moe import _padded_sparse_tokens
    device_type = None
    if kernel is None:
        from torch_neuronx import wrap_nki
        kernel, device_type = wrap_nki(moe_cte_shard_on_intermediate), 'neuron'
    if mapper is None:
        from praxis.aws_trainium.model.neuron.routing import build_blockwise_mapping as mapper
    compute, build_blockwise_mapping = kernel, mapper

    def native(flat, physical, gates, gate_up, down, owned_expert_ids=None):
        tokens, channels = flat.shape
        if ((device_type is not None and flat.device.type != device_type)
                or channels != 3072 or down.shape != (local_experts, hidden, channels)
                or gate_up.shape != (local_experts, channels, 2 * hidden) or physical.shape != (tokens, 8)
                or gates.shape != physical.shape or physical.dtype not in (torch.int32, torch.int64)
                or any(w.dtype != torch.bfloat16 for w in (flat, gates, gate_up, down))
                or any(w.device != flat.device for w in (physical, gates, gate_up, down))):
            raise ValueError('Require native BF16 EP x TP geometry')
        if (owned_expert_ids is None or owned_expert_ids.shape != (local_experts,)
                or owned_expert_ids.dtype != torch.int64 or owned_expert_ids.device != flat.device):
            raise ValueError('Require validated device-local physical expert ownership')
        if local_expert_routing:
            lookup, affinities = local_routes(physical, owned_expert_ids, gates)
        else:
            lookup = _local_expert_lookup(physical, num_experts, owned_expert_ids)
        padded = _padded_sparse_tokens(tokens)
        if padded != tokens:
            flat = torch.cat((flat, torch.zeros(padded - tokens, channels, device=flat.device, dtype=flat.dtype)))
            lookup = torch.cat((lookup, torch.zeros(padded - tokens, local_experts, device=flat.device, dtype=torch.int32)))
            gates = torch.cat((gates, torch.zeros(padded - tokens, 8, device=gates.device, dtype=gates.dtype)))
            if local_expert_routing:
                affinities = torch.cat((affinities, torch.zeros(padded - tokens, local_experts,
                    device=affinities.device, dtype=affinities.dtype)))
        _, indices, block_experts, conditions = build_blockwise_mapping(
            lookup.float(), local_experts, 8, block_size, moe_group=None, tp_degree=1)
        # The kernel loops over sum(conditions) blocks from block 0, and the active blocks are
        # a prefix. A padding slot holds token T, an extra zero row with zero affinities.
        conditions = torch.cat((conditions, torch.zeros(1, device=conditions.device, dtype=conditions.dtype)))
        indices = torch.where(indices >= 0, indices, padded).to(torch.int32)
        flat = torch.cat((flat, torch.zeros(1, channels, device=flat.device, dtype=flat.dtype)))
        if not local_expert_routing:
            affinities = expert_affinities(lookup, gates)
        affinities = torch.cat((affinities, torch.zeros(1, local_experts, device=affinities.device,
                                                        dtype=affinities.dtype))).reshape(-1, 1)
        output = compute[2](conditions=conditions, hidden_states=flat, expert_affinities_masked=affinities,
            gate_up_proj_weight=gate_up.reshape(local_experts, channels, 2, hidden), down_proj_weight=down,
            block_size=block_size, token_position_to_id=indices, block_to_expert=block_experts.reshape(-1, 1))
        return output[:tokens].float()
    native.local_expert_routing = local_expert_routing
    return native
