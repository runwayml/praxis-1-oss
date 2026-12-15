"""MXFP8 routed partials through the nkilib moe_cte MX kernels (TRN3), for each moe_tp_degree.

With MXFP8 assets (tools/convert_mxfp8.py), moe_mx_kernel picks one of:

* 'nkilib_b': nkilib.core bwmm_shard_on_block_mx. The two cores split the blocks. Each runs
  its half of the first n_static blocks in a static loop that prefetches the next block, then
  the two take turns on the active blocks of the rest in a dynamic loop (moe_nkilib_static_blocks
  sets n_static). skip_token: a -1 token slot does no token or output DMA. skip_weight
  (moe_mx_skip_weight): a block of the same expert as the previous block on its core
  loads no weights; with the intermediate above 512, the whole gate/up expert then stays in
  SBUF. Packed scales (moe_nkilib_packed_scales) load each expert's scales in one HWDGE DMA.
  The intermediate keeps its size (1280 at EP8), or pads to a multiple of 512 with
  moe_nkilib_pad_intermediate.
* 'nkilib_i': nkilib.core blockwise_mm_shard_intermediate_mx_hybrid. Both cores run each
  block, on half of the intermediate, which must be a multiple of 1024 (1280 pads to 2048
  with zero weights). It runs n_static blocks, then the rest of the active blocks; it has no
  skip_weight and no packed scales. A padding token slot holds T, the index of a zero row.

Both quantize the block's hidden states and the SwiGLU intermediate to MXFP8 on the fly, run
both projections on the MX matmul (W8A8), and accumulate the routes in BF16. The weights are
in the kernel layout of moe_mx_layout.kernel_layout, built once at compile time.

With moe_mx_prequant ('nkilib_b' only, make_mx_prequant_moe), nkilib rmsnorm_mx_prefill runs
the block's MoE input RMSNorm and the router, and quantizes each token to MXFP8 once. It packs
[hidden | scales | gates] into one row per token, which 'nkilib_b' gathers instead of the BF16
hidden states and the separate affinities.
"""
import nki
import nki.language as nl
import torch
from nkilib.core.moe.moe_cte.bwmm_shard_on_I_mx import blockwise_mm_shard_intermediate_mx_hybrid
from nkilib.core.moe.moe_cte.bwmm_shard_on_block_mx import bwmm_shard_on_block_mx
from nkilib.core.moe.moe_cte.moe_cte_utils import SkipMode
from nkilib.core.rmsnorm.rmsnorm_mx_prefill import rmsnorm_mx_prefill
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode, QuantizationType, RouterActFnType
from praxis.aws_trainium.model import contract
from .expert_parallel import routed_geometry
from .moe_mx_layout import (PARTITIONS, STATIC_POLICIES, TILE, TOP_K, down_partitions, even_block_table,
                            interleave_hidden, kernel_intermediate, local_routes, packed_row_affinity_offset,
                            shard_on_block_split, static_block_count)


# SkipMode is an NKI object, not a tensor, so a trace-mode wrapper builds it. The NKI frontend
# resolves the names of a kernel in its module globals, so these are top level.
@nki.jit(mode='trace')
def moe_cte_mx_shard_on_block(hidden_states, expert_affinities_masked, gate_up_proj_weight, down_proj_weight,
                              token_position_to_id, block_to_expert, conditions, gate_up_proj_scale,
                              down_proj_scale, block_size, n_static_blocks, n_dynamic_blocks, ep_degree,
                              skip_weight, packed_scales):
    return bwmm_shard_on_block_mx(
        hidden_states=hidden_states, expert_affinities_masked=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight, down_proj_weight=down_proj_weight,
        token_position_to_id=token_position_to_id, block_to_expert=block_to_expert, conditions=conditions,
        gate_up_proj_scale=gate_up_proj_scale, down_proj_scale=down_proj_scale, block_size=block_size,
        n_static_blocks=n_static_blocks, n_dynamic_blocks=n_dynamic_blocks, top_k=TOP_K, ep_degree=ep_degree,
        activation_function=ActFnType.SiLU, skip_dma=SkipMode(skip_token=True, skip_weight=skip_weight),
        compute_dtype=nl.bfloat16, weight_dtype=nl.float8_e4m3fn_x4, is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE, use_packed_scales=packed_scales)


@nki.jit(mode='trace')
def moe_rmsnorm_mx_router(hidden_states, gamma, router_weights, router_bias, eps, routed_scaling_factor):
    # NOAUX_TC with one group is NeuronMoE.routing: sigmoid scores, the top 8 of scores + bias,
    # gates normalized over the selected pre-bias scores (then scaled). pack_affinities puts
    # the FP32 gates of all experts at the end of each packed row; emit_norm_bf16 gives the
    # BF16 normed input of the shared expert.
    packed, norm = rmsnorm_mx_prefill(
        hidden_states=hidden_states, gamma=gamma, router_weights=router_weights, router_bias=router_bias,
        eps=eps, top_k=TOP_K, router_act_fn=RouterActFnType.NOAUX_TC, n_group=1, topk_group=1,
        routed_scaling_factor=routed_scaling_factor, qmx_output_dtype=nl.float8_e4m3fn_x4, pack_scales=True,
        pack_affinities=True, emit_norm_bf16=True)
    return packed, norm


@nki.jit(mode='trace')
def moe_cte_mx_shard_on_block_prequant(hidden_states, gate_up_proj_weight, down_proj_weight, token_position_to_id,
                                       block_to_expert, conditions, gate_up_proj_scale, down_proj_scale, ep_rank,
                                       block_size, n_static_blocks, n_dynamic_blocks, ep_degree, skip_weight,
                                       packed_scales):
    # expert_affinities_masked None: the affinities are in the packed rows of hidden_states,
    # and the kernel reads expert j of this rank's group at column ep_rank * E_local + j.
    return bwmm_shard_on_block_mx(
        hidden_states=hidden_states, expert_affinities_masked=None,
        gate_up_proj_weight=gate_up_proj_weight, down_proj_weight=down_proj_weight,
        token_position_to_id=token_position_to_id, block_to_expert=block_to_expert, conditions=conditions,
        gate_up_proj_scale=gate_up_proj_scale, down_proj_scale=down_proj_scale, ep_rank=ep_rank,
        block_size=block_size, n_static_blocks=n_static_blocks, n_dynamic_blocks=n_dynamic_blocks, top_k=TOP_K,
        ep_degree=ep_degree, activation_function=ActFnType.SiLU,
        skip_dma=SkipMode(skip_token=True, skip_weight=skip_weight), compute_dtype=nl.bfloat16,
        weight_dtype=nl.float8_e4m3fn_x4, is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE, use_packed_scales=packed_scales,
        quantization_type=QuantizationType.MX)


@nki.jit(mode='trace')
def moe_cte_mx_shard_on_intermediate(conditions, hidden_states, expert_affinities_masked, gate_up_proj_weight,
                                     down_proj_weight, token_position_to_id, block_to_expert, gate_up_proj_scale,
                                     down_proj_scale, block_size, num_static_block):
    return blockwise_mm_shard_intermediate_mx_hybrid(
        conditions=conditions, hidden_states=hidden_states, expert_affinities_masked=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight, down_proj_weight=down_proj_weight,
        token_position_to_id=token_position_to_id, block_to_expert=block_to_expert,
        gate_up_proj_scale=gate_up_proj_scale, down_proj_scale=down_proj_scale, block_size=block_size,
        num_static_block=num_static_block, activation_function=ActFnType.SiLU,
        skip_dma=SkipMode(skip_token=False, skip_weight=False), compute_dtype=nl.bfloat16,
        weight_dtype=nl.float8_e4m3fn_x4, is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE)


def kernel_shapes(moe_kernel, tp_degree, *, packed_scales, pad_intermediate, channels=contract.TRUNK_DIM):
    """Return the shapes of the four kernel-layout tensors (gate_up, its scales, down, its scales).

    Example:

        >>> kernel_shapes('nkilib_b', 1, packed_scales=True, pad_intermediate=False)
        ((16, 128, 2, 6, 1280), (16, 128, 2, 2, 1280), (16, 128, 3, 3072), (16, 128, 1, 3072))
    """
    local_experts, hidden = routed_geometry(tp_degree)
    size = kernel_intermediate(hidden, moe_kernel, pad_intermediate)
    tiles, i_tiles, p_i = channels // TILE, -(-size // TILE), down_partitions(size)
    packed = packed_scales and moe_kernel == 'nkilib_b'
    gate_up_scale = ((local_experts, PARTITIONS, -(-tiles // 4), 2, size) if packed
                     else (local_experts, PARTITIONS // 8, 2, tiles, size))
    down_scale = (local_experts, PARTITIONS, -(-i_tiles // 4), channels) if packed else (local_experts, p_i // 8, i_tiles, channels)
    return ((local_experts, PARTITIONS, 2, tiles, size), gate_up_scale, (local_experts, p_i, i_tiles, channels), down_scale)


def make_mx_partials(moe_kernel, *, num_experts=128, tp_degree=1, block_size=256, skip_weight=True,
                     static_blocks='lower', packed_scales=True, pad_intermediate=False, kernel=None, mapper=None):
    """Return the routed-partials region of an nkilib moe_cte MX kernel for a routed TP degree.

    The region takes ``(flat, physical, gates, gate_up, gate_up_scale, down, down_scale,
    owned_expert_ids, valid_tokens)`` with the kernel-layout tensors of kernel_shapes, and
    returns the FP32 partial of the routed experts, like make_nkilib_partials. ``valid_tokens``
    (the unpadded rows of the chunk, a Python int) sets the static block count.
    ``kernel`` stands in for ``wrap_nki`` of the kernel and ``mapper`` for
    ``routing.build_blockwise_mapping``, for tests. ``skip_weight``, ``packed_scales`` and
    ``pad_intermediate`` apply to 'nkilib_b' only.

    Example:

        >>> partials = make_mx_partials('nkilib_b', tp_degree=1, block_size=256, static_blocks='lower')
    """
    if num_experts != contract.MOE_EXPERTS or block_size not in (128, 256, 512, 1024):
        raise ValueError('Require 128 experts and block size 128, 256, 512 or 1024')
    if moe_kernel not in ('nkilib_b', 'nkilib_i'):
        raise ValueError(f"moe_kernel must be 'nkilib_b' or 'nkilib_i' with MXFP8 experts, not {moe_kernel!r}")
    if moe_kernel == 'nkilib_i' and block_size % 256:
        raise ValueError("moe_kernel 'nkilib_i' needs moe_nkilib_block_size 256, 512 or 1024")
    if static_blocks not in STATIC_POLICIES or any(type(v) is not bool for v in (skip_weight, packed_scales,
                                                                                    pad_intermediate)):
        raise ValueError(f'static_blocks must be one of {STATIC_POLICIES}, and the switches bools')
    local_experts, _ = routed_geometry(tp_degree)
    ep_degree = contract.POLICY_WORKERS // tp_degree
    shapes = kernel_shapes(moe_kernel, tp_degree, packed_scales=packed_scales, pad_intermediate=pad_intermediate)
    from praxis.aws_trainium.model.neuron.sparse_moe import _padded_sparse_tokens
    device_type = None
    if kernel is None:
        from torch_neuronx import wrap_nki
        kernel = wrap_nki(moe_cte_mx_shard_on_block if moe_kernel == 'nkilib_b' else moe_cte_mx_shard_on_intermediate)
        device_type = 'neuron'
    if mapper is None:
        from praxis.aws_trainium.model.neuron.routing import build_blockwise_mapping as mapper
    compute, build_blockwise_mapping = kernel, mapper

    def native(flat, physical, gates, gate_up, gate_up_scale, down, down_scale, owned_expert_ids=None,
               valid_tokens=None):
        tokens, channels = flat.shape
        weights = (gate_up, gate_up_scale, down, down_scale)
        if ((device_type is not None and flat.device.type != device_type) or channels != contract.TRUNK_DIM
                or physical.shape != (tokens, TOP_K) or gates.shape != physical.shape
                or physical.dtype not in (torch.int32, torch.int64)
                or flat.dtype != torch.bfloat16 or gates.dtype != torch.bfloat16
                or tuple(tuple(w.shape) for w in weights) != shapes
                or gate_up.dtype != torch.int32 or down.dtype != torch.int32
                or gate_up_scale.dtype != torch.uint8 or down_scale.dtype != torch.uint8
                or any(t.device != flat.device for t in (physical, gates, *weights))):
            raise ValueError('Require kernel-layout MXFP8 EP x TP experts and BF16 activations')
        if (owned_expert_ids is None or owned_expert_ids.shape != (local_experts,)
                or owned_expert_ids.dtype != torch.int64 or owned_expert_ids.device != flat.device):
            raise ValueError('Require validated device-local physical expert ownership')
        valid = tokens if valid_tokens is None else valid_tokens
        if type(valid) is not int or not 0 <= valid <= tokens:
            raise ValueError('valid_tokens must be an integer within the token shape')
        lookup, affinities = local_routes(physical, owned_expert_ids, gates)
        padded = _padded_sparse_tokens(tokens)
        if padded != tokens:
            flat = torch.cat((flat, torch.zeros(padded - tokens, channels, device=flat.device, dtype=flat.dtype)))
            lookup = torch.cat((lookup, torch.zeros(padded - tokens, local_experts, device=flat.device, dtype=torch.int32)))
            affinities = torch.cat((affinities, torch.zeros(padded - tokens, local_experts, device=flat.device,
                                                            dtype=affinities.dtype)))
        _, indices, block_experts, conditions = build_blockwise_mapping(
            lookup.float(), local_experts, TOP_K, block_size, moe_group=None, tp_degree=1)
        count = static_block_count(static_blocks, valid_tokens=valid, tokens=padded, block_size=block_size,
                                   local_experts=local_experts, ep_degree=ep_degree)
        if moe_kernel == 'nkilib_b':
            indices, block_experts, conditions, n_static, n_dynamic = _shard_on_block_table(
                indices, block_experts, conditions, count, static_blocks, block_size, local_experts)
            output = compute[2](hidden_states=interleave_hidden(flat), expert_affinities_masked=affinities.reshape(-1, 1),
                gate_up_proj_weight=gate_up, down_proj_weight=down, token_position_to_id=indices,
                block_to_expert=block_experts, conditions=conditions,
                gate_up_proj_scale=gate_up_scale, down_proj_scale=down_scale, block_size=block_size,
                n_static_blocks=n_static, n_dynamic_blocks=n_dynamic, ep_degree=ep_degree,
                skip_weight=skip_weight, packed_scales=packed_scales)
            # [2, T, H]: the kernel reduces both cores into plane 0.
            return output[0, :tokens].float()
        # The kernel runs the first count blocks, then blocks count..sum(conditions) - 1. The
        # active blocks are a prefix. A padding slot holds token T, an extra zero row.
        blocks = block_experts.shape[0]
        conditions = torch.cat((conditions.to(torch.int32), torch.zeros(1, device=conditions.device, dtype=torch.int32)))
        indices = torch.where(indices >= 0, indices, padded).to(torch.int32)
        flat = torch.cat((flat, torch.zeros(1, channels, device=flat.device, dtype=flat.dtype)))
        affinities = torch.cat((affinities, torch.zeros(1, local_experts, device=affinities.device,
                                                        dtype=affinities.dtype))).reshape(-1, 1)
        output = compute[2](conditions=conditions, hidden_states=interleave_hidden(flat),
            expert_affinities_masked=affinities, gate_up_proj_weight=gate_up, down_proj_weight=down,
            token_position_to_id=indices, block_to_expert=block_experts.to(torch.int32).reshape(-1, 1),
            gate_up_proj_scale=gate_up_scale, down_proj_scale=down_scale, block_size=block_size,
            num_static_block=min(count, blocks))
        return output[:tokens].float()
    native.config = dict(moe_kernel=moe_kernel, tp_degree=tp_degree, block_size=block_size, skip_weight=skip_weight,
                         static_blocks=static_blocks, packed_scales=packed_scales, pad_intermediate=pad_intermediate)
    return native


def _shard_on_block_table(indices, block_experts, conditions, count, static_blocks, block_size, local_experts):
    """Return the int32 block table of bwmm_shard_on_block_mx and its static/dynamic block split."""
    indices, block_experts, conditions = even_block_table(indices, block_experts, conditions, block_size, local_experts)
    n_static, n_dynamic = (-1, -1) if static_blocks == 'auto' else shard_on_block_split(count, block_experts.shape[0])
    # The dynamic loop reads conditions[N + 1]; the active blocks are a prefix.
    conditions = torch.cat((conditions.to(torch.int32), torch.zeros(2, device=conditions.device, dtype=torch.int32)))
    return (indices.to(torch.int32), block_experts.to(torch.int32).reshape(-1, 1), conditions,
            n_static, n_dynamic)


def make_mx_prequant_moe(*, group, num_experts=128, tp_degree=1, block_size=256, skip_weight=True,
                         static_blocks='lower', packed_scales=True, pad_intermediate=False, routed_scale=1.0,
                         norm_kernel=None, kernel=None, mapper=None):
    """Return the pre-quantized MoE region: input RMSNorm, router and MXFP8 routed experts of one rank.

    nkilib rmsnorm_mx_prefill (moe_rmsnorm_mx_router) normalizes the block input, routes it
    and quantizes it to MXFP8 once per token. It writes one packed row per token, [MXFP8
    hidden | packed scales | FP32 gates of all 128 experts], and the BF16 normed input.
    bwmm_shard_on_block_mx then gathers the packed rows of each block in one DMA and reads
    the gate of local expert j at column ``group * E_local + j``, so the router columns are
    in placement order (moe_mx_layout.router_layout). The MoE kernel quantizes no hidden
    states and gathers no separate affinities.

    The region takes ``(x, gamma, router_weights, router_bias, gate_up, gate_up_scale, down,
    down_scale, ep_rank, tokens, eps)``:

    * ``x``: the BF16 block input ``[valid, C]`` before the norm: the valid rows of a chunk.
    * ``gamma``: the FP32 norm weight ``[1, C]``, with the block scale folded in.
    * ``router_weights``, ``router_bias``: router_layout.
    * the experts in the kernel layout of kernel_shapes('nkilib_b', ...).
    * ``ep_rank``: int32 ``[1, 1]`` holding ``group``, the expert group of this rank.
    * ``tokens``: the padded chunk size (a Python int, at least ``valid``). It sets the
      route mapper's token count and the static block count, like the chunk of make_mx_partials.

    It returns the routed partial ``[valid, C]`` in BF16, with the gates and ``routed_scale``
    applied, the BF16 normed input ``[valid, C]`` for the shared expert, and the FP32 gates of
    all experts ``[valid, 128]`` in placement order (scaled; for tests). The norm runs on
    ``valid`` rows rounded up to 128, not on the padded chunk. ``kernel``, ``norm_kernel`` and
    ``mapper`` stand in for the two ``wrap_nki`` kernels and routing.build_blockwise_mapping,
    for tests.

    Example:

        >>> moe = make_mx_prequant_moe(group=3, routed_scale=contract.MOE_ROUTED_SCALE)
    """
    if num_experts != contract.MOE_EXPERTS or block_size not in (128, 256, 512, 1024):
        raise ValueError('Require 128 experts and block size 128, 256, 512 or 1024')
    if static_blocks not in STATIC_POLICIES or any(type(v) is not bool for v in (skip_weight, packed_scales,
                                                                                    pad_intermediate)):
        raise ValueError(f'static_blocks must be one of {STATIC_POLICIES}, and the switches bools')
    local_experts, _ = routed_geometry(tp_degree)
    ep_degree = contract.POLICY_WORKERS // tp_degree
    if type(group) is not int or group not in range(ep_degree):
        raise ValueError(f'group must be an expert group 0..{ep_degree - 1}, not {group!r}')
    shapes = kernel_shapes('nkilib_b', tp_degree, packed_scales=packed_scales, pad_intermediate=pad_intermediate)
    channels = contract.TRUNK_DIM
    offset = packed_row_affinity_offset(channels)  # the FP32 column of the first gate
    first = offset + group * local_experts
    from praxis.aws_trainium.model.neuron.sparse_moe import _padded_sparse_tokens
    device_type = None
    if norm_kernel is None or kernel is None:
        from torch_neuronx import wrap_nki
        norm_kernel = norm_kernel or wrap_nki(moe_rmsnorm_mx_router)
        kernel = kernel or wrap_nki(moe_cte_mx_shard_on_block_prequant)
        device_type = 'neuron'
    if mapper is None:
        from praxis.aws_trainium.model.neuron.routing import build_blockwise_mapping as mapper
    compute, route, build_blockwise_mapping = kernel, norm_kernel, mapper

    def native(x, gamma, router_weights, router_bias, gate_up, gate_up_scale, down, down_scale, ep_rank, tokens,
               eps=1e-6, row_mask=None):
        valid = x.shape[0]
        weights = (gate_up, gate_up_scale, down, down_scale)
        if ((device_type is not None and x.device.type != device_type) or x.shape != (valid, channels)
                or x.dtype != torch.bfloat16 or gamma.shape != (1, channels) or gamma.dtype != torch.float32
                or router_weights.shape != (channels, num_experts) or router_weights.dtype != torch.bfloat16
                or router_bias.shape != (1, num_experts) or router_bias.dtype != torch.float32
                or tuple(tuple(w.shape) for w in weights) != shapes
                or gate_up.dtype != torch.int32 or down.dtype != torch.int32
                or gate_up_scale.dtype != torch.uint8 or down_scale.dtype != torch.uint8
                or ep_rank.shape != (1, 1) or ep_rank.dtype != torch.int32
                or any(t.device != x.device for t in (gamma, router_weights, router_bias, ep_rank, *weights))):
            raise ValueError('Require the BF16 block input, the router layout and kernel-layout MXFP8 experts')
        if type(tokens) is not int or not 1 <= valid <= tokens:
            raise ValueError('tokens must be an integer of at least the valid rows')
        padded = _padded_sparse_tokens(tokens)
        rows = -(-valid // PARTITIONS) * PARTITIONS  # <= padded, a multiple of 128
        if rows != valid:
            x = torch.cat((x, torch.zeros(rows - valid, channels, device=x.device, dtype=x.dtype)))
        packed, normed = route[2](hidden_states=x.reshape(1, rows, channels), gamma=gamma,
                                  router_weights=router_weights, router_bias=router_bias, eps=float(eps),
                                  routed_scaling_factor=float(routed_scale))
        # packed is the FP32 view of the rows. The gates of the padding rows are not zero, so
        # the mapper sees the valid rows only, zero-padded to the chunk.
        gates = packed[:valid, first:first + local_experts]
        if row_mask is not None:
            if row_mask.shape != (valid,) or row_mask.dtype != torch.bool or row_mask.device != x.device:
                raise ValueError('Require one device boolean per physical MoE input row')
            # Suppress dummy queries BEFORE block mapping. They consume no
            # routed-expert slot, even though the fused router computes scores.
            gates = torch.where(row_mask[:, None], gates, 0.)
        if padded != valid:
            gates = torch.cat((gates, torch.zeros(padded - valid, local_experts, device=x.device, dtype=gates.dtype)))
        _, indices, block_experts, conditions = build_blockwise_mapping(
            gates, local_experts, TOP_K, block_size, moe_group=None, tp_degree=1)
        count = static_block_count(static_blocks, valid_tokens=valid, tokens=padded, block_size=block_size,
                                   local_experts=local_experts, ep_degree=ep_degree)
        indices, block_experts, conditions, n_static, n_dynamic = _shard_on_block_table(
            indices, block_experts, conditions, count, static_blocks, block_size, local_experts)
        output = compute[2](hidden_states=packed, gate_up_proj_weight=gate_up, down_proj_weight=down,
            token_position_to_id=indices, block_to_expert=block_experts,
            conditions=conditions, gate_up_proj_scale=gate_up_scale, down_proj_scale=down_scale, ep_rank=ep_rank,
            block_size=block_size, n_static_blocks=n_static, n_dynamic_blocks=n_dynamic, ep_degree=ep_degree,
            skip_weight=skip_weight, packed_scales=packed_scales)
        # [2, rows, H]: the kernel reduces both cores into plane 0.
        return output[0, :valid], normed[:valid], packed[:valid, offset:offset + num_experts]
    native.config = dict(moe_kernel='nkilib_b', tp_degree=tp_degree, block_size=block_size, skip_weight=skip_weight,
                         static_blocks=static_blocks, packed_scales=packed_scales, pad_intermediate=pad_intermediate,
                         prequant=True, group=group)
    return native
