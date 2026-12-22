"""The HBM layout and the block bookkeeping of the nkilib moe_cte MX kernels (moe_cte_mx.py).

Pure torch, with no NKI import, so that it tests on any host.

An MXFP8 checkpoint (tools/convert_mxfp8.py) holds each routed expert weight as
float8_e4m3fn values ``[E, K, N]`` and E8M0 scales ``[E, K / 32, N]``: one scale for each
32 consecutive rows of the contraction dimension K. kernel_layout() rewrites them once, at
compile time, into the kernel's HBM layout. No value is quantized again, because each
scaling group of the kernel is one checkpoint block. The layout facts, from the nkilib
torch references (bwmm_mx_torch_common.py, moe_tkg/mlp_proj_mx_torch.py):

* An MX x4 weight element at partition p of the 512-row tile t packs the contraction rows
  ``512 t + 4 p + q``, q = 0..3, in byte q. A scale covers 8 partitions of 4 rows: 32
  consecutive rows.
* The kernel reads hidden column ``q H / 4 + 128 t + p`` at (p, t, q).
  interleave_hidden() puts natural channel ``512 t + 4 p + q`` there, once per call.
* The gate/up projection writes intermediate column ``512 t + q w / 4 + p`` of a tile of
  width w (512, or I mod 512 for the last tile) to partition p, element q of tile t, and
  the down projection contracts that as row ``512 t + 4 p + q``. So the gate/up columns are
  permuted within each tile, and the down rows keep the checkpoint order.
* An intermediate size that is not a multiple of 512 keeps its partial last tile: I = 1280
  has a last tile of 256 columns on 64 partitions. The kernel zeroes the gate/up output on
  the other partitions, but it loads all 128 partitions of the down tile, so the down
  weight there is zero (not an FP8 NaN), with scale 127 (2 ** 0, not the E8M0 NaN 255).
"""
import torch

MX_BLOCK = 32
TILE = 512
PARTITIONS = 128
SCALE_ROWS = TILE // MX_BLOCK  # scale rows of a full 512-row tile
SCALE_ONE = 127  # E8M0 2 ** 0
SLOTS = 4  # tiles in one packed 128-partition scale block
TOP_K = 8
STATIC_POLICIES = ('auto', 'valid', 'lower', 'balanced', 'zero')


def kernel_intermediate(hidden, moe_kernel='nkilib_b', pad_intermediate=False):
    """Return the intermediate size of the kernel layout for a local intermediate size.

    'nkilib_b' takes any multiple of 32, or the next multiple of 512 with
    ``pad_intermediate`` (PR #20 padded 1280 to 1536). 'nkilib_i' needs a multiple of 1024.
    The extra columns are zero weights.

    Example:

        >>> kernel_intermediate(1280), kernel_intermediate(1280, pad_intermediate=True)
        (1280, 1536)
        >>> kernel_intermediate(1280, 'nkilib_i'), kernel_intermediate(320, 'nkilib_i')
        (2048, 1024)
    """
    if type(hidden) is not int or hidden <= 0 or hidden % MX_BLOCK:
        raise ValueError(f'The intermediate size must be a positive multiple of {MX_BLOCK}, not {hidden!r}')
    if moe_kernel == 'nkilib_i':
        return -(-hidden // 1024) * 1024
    if moe_kernel != 'nkilib_b':
        raise ValueError(f"moe_kernel must be 'nkilib_b' or 'nkilib_i', not {moe_kernel!r}")
    return -(-hidden // TILE) * TILE if pad_intermediate else hidden


def tile_widths(size):
    """Return the width of each 512-column intermediate tile.

    Example:

        >>> tile_widths(1280), tile_widths(320)
        ([512, 512, 256], [320])
    """
    return [min(TILE, size - start) for start in range(0, size, TILE)]


def down_partitions(size):
    """Return p_I, the partitions of the down weight: 128, or size / 4 below 512 (nkilib)."""
    return PARTITIONS if size > TILE else size // 4


def gate_up_source(hidden, size):
    """Return the checkpoint column of each kernel gate/up column of one half, or -1 for zero.

    Example:

        >>> gate_up_source(1280, 1280)[[0, 1, 128, 1024, 1088]].tolist()
        [0, 4, 1, 1024, 1025]
    """
    columns = []
    for tile, width in enumerate(tile_widths(size)):
        column = torch.arange(width)
        quarter = width // 4
        columns.append(tile * TILE + 4 * (column % quarter) + column // quarter)
    source = torch.cat(columns)
    return torch.where(source < hidden, source, -1)


def down_source(hidden, size):
    """Return the checkpoint row of each kernel down element ``[p_I, tiles, 4]``, or -1 for zero.

    Example:

        >>> source = down_source(1280, 1280)
        >>> tuple(source.shape), source[63, 2].tolist(), source[64, 2].tolist()
        ((128, 3, 4), [1276, 1277, 1278, 1279], [-1, -1, -1, -1])
    """
    widths = tile_widths(size)
    source = torch.full((down_partitions(size), len(widths), 4), -1, dtype=torch.int64)
    for tile, width in enumerate(widths):
        partition = torch.arange(width // 4)[:, None]
        source[:width // 4, tile] = tile * TILE + 4 * partition + torch.arange(4)
    return torch.where(source < hidden, source, -1)


def _as_x4(values):
    """Hold the 4 bytes of the last dim as one int32: the kernel views it as float8_e4m3fn_x4."""
    return values.contiguous().view(torch.int32).squeeze(-1)


def gate_up_layout(values, scales, hidden, size):
    """Return the kernel layout of gate/up: data ``[E, 128, 2, H / 512, size]`` and scales
    ``[E, 16, 2, H / 512, size]``.

    ``values`` are the FP8 bytes ``[E, H, 2 * hidden]`` (the gate half, then the up half) and
    ``scales`` the E8M0 bytes ``[E, H / 32, 2 * hidden]``.
    """
    experts, channels, width = values.shape
    if (width != 2 * hidden or channels % TILE or scales.shape != (experts, channels // MX_BLOCK, width)
            or values.dtype != torch.uint8 or scales.dtype != torch.uint8):
        raise ValueError('Expected uint8 gate/up values [E, H, 2I] and scales [E, H / 32, 2I]')
    source = gate_up_source(hidden, size)
    valid, columns = source >= 0, source.clamp_min(0)
    v = torch.where(valid, values.reshape(experts, channels, 2, hidden)[..., columns], 0)
    s = torch.where(valid, scales.reshape(experts, channels // MX_BLOCK, 2, hidden)[..., columns], SCALE_ONE)
    tiles = channels // TILE
    # data[e, p, g, t, c] packs v[e, 512 t + 4 p + q, g, c] in byte q.
    data = v.reshape(experts, tiles, PARTITIONS, 4, 2, size).permute(0, 2, 4, 1, 5, 3)
    # scale[e, j, g, t, c] = s[e, 16 t + j, g, c].
    scale = s.reshape(experts, tiles, SCALE_ROWS, 2, size).permute(0, 2, 3, 1, 4)
    return _as_x4(data), scale.contiguous()


def down_layout(values, scales, hidden, size):
    """Return the kernel layout of down: data ``[E, p_I, tiles, H]`` and scales
    ``[E, p_I / 8, tiles, H]`` (16 rows for each tile of 128 partitions).

    ``values`` are the FP8 bytes ``[E, hidden, H]`` and ``scales`` the E8M0 bytes
    ``[E, hidden / 32, H]``.
    """
    experts, rows, channels = values.shape
    if (rows != hidden or scales.shape != (experts, hidden // MX_BLOCK, channels)
            or values.dtype != torch.uint8 or scales.dtype != torch.uint8):
        raise ValueError('Expected uint8 down values [E, I, H] and scales [E, I / 32, H]')
    source = down_source(hidden, size)
    valid = (source >= 0)[..., None]
    # data[e, p, t, h] packs values[e, source[p, t, q], h] in byte q.
    data = torch.where(valid, values[:, source.clamp_min(0)], 0).permute(0, 1, 2, 4, 3)
    # Scale row j of tile t covers partitions 8j..8j+7: checkpoint rows 512 t + 32 j, + 32.
    first = source[0::8, :, 0]
    scale = torch.where((first >= 0)[..., None], scales[:, first.clamp_min(0) // MX_BLOCK], SCALE_ONE)
    return _as_x4(data), scale.contiguous()


def pack_scales(standard, tile_dim):
    """Fold standard ``[E, rows, ...]`` scales into the kernel's packed HBM layout.

    Tile t of axis ``tile_dim`` goes to packed block t // 4 at slot t % 4: standard row
    4 k + r (quadrant k) lands on partition 32 k + 4 slot + r, and every other partition is
    zero (nkilib test_utils._scatter_to_packed_gate_up). A down scale of fewer than 16 rows
    (p_I below 128) is zero-padded to 16 rows first. The packed block axis becomes dim 2:
    gate/up ``[E, 16, 2, nT, I] -> [E, 128, ceil(nT / 4), 2, I]``, down
    ``[E, rows, nT, H] -> [E, 128, ceil(nT / 4), H]``.

    Example:

        >>> pack_scales(torch.arange(16, dtype=torch.uint8).reshape(1, 16, 1, 1), 2)[0, :, 0, 0].nonzero().flatten().tolist()
        [1, 2, 3, 32, 33, 34, 35, 64, 65, 66, 67, 96, 97, 98, 99]
    """
    x = standard.movedim(tile_dim, 2)  # [E, rows, nT, ...]
    experts, rows, tiles, *rest = x.shape
    if rows > SCALE_ROWS:
        raise ValueError(f'Expected at most {SCALE_ROWS} scale rows, got {rows}')
    packs = -(-tiles // SLOTS)
    padded = torch.zeros((experts, SCALE_ROWS, packs * SLOTS, *rest), dtype=x.dtype)
    padded[:, :rows, :tiles] = x
    x = padded.reshape(experts, 4, 4, packs, SLOTS, *rest)  # [E, k, r, pack, slot, ...]
    x = x.permute(0, 1, 4, 2, 3, *range(5, x.ndim)).reshape(experts, 4, SLOTS * 4, packs, *rest)
    zeros = torch.zeros((experts, 4, 32 - SLOTS * 4, packs, *rest), dtype=x.dtype)
    return torch.cat((x, zeros), dim=2).reshape(experts, PARTITIONS, packs, *rest).contiguous()


def kernel_layout(gate_up, gate_up_scale, down, down_scale, *, hidden, size, packed):
    """Return the kernel-layout CPU tensors (gate_up, gate_up_scale, down, down_scale).

    The inputs are the loaded uint8 routed tensors of one rank, on any device. ``size`` is
    kernel_intermediate(hidden, ...). ``packed`` folds both scales (use_packed_scales).
    """
    gate_up, gate_up_scale, down, down_scale = (t.detach().cpu() for t in (gate_up, gate_up_scale, down, down_scale))
    gu, gus = gate_up_layout(gate_up, gate_up_scale, hidden, size)
    dn, dns = down_layout(down, down_scale, hidden, size)
    if packed:
        gus, dns = pack_scales(gus, 3), pack_scales(dns, 2)
    return gu, gus, dn, dns


def interleave_hidden(flat):
    """Move natural channel ``4 p + q`` to column ``q H / 4 + p``, the kernel's hidden order.

    Example:

        >>> interleave_hidden(torch.arange(8).reshape(1, 8)).tolist()
        [[0, 4, 1, 5, 2, 6, 3, 7]]
    """
    tokens, channels = flat.shape
    return flat.reshape(tokens, channels // 4, 4).transpose(1, 2).reshape(tokens, channels)


def local_routes(physical, owned_expert_ids, gates):
    """Return the route lookup ``[T, E]`` int32 and the affinities ``[T, E]`` of the local experts.

    ``lookup[t, j]`` is 1 + the top-k slot of the route of token t to local expert j (expert
    ``owned_expert_ids[j]``), or 0 off the route, the same as expert_parallel._local_expert_lookup;
    ``affinities[t, j]`` is the gate of that route, or 0, the same as
    moe_cte_partials.expert_affinities. Both come from one compare of the top-k slots with the
    owned experts: a token routes to an expert at most once, so each sum has one term at most.
    It replaces a scatter and a gather on GpSimd.

    Example:

        >>> lookup, gates = local_routes(torch.tensor([[5, 2], [-1, -1]]), torch.tensor([2, 7]),
        ...                              torch.tensor([[0.25, 0.75], [0.5, 0.5]]))
        >>> lookup.tolist(), gates.tolist()
        ([[2, 0], [0, 0]], [[0.75, 0.0], [0.0, 0.0]])
    """
    matches = physical.unsqueeze(-1) == owned_expert_ids.to(physical.dtype)  # [T, k, E]
    slots = torch.arange(1, physical.shape[1] + 1, device=physical.device, dtype=torch.int32).reshape(1, -1, 1)
    lookup = (matches.to(torch.int32) * slots).sum(dim=1, dtype=torch.int32)
    affinities = (matches.to(gates.dtype) * gates.unsqueeze(-1)).sum(dim=1)
    return lookup, affinities


def even_block_table(indices, block_experts, conditions, block_size, local_experts):
    """Pad the block table of routing.build_blockwise_mapping to an even block count.

    The mapper gives an odd count at every runway shape (79, 143, 271, 527 blocks at block
    256). The added block is padding like the mapper's own: -1 tokens, the last local
    expert and condition 0.
    """
    if block_experts.shape[0] % 2 == 0:
        return indices, block_experts, conditions
    return (torch.cat((indices, torch.full((block_size,), -1, device=indices.device, dtype=indices.dtype))),
            torch.cat((block_experts, torch.full((1,), local_experts - 1, device=block_experts.device,
                                                 dtype=block_experts.dtype))),
            torch.cat((conditions, torch.zeros(1, device=conditions.device, dtype=conditions.dtype))))


def static_block_count(policy, *, valid_tokens, tokens, block_size, local_experts, ep_degree):
    """Return the static-loop block count of a policy (moe_nkilib_static_blocks).

    The routes of one expert group are ``valid_tokens * 8 / ep_degree``, so
    ``c = routes / local_experts`` routes per local expert when they spread evenly.

    * 'auto': ``ceil(tokens * 8 / ep_degree / B)``, the count the shard_on_block kernel
      computes from the padded token count.
    * 'valid': ``ceil(routes / B)``, the count of PR #20.
    * 'lower': ``E * max(1, floor(c / B))``: every expert has at least that many blocks.
    * 'balanced': ``E * ceil(c / B)``: the block count of evenly spread routes.
    * 'zero': no static loop.

    Example:

        >>> [static_block_count(p, valid_tokens=3744, tokens=4096, block_size=256, local_experts=16, ep_degree=8)
        ...  for p in STATIC_POLICIES]
        [16, 15, 16, 16, 0]
    """
    routes = valid_tokens * TOP_K
    per_block = ep_degree * block_size
    if policy == 'auto':
        return -(-tokens * TOP_K // per_block)
    if policy == 'valid':
        return -(-routes // per_block)
    if policy == 'lower':
        return local_experts * max(1, routes // (per_block * local_experts))
    if policy == 'balanced':
        return local_experts * -(-routes // (per_block * local_experts))
    if policy == 'zero':
        return 0
    raise ValueError(f'The static block policy must be one of {STATIC_POLICIES}, not {policy!r}')


def shard_on_block_split(count, blocks):
    """Return (n_static_blocks, n_dynamic_blocks) for bwmm_shard_on_block_mx.

    ``blocks`` is the even block count. The static count rounds down to an even number
    below ``blocks``, so the two cores take the same number of static blocks and the
    dynamic loop keeps an even count (the kernel moves a block from one loop to the other
    when its count is odd). Below 2 static blocks, every block runs in the dynamic loop.

    Example:

        >>> shard_on_block_split(15, 144), shard_on_block_split(16, 144), shard_on_block_split(0, 144)
        ((14, -1), (16, -1), (-1, 144))
    """
    if blocks % 2:
        raise ValueError('Pad the block table to an even block count first')
    count = min(count, blocks - 2) // 2 * 2
    return (count, -1) if count >= 2 else (-1, blocks)


# The pre-quantized path (moe_cte_mx.make_mx_prequant_moe): nkilib rmsnorm_mx_prefill writes one
# row per token, [MXFP8 hidden (H bytes) | packed E8M0 scales | FP32 affinities of all experts],
# and bwmm_shard_on_block_mx gathers that row.

def packed_scale_columns(channels):
    """Return the scale bytes of a packed row: 128 for each 4 hidden tiles of 512.

    Example:

        >>> packed_scale_columns(3072)
        256
    """
    if channels % TILE:
        raise ValueError(f'The hidden size must be a multiple of {TILE}')
    return -(-(channels // TILE) // SLOTS) * PARTITIONS


def packed_row_affinity_offset(channels):
    """Return the FP32 column of the first affinity in the packed row (viewed as FP32).

    Example:

        >>> packed_row_affinity_offset(3072)
        832
    """
    return (channels + packed_scale_columns(channels)) // 4


def swizzle_h_index(channels):
    """Return the natural channel of each swizzle slot, the order rmsnorm_mx_prefill's router contracts.

    Slot ``512 t + 128 q + p`` holds channel ``512 t + 4 p + q`` (nkilib swizzle_h_index).

    Example:

        >>> swizzle_h_index(512)[[0, 1, 127, 128]].tolist()
        [0, 4, 508, 1]
    """
    if channels % TILE:
        raise ValueError(f'The hidden size must be a multiple of {TILE}')
    tiles = channels // TILE
    tile = torch.arange(tiles).reshape(tiles, 1, 1)
    q = torch.arange(4).reshape(1, 4, 1)
    p = torch.arange(PARTITIONS).reshape(1, 1, PARTITIONS)
    return (tile * TILE + 4 * p + q).reshape(-1)


def placement_order(log2phys, group_expert_ids):
    """Return the logical expert of each affinity column: column ``g E + j`` is local expert j of group g.

    ``group_expert_ids[g]`` lists the physical experts of expert group g in local row order
    (ExpertOwnershipPlan.group_ids_for); ``log2phys`` maps a logical expert to its physical one.
    The MoE kernel reads the affinity of local expert j at column ``ep_rank * E + j``, so the
    router's columns go in this order.

    Example:

        >>> placement_order(torch.tensor([2, 0, 3, 1]), [(1, 2), (3, 0)]).tolist()
        [3, 0, 2, 1]
    """
    order = torch.tensor([expert for ids in group_expert_ids for expert in ids], dtype=torch.int64)
    if sorted(order.tolist()) != list(range(log2phys.numel())):
        raise ValueError('The expert groups must hold every expert exactly once')
    phys2log = torch.argsort(log2phys.detach().cpu().to(torch.int64))
    return phys2log[order]


def router_layout(weight, bias, order):
    """Return the router of rmsnorm_mx_prefill's NOAUX_TC path as CPU tensors (BF16 [H, E], FP32 [1, E]).

    ``weight`` is the router ``[E, H]`` and ``bias`` the expert bias ``[E]``, both in logical
    expert order. The columns go in ``order`` (placement_order). The rows go in the swizzle H
    order (swizzle_h_index), stored partition-major, ``[128, H / 128, E]``, as the NOAUX_TC
    weight load reads them.

    Example:

        >>> w, b = router_layout(torch.ones(8, 512), torch.arange(8.), torch.arange(8).flip(0))
        >>> tuple(w.shape), w.dtype, b.tolist()
        ((512, 8), torch.bfloat16, [[7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0]])
    """
    experts, channels = weight.shape
    if bias.shape != (experts,) or order.shape != (experts,):
        raise ValueError('Expected a router [E, H], a bias [E] and an expert order [E]')
    w = weight.detach().cpu().to(torch.bfloat16).t()[:, order]  # [H, E], natural H
    w = w[swizzle_h_index(channels)]  # swizzle H order
    w = w.reshape(channels // PARTITIONS, PARTITIONS, experts).transpose(0, 1).reshape(channels, experts)
    return w.contiguous(), bias.detach().cpu().to(torch.float32)[order].reshape(1, experts).contiguous()
