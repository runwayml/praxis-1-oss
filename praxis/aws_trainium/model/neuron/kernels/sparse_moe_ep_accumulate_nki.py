"""Single-call paired dense dispatch with one common large SBUF workspace.

The shared workspace/lifetimes are an explicit additional change; this source
does not establish backend peak memory or absence of spills.
"""
import nki
import nki.isa as nisa
import nki.language as nl
from nki.isa import oob_mode
from nkilib.core.moe.moe_cte.bwmm_shard_on_block import load_down_proj_weight, load_gate_up_proj_weights


def _rows(tile, width):
    # The first width rows of a 128-row intermediate tile. Only the last tile of an
    # intermediate size that is not a multiple of 128 (I 160) is partial.
    return tile if width == 128 else tile[0:width]


def compute_block(block, values, input_indices, output_indices, block_experts,
                  gate_up, down, flat_gates, own_output, gu_weights,
                  down_weights, input_tiles, intermediates):
    # Top-level explicit-argument helper: do not directly call nested functions.
    _, channels = values.shape
    _, hidden, _ = down.shape
    expert = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=expert, src=block_experts.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=block, indirect_dim=0))
    load_gate_up_proj_weights(gate_up, expert, nl.bfloat16, load_dst=gu_weights)
    load_down_proj_weight(down, expert, nl.bfloat16, load_dst=down_weights)
    token_ids = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=token_ids, src=input_indices.ap(pattern=[[1, 128], [1, 1]], offset=0, scalar_offset=block, indirect_dim=0))
    routes = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=routes, src=output_indices.ap(pattern=[[1, 128], [1, 1]], offset=0, scalar_offset=block, indirect_dim=0))
    block_gates = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=block_gates, value=0)
    nisa.dma_copy(dst=block_gates, src=flat_gates.ap(pattern=[[1, 128], [1, 1]], offset=0, vector_offset=routes, indirect_dim=0), oob_mode=oob_mode.skip)
    for channel_tile in range(channels // 128):
        gathered = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=gathered, value=0)
        nisa.dma_copy(dst=gathered, src=values.ap(pattern=[[channels, 128], [1, 128]], offset=channel_tile * 128, vector_offset=token_ids, indirect_dim=0), oob_mode=oob_mode.skip)
        transposed_psum = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=transposed_psum, data=gathered)
        nisa.tensor_copy(dst=input_tiles[channel_tile], src=transposed_psum)
    for hidden_tile in range((hidden + 127) // 128):
        width = min(128, hidden - hidden_tile * 128)
        projections = []
        for projection in range(2):
            psum = nl.ndarray((width, 128), dtype=nl.float32, buffer=nl.psum)
            for channel_tile in range(channels // 128):
                weights = gu_weights[channel_tile // 4][channel_tile % 4 // 2]
                nisa.nc_matmul(dst=psum, stationary=weights[:, channel_tile % 2, projection, nl.ds(hidden_tile * 128, width)], moving=input_tiles[channel_tile])
            rounded = nl.ndarray((width, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=rounded, src=psum)
            projections.append(rounded)
        activated = nl.ndarray((width, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.activation(dst=activated, op=nl.silu, data=projections[0])
        nisa.tensor_tensor(dst=_rows(intermediates[hidden_tile], width), data1=activated, op=nl.multiply, data2=projections[1])
    for output_tile in range(channels // 512):
        psum = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
        for hidden_tile in range((hidden + 127) // 128):
            width = min(128, hidden - hidden_tile * 128)
            nisa.nc_matmul(dst=psum, stationary=_rows(intermediates[hidden_tile], width), moving=down_weights[hidden_tile][:width, nl.ds(output_tile * 512, 512)])
        rounded = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=rounded, src=psum)
        weighted = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=weighted, data=rounded, op0=nl.multiply, operand0=block_gates)
        target = own_output.ap(pattern=[[channels, 128], [1, 512]], offset=output_tile * 512, vector_offset=token_ids, indirect_dim=0)
        nisa.dma_compute(dst=target, srcs=[target, weighted], reduce_op=nl.add, unique_indices=True, oob_mode=oob_mode.skip)


@nki.jit
def sparse_ep_dense_dispatch(values, indices, route_ids, block_experts, conditions,
                             gate_up, down, gates, dispatch_ends):
    tokens, channels = values.shape
    _, hidden, _ = down.shape
    programs, program = nl.num_programs(0), nl.program_id(0)
    blocks = block_experts.shape[0]
    # The intermediate size of one rank is 1280 / moe_tp_degree (1280 is EP8).
    assert channels == 3072 and hidden in (160, 320, 640, 1280), 'Require C3072 and H 1280/1, /2, /4 or /8'
    hidden_tiles = (hidden + 127) // 128
    assert dispatch_ends.shape == (1, 2) and dispatch_ends.dtype == nl.int32, 'Require paired int32[1,2] endpoints'
    bounds = nl.ndarray((1, 2), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bounds, src=dispatch_ends)
    fast_end, slow_end = nisa.register_alloc(), nisa.register_alloc()
    nisa.register_load(dst=fast_end, src=bounds[:, 0:1])
    nisa.register_load(dst=slow_end, src=bounds[:, 1:2])
    output = nl.ndarray((programs, tokens, channels), dtype=nl.float32, buffer=nl.shared_hbm)
    own_output = output[program, :, :]
    zeros = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zeros, value=0)
    for rows in range(tokens // 128):
        for columns in range(channels // 512):
            nisa.dma_copy(dst=own_output.ap(pattern=[[channels, 128], [1, 512]], offset=rows * 128 * channels + columns * 512), src=zeros)
    input_indices = indices.reshape((blocks, 128))
    output_indices = route_ids.reshape((blocks, 128))
    flat_gates = gates.reshape((tokens * gates.shape[1], 1))

    # Allocate each dominant bank exactly once, outside both dynamic paths.
    # Initializing the weight workspace is explicit in both control/candidate.
    # The banks are placed from the bottom of kernel SBUF: inside a fused model
    # graph the allocator can otherwise put one on the reserved last 8 bytes of
    # SBUF (NCC_INLA001 EvalAccelReservedLoc).
    gu_bytes, down_bytes = 2 * 2 * hidden * 2, channels * 2
    gu_weights = []
    for channel_tile in range(channels // 512):
        pair = []
        for half in range(2):
            bank = nl.ndarray((128, 2, 2, hidden), dtype=nl.bfloat16, buffer=nl.sbuf,
                              address=(0, (2 * channel_tile + half) * gu_bytes))
            nisa.memset(dst=bank, value=0)
            pair.append(bank)
        gu_weights.append(pair)
    down_weights = []
    for hidden_tile in range(hidden_tiles):
        bank = nl.ndarray((128, channels), dtype=nl.bfloat16, buffer=nl.sbuf,
                          address=(0, channels // 512 * 2 * gu_bytes + hidden_tile * down_bytes))
        nisa.memset(dst=bank, value=0)
        down_weights.append(bank)
    input_tiles = []
    for channel_tile in range(channels // 128):
        input_tiles.append(nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf))
    intermediates = []
    for hidden_tile in range(hidden_tiles):
        intermediates.append(nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf))

    def fast_block(block):
        compute_block(block, values, input_indices, output_indices, block_experts,
            gate_up, down, flat_gates, own_output, gu_weights, down_weights, input_tiles, intermediates)

    def guarded_block(block):
        condition = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=condition, src=conditions.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=block, indirect_dim=0))
        valid = nisa.register_alloc()
        nisa.register_load(dst=valid, src=condition)
        def run_valid(_):
            compute_block(block, values, input_indices, output_indices, block_experts,
                gate_up, down, flat_gates, own_output, gu_weights, down_weights, input_tiles, intermediates)
        nl.fori_loop(0, valid, run_valid)

    # Exactly one bound can be nonzero; both programs receive the same even
    # bounds. The zero-trip path performs no block arithmetic or metadata DMA.
    nl.fori_loop(program, fast_end, fast_block, step=programs)
    nl.fori_loop(program, slow_end, guarded_block, step=programs)
    return output
