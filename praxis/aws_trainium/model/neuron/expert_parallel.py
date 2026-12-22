"""EP8 (or EP x TP) routed experts with paired dispatch and a TP8 shared-expert finish."""
import torch
from torch.nn import functional as F
from praxis.aws_trainium.model import contract
from .moe import NeuronMoE, _RoutedExperts
from .expert_ownership import MOE_TP_DEGREES, moe_tp_coordinates, validate_owned_expert_ids
from .parallel import row_parallel_finish, sp_gather, get_sp_padded_len

MOE_KERNELS = ('runway', 'nkilib_b', 'nkilib_i')
MOE_MX_KERNELS = ('nkilib_b', 'nkilib_i')
# 'bf16': BF16 routed experts. 'mxfp8': the MXFP8 routed experts of tools/convert_mxfp8.py,
# through the nkilib moe_cte MX kernels (moe_cte_mx.py, TRN3 only).
ROUTED_FORMATS = ('bf16', 'mxfp8')


def moe_tp_degree():
    """Return the routed TP degree of the contract (``moe_tp_degree``: 1, 2, 4 or 8).

    Example:

        >>> moe_tp_degree()  # the default, EP8
        1
    """
    value = contract.ENABLED_FEATURES.get('moe_tp_degree', 1)
    if type(value) is not int or value not in MOE_TP_DEGREES:
        raise ValueError(f'moe_tp_degree must be one of {MOE_TP_DEGREES}, not {value!r}')
    return value


def moe_kernel(routed_format='bf16'):
    """Return the routed expert kernel of the contract for a routed format.

    BF16 experts take ``moe_kernel``, MXFP8 experts ``moe_mx_kernel`` (moe_cte_mx.py).

    Example:

        >>> moe_kernel(), moe_kernel('mxfp8')  # the defaults: nkilib shard_on_I, nkilib MX shard_on_block
        ('nkilib_i', 'nkilib_b')
    """
    if routed_format == 'mxfp8':
        value = contract.ENABLED_FEATURES.get('moe_mx_kernel', 'nkilib_b')
        if value not in MOE_MX_KERNELS:
            raise ValueError(f'moe_mx_kernel must be one of {MOE_MX_KERNELS}, not {value!r}')
        return value
    value = contract.ENABLED_FEATURES.get('moe_kernel', 'nkilib_i')
    if value not in MOE_KERNELS:
        raise ValueError(f'moe_kernel must be one of {MOE_KERNELS}, not {value!r}')
    return value


def moe_nkilib_block_size():
    """Return the block size of the two nkilib moe_cte kernels (``moe_nkilib_block_size``).

    Example:

        >>> moe_nkilib_block_size()  # the default
        256
    """
    value = contract.ENABLED_FEATURES.get('moe_nkilib_block_size', 256)
    if value not in (128, 256, 512, 1024):
        raise ValueError(f'moe_nkilib_block_size must be 128, 256, 512 or 1024, not {value!r}')
    return value


def moe_nkilib_skip_weight():
    """Report whether the 'nkilib_b' kernel skips the weight loads of a repeated expert.

    Contract ``moe_nkilib_skip_weight``; it applies to moe_kernel 'nkilib_b' only.

    Example:

        >>> moe_nkilib_skip_weight()  # the default
        False
    """
    value = contract.ENABLED_FEATURES.get('moe_nkilib_skip_weight', False)
    if type(value) is not bool:
        raise ValueError(f'moe_nkilib_skip_weight must be a bool, not {value!r}')
    return value


def moe_nkilib_static_blocks():
    """Return the static block policy of the MXFP8 nkilib kernels (``moe_nkilib_static_blocks``).

    One of moe_mx_layout.STATIC_POLICIES; see moe_mx_layout.static_block_count.

    Example:

        >>> moe_nkilib_static_blocks()  # the default
        'lower'
    """
    from .moe_mx_layout import STATIC_POLICIES
    value = contract.ENABLED_FEATURES.get('moe_nkilib_static_blocks', 'lower')
    if value not in STATIC_POLICIES:
        raise ValueError(f'moe_nkilib_static_blocks must be one of {STATIC_POLICIES}, not {value!r}')
    return value


def _moe_flag(name, default):
    value = contract.ENABLED_FEATURES.get(name, default)
    if type(value) is not bool:
        raise ValueError(f'{name} must be a bool, not {value!r}')
    return value


def moe_nkilib_packed_scales():
    """Report whether the MXFP8 'nkilib_b' kernel takes packed scales (``moe_nkilib_packed_scales``).

    Example:

        >>> moe_nkilib_packed_scales()  # the default
        True
    """
    return _moe_flag('moe_nkilib_packed_scales', True)


def moe_mx_skip_weight():
    """Report whether the MXFP8 'nkilib_b' kernel skips the weight loads of a repeated expert.

    Contract ``moe_mx_skip_weight``, for both MXFP8 paths (in-kernel quantization and
    moe_mx_prequant); skip_token is always on.

    Example:

        >>> moe_mx_skip_weight()  # the default
        True
    """
    return _moe_flag('moe_mx_skip_weight', True)


def moe_mx_prequant():
    """Report whether MXFP8 'nkilib_b' layers pre-quantize their input in rmsnorm_mx_prefill.

    Contract ``moe_mx_prequant``; see moe_cte_mx.make_mx_prequant_moe.

    Example:

        >>> moe_mx_prequant()  # the default
        True
    """
    return _moe_flag('moe_mx_prequant', True)


def moe_nkilib_pad_intermediate():
    """Report whether the MXFP8 'nkilib_b' layout pads the intermediate to a multiple of 512.

    Contract ``moe_nkilib_pad_intermediate``.

    Example:

        >>> moe_nkilib_pad_intermediate()  # the default
        False
    """
    return _moe_flag('moe_nkilib_pad_intermediate', False)


def routed_geometry(tp_degree):
    """Return (local experts, local intermediate size) of one rank for a routed TP degree.

    Example:

        >>> routed_geometry(1), routed_geometry(8)
        ((16, 1280), (128, 160))
    """
    moe_tp_coordinates(0, tp_degree)
    return (contract.MOE_EXPERTS // contract.POLICY_WORKERS * tp_degree,
            contract.MOE_HIDDEN_DIM // tp_degree)


def _expert_route_lookup(physical, num_experts):
    tokens, top_k = physical.shape
    route_numbers = torch.arange(1, top_k + 1, device=physical.device, dtype=torch.int32)
    route_values = torch.where(physical >= 0, route_numbers.expand(tokens, -1), 0)
    return torch.zeros(tokens, num_experts, device=physical.device, dtype=torch.int32).scatter(1, physical.to(torch.int64).clamp_min(0), route_values)

def _local_expert_lookup(physical, num_experts, owned_expert_ids):
    return _expert_route_lookup(physical, num_experts).index_select(1, owned_expert_ids).contiguous()

def active_end_from_conditions(conditions):
    """Last nonzero pair's exclusive endpoint, not a sum of active blocks.

    Inputs are the original even-capacity, pair-synchronous conditions. Taking
    any within each pair is conservative even for an unpaired test input. All
    value-dependent work is tensor-only on the input device; empty tails/gaps
    are legal. An all-zero vector returns int32[1,1] zero on that same device.
    """
    if (conditions.ndim != 1 or conditions.dtype != torch.int32
            or conditions.shape[0] < 2 or conditions.shape[0] % 2):
        raise ValueError('Require a nonempty even-capacity int32 condition vector')
    paired = (conditions.reshape(-1, 2) != 0).any(dim=1)
    endpoints = torch.arange(1, conditions.shape[0] // 2 + 1,
                             dtype=torch.int32, device=conditions.device) * 2
    return torch.where(paired, endpoints, torch.zeros_like(endpoints)).amax().reshape(1, 1)

def mappable_tokens(tokens):
    """Report whether the routing mapper accepts a chunk of ``tokens`` rows.

    The mapper accepts a power of two from 128 to 8192, or a multiple of 2048 up to 8192.

    Example:

        >>> mappable_tokens(6144), mappable_tokens(5945)
        (True, False)
    """
    return (type(tokens) is int and 128 <= tokens <= 8192
            and (tokens & (tokens - 1) == 0 or tokens % 2048 == 0))


def build_route_plan(lookup, top_k, mapper, block_size=128):
    """Execute the original mapper and unchanged public postprocessing.

    This injectable mapper makes CPU tests execute the actual public mapping
    source with SDK mocks. Production calls the original public mapper. The
    lookup has 16 (EP8), 32, 64 or 128 local experts.
    """
    tokens, local_experts = lookup.shape
    if (lookup.dtype != torch.int32 or local_experts not in (16, 32, 64, 128) or top_k != 8
            or not mappable_tokens(tokens) or block_size not in (128, 256, 512, 1024)):
        raise ValueError('Require 128..8192 mappable tokens, 16/32/64/128 local experts, top8 and block 128..1024')
    _, indices, block_experts, conditions = mapper(lookup.float(), local_experts,
        top_k, block_size, moe_group=None, tp_degree=1)
    blocks = min(tokens * top_k, (tokens * top_k - (local_experts - 1) + block_size - 1) // block_size
                 + local_experts - 1)
    indices, block_experts, conditions = indices[:blocks * block_size], block_experts[:blocks], conditions[:blocks]
    if blocks % 2:
        indices = torch.cat((indices, torch.full((block_size,), -1, device=lookup.device, dtype=indices.dtype)))
        block_experts = torch.cat((block_experts, torch.zeros(1, device=lookup.device, dtype=block_experts.dtype)))
        conditions = torch.cat((conditions, torch.zeros(1, device=lookup.device, dtype=conditions.dtype)))
    conditions = conditions.reshape(-1, 2).amax(dim=1, keepdim=True).expand(-1, 2).reshape(-1)
    selected = lookup.reshape(-1).index_select(0, indices.to(torch.int64).clamp_min(0)
        * local_experts + block_experts.to(torch.int64).repeat_interleave(block_size))
    route_ids = torch.where(indices >= 0, indices * top_k + selected - 1, -1).to(torch.int32)
    return indices, route_ids, block_experts, conditions, active_end_from_conditions(conditions)

def dispatch_ends(conditions, active_end, *, guard_only=False):
    if (type(guard_only) is not bool or conditions.ndim != 1 or conditions.dtype != torch.int32
            or conditions.shape[0] < 2 or conditions.shape[0] % 2
            or active_end.shape != (1, 1) or active_end.dtype != torch.int32
            or active_end.device != conditions.device):
        raise ValueError('Require even int32 conditions, matching int32[1,1] endpoint and boolean mode')
    zero = torch.zeros_like(active_end)
    if guard_only:
        return torch.cat((zero, active_end), dim=1)
    prefix = (torch.arange(conditions.shape[0], device=conditions.device, dtype=torch.int32)
              < active_end.reshape(())).to(torch.int32)
    # Exact canonical ones-prefix/zeros-tail predicate, not merely nonzero.
    # Gaps and nonbinary conditions retain the original guarded-loop behavior.
    dense = (conditions == prefix).all().reshape(1, 1)
    return torch.cat((torch.where(dense, active_end, zero),
                      torch.where(dense, zero, active_end)), dim=1)

def make_runway_partials(num_experts=128, *, guard_only=False, tp_degree=1, kernel=None, mapper=None):
    """Return the routed-partials region of the runway kernel for a routed TP degree.

    ``kernel`` and ``mapper`` are injectable for CPU tests, like the mapper of
    ``build_route_plan``: ``kernel`` stands in for ``wrap_nki(sparse_ep_dense_dispatch)``
    (the region calls ``kernel[2](**inputs)``), and ``mapper`` for
    ``routing.build_blockwise_mapping``. Production passes neither, and then the inputs
    must be on a Neuron device.

    Example:

        >>> partials = torch.compile(make_runway_partials(tp_degree=2), backend='neuron')
    """
    if num_experts != contract.MOE_EXPERTS or type(guard_only) is not bool:
        raise ValueError('Require128 experts and boolean guarded-workspace mode')
    local_experts, hidden = routed_geometry(tp_degree)
    from praxis.aws_trainium.model.neuron.sparse_moe import _padded_sparse_tokens
    device_type = None
    if kernel is None:
        from torch_neuronx import wrap_nki
        from .kernels.sparse_moe_ep_accumulate_nki import sparse_ep_dense_dispatch
        kernel, device_type = wrap_nki(sparse_ep_dense_dispatch), 'neuron'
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
            raise ValueError('Require unchanged native BF16 EP8 (or EP x TP) geometry')
        if (owned_expert_ids is None or owned_expert_ids.shape != (local_experts,)
                or owned_expert_ids.dtype != torch.int64 or owned_expert_ids.device != flat.device):
            raise ValueError('Require validated device-local physical expert ownership')
        lookup = _local_expert_lookup(physical, num_experts, owned_expert_ids)
        padded = _padded_sparse_tokens(tokens)
        if padded != tokens:
            flat = torch.cat((flat, torch.zeros(padded - tokens, channels, device=flat.device, dtype=flat.dtype)))
            lookup = torch.cat((lookup, torch.zeros(padded - tokens, local_experts, device=flat.device, dtype=torch.int32)))
            gates = torch.cat((gates, torch.zeros(padded - tokens, 8, device=gates.device, dtype=gates.dtype)))
        indices, routes, experts, conditions, endpoint = build_route_plan(lookup, 8, build_blockwise_mapping)
        ends = dispatch_ends(conditions, endpoint, guard_only=guard_only)
        partials = compute[2](values=flat, indices=indices, route_ids=routes,
            block_experts=experts, conditions=conditions,
            gate_up=gate_up.reshape(local_experts, channels, 2, hidden), down=down, gates=gates,
            dispatch_ends=ends)
        return partials.sum(dim=0)[:tokens]
    return native

def shard_shared_weights(gate_up, down, rank):
    if type(rank) is not int or rank not in range(contract.POLICY_WORKERS):
        raise ValueError('Require shared-hidden TP rank in range(POLICY_WORKERS)')
    if (gate_up.ndim != 2 or down.ndim != 2 or gate_up.device != down.device
            or gate_up.device.type == 'meta' or gate_up.dtype != torch.bfloat16
            or down.dtype != torch.bfloat16):
        raise ValueError('Require loaded matching BF16 shared matrices')
    hidden, channels = down.shape
    n = contract.POLICY_WORKERS
    if hidden < n or hidden % n or channels < 1 or gate_up.shape != (channels, 2 * hidden):
        raise ValueError('Require packed gate/up with TP-divisible hidden geometry')
    start, stop = rank * (hidden // n), (rank + 1) * (hidden // n)
    # Keep checkpoint parameters intact; both local BF16 matrices own storage.
    # Slice on host: device slicing compiles one copy program per layout.
    host_gu, host_down = gate_up.detach().cpu(), down.detach().cpu()
    local_gu = torch.cat((host_gu[:, start:stop], host_gu[:, hidden + start:hidden + stop]), -1).contiguous()
    local_down = host_down[start:stop].clone(memory_format=torch.contiguous_format)
    return local_gu.to(gate_up.device), local_down.to(down.device)

def local_shared_bf16(flat,gate_up,down):
    gate,up=(flat @ gate_up).chunk(2,dim=-1)
    intermediate=F.silu(gate)*up
    return intermediate @ down

def make_finish(module,gate_up,down):
    # reduce=False (sequence parallelism) returns the BF16 partial of the chunk; the layer
    # reduce-scatters once, after the chunks are joined.
    def finish(flat,gates,partials,reduce=True):
        value=local_shared_bf16(flat,gate_up,down)
        # Preserve qualified routed scaling/addition and one merged BF16 SUM: the
        # FP32 combined partial is all-reduced in BF16 on the TP group, like every
        # other row-parallel exit.
        combined=partials*module.routed_scaling_factor+value.float()
        if not reduce:
            return combined.to(torch.bfloat16)
        return row_parallel_finish(combined, None, flat.dtype)
    return finish

def make_prequant_finish(gate_up, down):
    """The finish of the pre-quantized MXFP8 path: the routed partial already carries the routed scale.

    ``reduce=False`` returns the BF16 partial, like make_finish.
    """
    def finish(normed, partials, reduce=True):
        combined = partials.float() + local_shared_bf16(normed, gate_up, down).float()
        if not reduce:
            return combined.to(torch.bfloat16)
        return row_parallel_finish(combined, None, normed.dtype)
    return finish

def reject_prepared_reload(*args):
    raise RuntimeError('Prepared shared-hidden caches require a fresh module')

class NeuronExpertParallelMoE(NeuronMoE):

    def __init__(self, *, tp_rank, device=None, dtype=None, routed_format='bf16'):
        if type(tp_rank) is not int or tp_rank not in range(contract.POLICY_WORKERS):
            raise ValueError('Require EP8 and rank0..7')
        if routed_format not in ROUTED_FORMATS:
            raise ValueError(f'routed_format must be one of {ROUTED_FORMATS}, not {routed_format!r}')
        super().__init__(device=device, dtype=dtype)
        self.tp_degree, self.tp_rank = (contract.POLICY_WORKERS, tp_rank)
        # moe_tp_degree 1 is EP8. Above 1, an expert group of moe_tp_degree ranks holds
        # 16 * moe_tp_degree experts, and this rank holds its intermediate shard of each.
        self.moe_tp_degree, self.moe_kernel = moe_tp_degree(), moe_kernel(routed_format)
        self.routed_format = routed_format
        self.local_experts, hidden = routed_geometry(self.moe_tp_degree)
        self.routed = _RoutedExperts(self.local_experts, self.c_in, hidden, device=device, dtype=dtype,
                                     mxfp8=routed_format == 'mxfp8')
        self._owned_expert_id_values = None
        self._group_expert_id_values = None
        self._compiled_prequant = None
        self._compiled_prequant_finish = None
        self.register_buffer('_owned_expert_ids', None, persistent=False)
        self.requires_grad_(False)
        self.eval()

    def configure_expert_ownership(self, owned_expert_ids):
        if self._compiled_sparse_partials is not None:
            raise RuntimeError('Configure expert ownership before compiling')
        ids = validate_owned_expert_ids(owned_expert_ids, num_experts=self.num_routed, local_experts=self.local_experts)
        self._owned_expert_id_values = ids
        return self

    def configure_expert_placement(self, group_expert_ids):
        """Set the experts of every expert group, in local row order (ExpertOwnershipPlan.group_ids_for).

        The pre-quantized MXFP8 router computes the gates of all experts, in placement order.
        """
        if self._compiled_sparse_partials is not None:
            raise RuntimeError('Configure expert placement before compiling')
        rows = tuple(validate_owned_expert_ids(list(ids), num_experts=self.num_routed,
                                               local_experts=self.local_experts) for ids in group_expert_ids)
        if (len(rows) != contract.POLICY_WORKERS // self.moe_tp_degree
                or sorted(e for ids in rows for e in ids) != list(range(self.num_routed))):
            raise ValueError('The placement must give every expert group its experts, each expert once')
        group, _ = moe_tp_coordinates(self.tp_rank, self.moe_tp_degree)
        if self._owned_expert_id_values is not None and rows[group] != self._owned_expert_id_values:
            raise ValueError("The placement disagrees with this rank's expert ownership")
        self._group_expert_id_values = rows
        return self

    @property
    def fuses_input_norm(self):
        """True when forward_fused_norm runs the block's MoE input norm in the MXFP8 kernels."""
        return self._compiled_prequant is not None

    def forward_fused_norm(self, x, norm, scale, sp_len=None):
        """Return ``self(norm(x) * scale)``, with the RMSNorm, the router and the MX quantization
        of the input in nkilib rmsnorm_mx_prefill (moe_cte_mx.make_mx_prequant_moe).

        ``norm`` is the block's FP32 RMSNorm (core.RMSNorm, weight stored as gamma - 1) and
        ``scale`` its block scale, folded into gamma.

        With ``sp_len`` (encoder sequence parallelism), x is this rank's token shard of the
        block input, and so is the result. The layer gathers the real rows of x (the norm is
        in the kernel, so it gathers before the norm), runs on them as under TP, and
        reduce-scatters the joined BF16 partial.
        """
        if self.training or x.shape[-1] != self.c_in or x.dtype != self.shared.gate_up.dtype:
            raise ValueError('Require matching inference-only expert activations')
        if self._compiled_prequant is None:
            raise RuntimeError('Compile the pre-quantized MXFP8 experts before inference')
        if tuple(norm.normalized_shape) != (self.c_in,) or norm.cast_input_dtype != torch.float32:
            raise ValueError('Require the FP32 RMSNorm of the block input')
        gamma = ((1 + norm.weight.float()) * scale.float()).reshape(1, self.c_in)
        shard, reduce = x, sp_len is None
        if not reduce:
            x = sp_gather(x, sp_len)
        flat = x.reshape(-1, self.c_in)
        if flat.shape[0] == 0:
            return x.clone()
        from .text_padding import routing_row_mask
        row_mask = routing_row_mask(self, flat.shape[0])
        chunk_size = min(self._expert_token_chunk_size, self._adaptive_chunk_tokens(flat.shape[0]))
        outputs = []
        for start in range(0, flat.shape[0], chunk_size):
            # The region takes the valid rows; chunk_size, a Python int, sets the route mapper's
            # token count. Both are constants of the traced graph, as valid_tokens is in
            # _call_sparse_partials, so each token count of a call site is one graph.
            mask_kwargs = {} if row_mask is None else dict(row_mask=row_mask[start:start + chunk_size])
            partials, normed, _ = self._compiled_prequant(
                flat[start:start + chunk_size], gamma, self._mx_router_weights, self._mx_router_bias,
                self._mx_gate_up, self._mx_gate_up_scale, self._mx_down, self._mx_down_scale, self._mx_ep_rank,
                chunk_size, float(norm.eps), **mask_kwargs)
            finished = self._compiled_prequant_finish(normed, partials, reduce)
            if row_mask is not None:
                # A skipped native route need not initialize its ignored
                # output row. Keep the dummy residual stream finite as well
                # as excluding it from keys and routed-expert dispatch.
                finished = torch.where(row_mask[start:start + chunk_size, None], finished, 0)
            outputs.append(finished)
        output = torch.cat(outputs, dim=0).reshape(x.shape)
        return output if reduce else row_parallel_finish(output, None, shard.dtype, sp_len=sp_len)

    def _install_mx_router(self, group):
        """Install the router of rmsnorm_mx_prefill (moe_mx_layout.router_layout) and the expert group."""
        from .moe_mx_layout import placement_order, router_layout
        device = self.router.weight.device
        order = placement_order(self.log2phys, self._group_expert_id_values)
        weights, bias = router_layout(self.router.weight, self.expert_bias, order)
        self.register_buffer('_mx_router_weights', weights.to(device), persistent=False)
        self.register_buffer('_mx_router_bias', bias.to(device), persistent=False)
        self.register_buffer('_mx_ep_rank', torch.full((1, 1), group, dtype=torch.int32).to(device),
                             persistent=False)

    def compile_sparse_experts(self, compile_fn, *, partials_fn=None, token_chunk_size=contract.EXPERT_TOKEN_CHUNK_SIZE, adaptive_chunks=True, dynamic_blocks=True, suppress_padding_routes=True, local_accumulation=True):
        if self._compiled_sparse_partials is not None:
            raise RuntimeError('Compile prepared experts only once on a fresh module')
        if partials_fn is not None or not (adaptive_chunks is True and dynamic_blocks is True and (suppress_padding_routes is True) and (local_accumulation is True)) or self._owned_expert_id_values is None:
            raise ValueError('Require native accumulation and explicit expert placement')
        if (not callable(compile_fn) or token_chunk_size != contract.EXPERT_TOKEN_CHUNK_SIZE
                or self.routed.gate_up_weight.device.type == 'meta'):
            raise ValueError('Require loaded experts and adaptive8192-token chunks')
        owned_ids = torch.tensor(self._owned_expert_id_values, dtype=torch.int64, device='cpu').to(self.routed.gate_up_weight.device)
        gate_up, down = shard_shared_weights(self.shared.gate_up, self.shared.down, self.tp_rank)
        # Stage the final three graph boundaries directly; no obsolete graphs or
        # FP32 shared-down copy are constructed before replacing them.
        start = compile_fn(self._start_sparse_regions)
        if self.routed_format == 'mxfp8':
            from .moe_cte_mx import make_mx_partials
            native = make_mx_partials(self.moe_kernel, num_experts=self.num_routed, tp_degree=self.moe_tp_degree,
                                      block_size=moe_nkilib_block_size(), skip_weight=moe_mx_skip_weight(),
                                      static_blocks=moe_nkilib_static_blocks(),
                                      packed_scales=moe_nkilib_packed_scales(),
                                      pad_intermediate=moe_nkilib_pad_intermediate())
            self._install_mx_kernel_layout(native.config)
            partials = compile_fn(native)
            if self.moe_kernel == 'nkilib_b' and moe_mx_prequant():
                # The pre-quantized path takes the same kernel-layout experts. forward() keeps the
                # in-kernel quantization; TransformerBlock.ffn_branch calls forward_fused_norm.
                from .moe_cte_mx import make_mx_prequant_moe
                if self._group_expert_id_values is None:
                    raise ValueError("The pre-quantized MXFP8 path needs every expert group's placement")
                group, _ = moe_tp_coordinates(self.tp_rank, self.moe_tp_degree)
                config = {key: native.config[key] for key in ('block_size', 'skip_weight', 'static_blocks',
                                                              'packed_scales', 'pad_intermediate')}
                self._install_mx_router(group)
                self._compiled_prequant = compile_fn(make_mx_prequant_moe(
                    group=group, num_experts=self.num_routed, tp_degree=self.moe_tp_degree,
                    routed_scale=self.routed_scaling_factor, **config))
                self._compiled_prequant_finish = compile_fn(make_prequant_finish(gate_up, down))
        elif self.moe_kernel in ('nkilib_b', 'nkilib_i'):
            from .moe_cte_partials import make_nkilib_partials
            partials = compile_fn(make_nkilib_partials(self.moe_kernel, num_experts=self.num_routed,
                                                       tp_degree=self.moe_tp_degree, block_size=moe_nkilib_block_size(),
                                                       skip_weight=moe_nkilib_skip_weight()))
        else:
            partials = compile_fn(make_runway_partials(num_experts=self.num_routed, tp_degree=self.moe_tp_degree))
        finish = compile_fn(make_finish(self, gate_up, down))
        self._owned_expert_ids = owned_ids
        self.register_buffer('_shared_hidden_gu', gate_up, persistent=False)
        self.register_buffer('_shared_hidden_down_bf16', down, persistent=False)
        self.register_load_state_dict_pre_hook(reject_prepared_reload)
        self.shared.register_load_state_dict_pre_hook(reject_prepared_reload)
        self._compiled_expert_start = start
        self._compiled_sparse_partials = partials
        self._compiled_expert_finish = finish
        self._expert_token_chunk_size = token_chunk_size
        self._adaptive_expert_chunks = True
        return self

    def _install_mx_kernel_layout(self, config):
        """Rewrite the loaded MXFP8 experts into the kernel's HBM layout, once.

        The layout is built on the host, like shard_shared_weights. Then the checkpoint-layout
        buffers are released: nothing reads them again, and a prepared module rejects
        state_dict reloads.
        """
        from .moe_mx_layout import kernel_intermediate, kernel_layout
        routed, device = self.routed, self.routed.gate_up_weight.device
        hidden = routed.down_weight.shape[1]
        size = kernel_intermediate(hidden, config['moe_kernel'], config['pad_intermediate'])
        tensors = kernel_layout(routed.gate_up_weight, routed.gate_up_weight_scale, routed.down_weight,
                                routed.down_weight_scale, hidden=hidden, size=size,
                                packed=config['packed_scales'] and config['moe_kernel'] == 'nkilib_b')
        for name, tensor in zip(('_mx_gate_up', '_mx_gate_up_scale', '_mx_down', '_mx_down_scale'), tensors):
            self.register_buffer(name, tensor.to(device), persistent=False)
        for name in ('gate_up_weight', 'gate_up_weight_scale', 'down_weight', 'down_weight_scale'):
            setattr(routed, name, torch.empty(0, dtype=torch.uint8, device=device))

    def _adaptive_chunk_tokens(self, rows):
        # With moe_tp_degree above 1 or the nkilib kernel, a chunk of more than 2048 rows pads
        # to a multiple of 2048, not to a power of two (5945 -> 6144, not 8192). The mapper
        # accepts both, and the nkilib kernel runs fewer worst-case blocks.
        if (self.moe_tp_degree == 1 and self.moe_kernel == 'runway') or rows <= 2048:  # 'nkilib_i' too
            return super()._adaptive_chunk_tokens(rows)
        return -(-rows // 2048) * 2048

    def _start_sparse_regions(self, flat, valid_tokens=None, row_mask=None):
        physical, gates = super()._start_sparse_regions(flat)
        if valid_tokens is not None:
            valid_rows = torch.arange(flat.shape[0], device=flat.device) < valid_tokens
            physical = torch.where(valid_rows.unsqueeze(-1), physical, -1)
        if row_mask is not None:
            physical = torch.where(row_mask.unsqueeze(-1), physical, -1)
            gates = torch.where(row_mask.unsqueeze(-1), gates, 0)
        return (physical, gates)

    def _run_padded_expert_regions(self, flat, valid_tokens, reduce=True, row_mask=None):
        if type(valid_tokens) is not int or not 0 <= valid_tokens <= flat.shape[0]:
            raise ValueError('valid_tokens must be an integer within the padded token shape')
        if flat.shape[0] == 0:
            return flat.clone()
        # A Python int: a host-to-device tensor has no lowering inside the model graph.
        physical, gates = (self._compiled_expert_start(flat, valid_tokens) if row_mask is None
                           else self._compiled_expert_start(flat, valid_tokens, row_mask))
        partials = self._call_sparse_partials(flat, physical, gates, valid_tokens)
        result = self._compiled_expert_finish(flat, gates, partials, reduce)
        return result if row_mask is None else torch.where(row_mask[:, None], result, 0)

    def _call_sparse_partials(self, flat, physical, gates, valid_tokens=None):
        if self.routed_format == 'mxfp8':
            # valid_tokens sets the static block count of the kernel. It is a constant of the
            # traced graph, like the chunk shape, so it adds no graph.
            return self._compiled_sparse_partials(flat, physical, gates, self._mx_gate_up, self._mx_gate_up_scale,
                                                  self._mx_down, self._mx_down_scale, self._owned_expert_ids,
                                                  valid_tokens)
        return self._compiled_sparse_partials(flat, physical, gates, self.routed.gate_up_weight, self.routed.down_weight, self._owned_expert_ids)

    def forward(self, x, sp_len=None):
        if self.training or x.shape[-1] != self.c_in or x.dtype != self.shared.gate_up.dtype:
            raise ValueError('Require matching inference-only expert activations')
        if self._compiled_sparse_partials is None:
            raise RuntimeError('Compile native expert regions before inference')
        from .text_padding import routing_row_mask
        if sp_len is None:
            flat = x.reshape(-1, self.c_in)
            return self._run_chunked_expert_regions(
                flat, row_mask=routing_row_mask(self, flat.shape[0])).reshape(x.shape)
        # Sequence parallel: x is this rank's token shard. Gather the real rows, so the routing,
        # the chunks and the block counts are those of TP, then reduce-scatter the joined
        # BF16 partial. The last chunk is zero-padded already, so it keeps the shard layout's
        # pad rows, and row_parallel_finish does not pad it again.
        full = sp_gather(x, sp_len)
        padded_sp_len = get_sp_padded_len(sp_len)
        flat = full.reshape(-1, self.c_in)
        partial = self._run_chunked_expert_regions(flat, reduce=False, num_output_rows=padded_sp_len,
                                                  row_mask=routing_row_mask(self, flat.shape[0]))
        return row_parallel_finish(partial.reshape(1, padded_sp_len, self.c_in), None, x.dtype, sp_len=sp_len)
