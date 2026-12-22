"""Opt-in layer-distributed action K/V prototype; original expert stays intact.

Rank r prepares cross block 2*r, then one BF16 all-gather publishes every
layer's K/V in [rank, K_or_V, batch, head, row, dim] order. Packing and gathering
share a compiled region. The query graph indexes that one buffer internally;
no eager per-layer native slicing occurs between graph calls.
"""
import torch
import torch.distributed as dist
from torch.nn import functional as F

from praxis.aws_trainium.model import contract
from praxis.aws_trainium.model.architecture.action_expert import rms_norm
from praxis.aws_trainium.model.neuron.attention import masked_attention
from praxis.aws_trainium.model.neuron.parallel_runtime import get_tp_group
from .action_expert import ChunkPolicyActionExpert


def prepare_owned_pair(expert, *, cross_index, trunk_feature, global_tokens,
                       projection_cache):
    """Original projection/cast sequence for one full cross-attention layer."""
    text = projection_cache.project_text(expert, expert.mask_global_tokens(global_tokens))
    feat = projection_cache.project_tap(expert, 0, trunk_feature)
    source = torch.cat((text.to(feat.dtype), feat), dim=1)
    block = expert.blocks[2 * cross_index]
    b, rows, _ = source.shape
    key, value = block.to_kv(source).chunk(2, dim=-1)
    key = key.reshape(b, rows, block.num_heads, block.head_dim).transpose(1, 2)
    value = value.reshape(b, rows, block.num_heads, block.head_dim).transpose(1, 2)
    key = rms_norm(block.apply_rope(key, key, expert._key_rope)[1])
    # Both outputs already have the original BF16 dtype. Do not add casts.
    return torch.stack((key, value), dim=0).contiguous()


def gather_owned_pair(packed, *, world_size):
    """One BF16 collective; rank is the outermost gathered dimension."""
    if packed.ndim != 5 or packed.shape[0] != 2 or packed.dtype != torch.bfloat16:
        raise ValueError('Require a BF16 [2,B,H,S,D] owned pair')
    # Use the same two-dimensional collective ABI as the existing SP gather.
    # One flat record belongs to each rank; reshape only inside compiled code.
    output = torch.empty((world_size, packed.numel()),
                         dtype=packed.dtype, device=packed.device)
    dist.all_gather_into_tensor(output, packed.contiguous().reshape(1, -1),
                               group=get_tp_group().device_group)
    return output.reshape(world_size, *packed.shape)


def prepare_reference_context(expert, *, trunk_features, global_tokens,
                              projection_cache):
    """Independent copy of the original all-layer context arithmetic.

    This intentionally does not invoke prepare_owned_pair. The original
    eight-tap cache and original block iteration provide the proof reference.
    It is a separate compiled graph, not the timed candidate producer.
    """
    expert._validate_taps(trunk_features, global_tokens)
    text = projection_cache.project_text(expert, expert.mask_global_tokens(global_tokens))
    contexts = []
    cross_index = 0
    for block in expert.blocks:
        if not block.is_cross:
            continue
        feat = projection_cache.project_tap(expert, cross_index,
                                            trunk_features[cross_index])
        cross_index += 1
        source = torch.cat((text.to(feat.dtype), feat), dim=1)
        b, rows, _ = source.shape
        key, value = block.to_kv(source).chunk(2, dim=-1)
        key = key.reshape(b, rows, block.num_heads, block.head_dim).transpose(1, 2)
        value = value.reshape(b, rows, block.num_heads, block.head_dim).transpose(1, 2)
        key = rms_norm(block.apply_rope(key, key, expert._key_rope)[1])
        contexts.append(torch.stack((key, value), dim=0))
    return torch.stack(contexts, dim=0).contiguous()


def predict_gathered(expert, *, actions, proprio, time, context):
    """Original full-head queries, row-max attention, self blocks and MLPs."""
    x, adaln = expert._embed_queries(actions, proprio, time)
    layout = expert._layout
    cross_index = 0
    for block in expert.blocks:
        if block.is_cross:
            b, n, _ = x.shape
            h = block.adaln_attn(x, adaln)
            query = block.to_q(h)
            query = query.reshape(b, n, block.num_heads, block.head_dim).transpose(1, 2)
            query = block.apply_rope(query, query, expert._query_rope)[0]
            # Selection remains INSIDE this compiled consumer graph.
            key, value = context[cross_index, 0], context[cross_index, 1]
            cross_index += 1
            attn = masked_attention(rms_norm(query), key, value,
                                    expert.cross_attention_mask()[None, None])
            x = x + block.to_out(attn.transpose(1, 2).reshape(b, n, -1))
            first, second = block.mlp_in(block.adaln_mlp(x, adaln)).chunk(2, dim=-1)
            x = x + block.mlp_out(F.gelu(first, approximate='tanh') * second)
        else:
            x = block(x, adaln, kv_source=None, mask=expert._self_mask,
                      q_cache=expert._query_rope, k_cache=expert._query_rope)
    return expert.head[expert.head_key](expert.norm_out(x[:, -layout.action_tokens:]))


def _stamp(value):
    try:
        version = value._version
    except RuntimeError:
        version = None  # Some native/inference outputs have no version counter.
    return id(value), version, tuple(value.shape), value.dtype, value.device


class DistributedActionContext:
    """Own compiled prototype regions without replacing original velocity.

    Opening a request cache validates the frozen parameters, buffers and model
    structure once. They remain immutable for that request; per-step entry
    points check lifecycle, process-group and cache ownership without walking
    the weights again. finish() consumes the original prepared-plan lease
    with its actual late proprio and original FP32 Euler update.
    """
    def __init__(self, expert, *, rank, backend='neuron'):
        world_size = contract.POLICY_WORKERS
        if (not isinstance(expert, ChunkPolicyActionExpert) or expert.training
                or expert._layout is None or expert._layout.target_chunk is None
                or type(world_size) is not int or world_size < 1
                or expert.num_cross_layers != world_size
                or type(rank) is not int or rank not in range(world_size)):
            raise ValueError('Require a prepared policy expert with one cross layer per policy worker')
        if not (callable(backend) or isinstance(backend, str) and backend):
            raise ValueError('An explicit torch.compile backend is required')
        parameters = dict(expert.named_parameters())
        if any(p.requires_grad or p.dtype != torch.bfloat16 or p.device.type == 'meta'
               for p in parameters.values()):
            raise ValueError('Require frozen loaded BF16 expert parameters')
        if any(block.is_cross != (i % 2 == 0)
               for i, block in enumerate(expert.blocks)):
            raise ValueError('Require the original alternating cross/self layer order')
        first = expert.blocks[0]
        if any((block.num_heads, block.head_dim) != (first.num_heads, first.head_dim)
               for block in expert.blocks):
            raise ValueError('Uniform original head geometry is required')
        if len({p.device for p in parameters.values()}) != 1:
            raise ValueError('Expert weights must share one device')
        self.expert, self.rank, self.world_size = expert, rank, world_size
        self._layout, self._device = expert._layout, first.to_kv.weight.device
        self._architecture = self._architecture_stamp()
        self._weights = {name: _stamp(p) for name, p in parameters.items()}
        self._buffers = {name: _stamp(p) for name, p in expert.named_buffers()}
        self.closed = False
        self._cache = self._reference_cache = None
        self._last_context = self._last_context_stamp = None
        self._runtime_rank_verified = backend == 'neuron'
        self._runtime_group = None
        self._runtime_ranks = None
        if self._runtime_rank_verified:
            group = get_tp_group()
            if (len(group.ranks) != world_size or group.rank not in group.ranks
                    or group.ranks.index(group.rank) != rank):
                raise ValueError('Owned cross-layer rank differs from actual TP group rank')
            self._runtime_group, self._runtime_ranks = group, tuple(group.ranks)

        def owned(*, trunk_feature, global_tokens, projection_cache):
            return prepare_owned_pair(expert, cross_index=rank,
                trunk_feature=trunk_feature, global_tokens=global_tokens,
                projection_cache=projection_cache)

        def prepare(*, trunk_feature, global_tokens, projection_cache):
            return gather_owned_pair(prepare_owned_pair(expert, cross_index=rank,
                trunk_feature=trunk_feature, global_tokens=global_tokens,
                projection_cache=projection_cache), world_size=world_size)

        def gather(packed):
            return gather_owned_pair(packed, world_size=world_size)

        def reference(*, trunk_features, global_tokens, projection_cache):
            return prepare_reference_context(expert, trunk_features=trunk_features,
                global_tokens=global_tokens, projection_cache=projection_cache)

        def proof(*, trunk_feature, global_tokens, projection_cache):
            packed = prepare_owned_pair(expert, cross_index=rank,
                trunk_feature=trunk_feature, global_tokens=global_tokens,
                projection_cache=projection_cache)
            return packed, gather_owned_pair(packed, world_size=world_size)

        def predict(*, actions, proprio, time, context):
            return predict_gathered(expert, actions=actions, proprio=proprio,
                                     time=time, context=context)

        options = dict(backend=backend, fullgraph=True, dynamic=False)
        self._compiled_owned = torch.compile(owned, **options)
        self._compiled_prepare = torch.compile(prepare, **options)
        self._compiled_gather = torch.compile(gather, **options)
        self._compiled_reference = torch.compile(reference, **options)
        self._compiled_proof = torch.compile(proof, **options)
        self._compiled_predict = torch.compile(predict, **options)

    def _validate_lifecycle(self):
        if self.closed or self.expert._layout is not self._layout or self.expert.training:
            raise RuntimeError('Distributed action owner is closed or layout/training state changed')
        if self._runtime_rank_verified:
            group = get_tp_group()
            if (group is not self._runtime_group or tuple(group.ranks) != self._runtime_ranks
                    or group.rank not in group.ranks or group.ranks.index(group.rank) != self.rank):
                raise RuntimeError('Bound policy process group or owned cross-layer rank changed')

    def validate_loaded_weights(self):
        """Validate immutable execution state at a request boundary."""
        self._validate_lifecycle()
        if (contract.POLICY_WORKERS != self.world_size
                or self._architecture_stamp() != self._architecture):
            raise RuntimeError('Distributed action architecture or policy worker count changed')
        actual = {name: _stamp(p) for name, p in self.expert.named_parameters()}
        buffers = {name: _stamp(p) for name, p in self.expert.named_buffers()}
        if (actual != self._weights or buffers != self._buffers
                or any(p.requires_grad for p in self.expert.parameters())):
            raise RuntimeError('Loaded action weights or layout buffers changed')

    def _architecture_stamp(self):
        expert = self.expert
        dimensions = tuple(getattr(expert, key) for key in (
            'dim', 'trunk_dim', 'num_cross_layers', 'num_future_per_chunk',
            'action_patch_dim', 'proprio_patch_dim', 'head_dim', 'max_chunks',
            'head_key'))
        blocks = tuple((id(block), block.is_cross, block.num_heads, block.head_dim)
                       for block in expert.blocks)
        return dimensions, blocks, expert.action_encoder.head_key

    def _local_shape(self, batch_size):
        layout, block = self._layout, self.expert.blocks[2 * self.rank]
        return [2, batch_size, block.num_heads,
                layout.num_global_tokens + layout.frame_tokens, block.head_dim]

    def new_projection_cache(self):
        self.validate_loaded_weights()
        if self._cache is not None and self._cache.phase != -1:
            raise RuntimeError('Close or consume the outstanding owned projection cache')
        cache = self.expert.new_projection_cache()
        cache.tap_count = 1  # Keep the original class, arithmetic and phase lifecycle.
        self._cache = cache
        self._last_context = self._last_context_stamp = None
        return cache

    def new_reference_cache(self):
        self.validate_loaded_weights()
        if self._reference_cache is not None and self._reference_cache.phase != -1:
            raise RuntimeError('Close or consume the outstanding reference projection cache')
        self._reference_cache = self.expert.new_projection_cache()
        return self._reference_cache

    def _validate_inputs(self, trunk_features, global_tokens, cache, *, reference=False):
        self._validate_lifecycle()
        expected = self._reference_cache if reference else self._cache
        count = self.world_size if reference else 1
        layout = self._layout
        if (cache is None or cache is not expected or cache.phase not in (1, 2)
                or cache.tap_count != count
                or cache.prefix_rows != layout.num_clean_frames * layout.tokens_per_frame
                or cache.target_rows != layout.action_tokens * layout.tokens_per_frame
                or getattr(cache, '_next', None) != 0
                or getattr(cache, '_text_done', None) is not False):
            raise RuntimeError('Require this owner\'s fresh active cache step and unchanged geometry')
        self.expert._validate_taps(trunk_features, global_tokens)
        if any(value.dtype != torch.bfloat16 or value.device != self._device
               for value in (*trunk_features, global_tokens)):
            raise ValueError('Context inputs must be BF16 on the loaded expert device')

    def prepare_owned(self, *, trunk_features, global_tokens, projection_cache):
        self._validate_inputs(trunk_features, global_tokens, projection_cache)
        return self._compiled_owned(trunk_feature=trunk_features[self.rank],
            global_tokens=global_tokens, projection_cache=projection_cache)

    def prepare(self, *, trunk_features, global_tokens, projection_cache):
        self._validate_inputs(trunk_features, global_tokens, projection_cache)
        context = self._compiled_prepare(trunk_feature=trunk_features[self.rank],
            global_tokens=global_tokens, projection_cache=projection_cache)
        self._last_context, self._last_context_stamp = context, _stamp(context)
        return context

    def prepare_proof(self, *, trunk_features, global_tokens, projection_cache):
        """Diagnostic graph: return the actual collective input, then output.

        Never use this extra-output graph for the headline timing. Compare
        its gathered result to timed prepare with an identical fresh cache.
        """
        self._validate_inputs(trunk_features, global_tokens, projection_cache)
        packed, context = self._compiled_proof(trunk_feature=trunk_features[self.rank],
            global_tokens=global_tokens, projection_cache=projection_cache)
        self._last_context, self._last_context_stamp = context, _stamp(context)
        return packed, context

    def gather(self, packed):
        """Standalone collective/layout proof; production prepare combines this."""
        self._validate_lifecycle()
        if packed.device != self._device:
            raise ValueError('Owned pair is on the wrong device')
        if packed.ndim != 5:
            raise ValueError('Owned pair requires [2,B,H,S,D] geometry')
        expected = self._local_shape(packed.shape[1])
        if tuple(packed.shape) != tuple(expected) or packed.dtype != torch.bfloat16:
            raise ValueError('Owned pair differs from the prepared geometry')
        context = self._compiled_gather(packed)
        self._last_context, self._last_context_stamp = context, _stamp(context)
        return context

    def reference_prepare(self, *, trunk_features, global_tokens, projection_cache):
        self._validate_inputs(trunk_features, global_tokens, projection_cache, reference=True)
        return self._compiled_reference(trunk_features=trunk_features,
            global_tokens=global_tokens, projection_cache=projection_cache)

    def predict(self, *, actions, proprio, time, context):
        self._validate_lifecycle()
        expected = [self.world_size, *self._local_shape(actions.shape[0])]
        if (context is not self._last_context or _stamp(context) != self._last_context_stamp
                or tuple(context.shape) != tuple(expected)
                or context.dtype != torch.bfloat16 or context.device != self._device):
            raise RuntimeError('Require this owner\'s unchanged most recent gathered context')
        if actions.device != self._device or proprio.device != self._device:
            raise ValueError('Query inputs must share the expert device')
        return self._compiled_predict(actions=actions, proprio=proprio,
                                       time=time, context=context)

    def witness(self, *, batch_size=1):
        self._validate_lifecycle()
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('Require a positive batch size')
        layout, block = self._layout, self.expert.blocks[2 * self.rank]
        rows = layout.num_global_tokens + layout.frame_tokens
        local = self._local_shape(batch_size)
        pair_bytes = 2 * batch_size * block.num_heads * rows * block.head_dim * 2
        return dict(rank=self.rank, cross_index=self.rank, action_block=2*self.rank,
            world_size=self.world_size, actual_runtime_rank_verified=self._runtime_rank_verified,
            local_shape=local, gathered_shape=[self.world_size, *local], dtype='torch.bfloat16',
            packing_order=['rank', 'K_or_V', 'batch', 'head', 'row', 'dim'],
            local_pair_bytes=pair_bytes, gathered_bytes=self.world_size*pair_bytes,
            global_rows=layout.num_global_tokens,
            clean_rows=layout.num_clean_frames*layout.tokens_per_frame,
            target_rows=layout.action_tokens*layout.tokens_per_frame,
            cross_layer_cache_taps=1, reference_cache_taps=self.world_size,
            original_velocity_untouched=True, attention='unchanged full-head row maximum',
            original_projected_text_clean_cache=True, full_to_kv_rows_each_phase=True)

    @torch.inference_mode()
    def finish(self, plan, *, proprio, identity):
        from praxis.aws_trainium.model import contract
        from .prepared_sampler import PreparedActions, _exclusive, _tensor
        if not isinstance(plan, PreparedActions):
            raise TypeError('Require original prepared actions')
        with _exclusive():
            model, geometry = plan.model, plan.geometry
            if (plan.closed or getattr(model, '_chunk_policy_prepared_actions', None) is not plan
                    or model.action_expert is not self.expert):
                raise RuntimeError('Prepared request is closed, foreign or no longer owned')
            cache = None
            try:
                if (identity != plan.identity or model.geometry != geometry
                        or geometry.depth not in (0, 1)
                        or tuple(contract.TIMESTEPS) != (1., .5, 0.)
                        or geometry.depth != self._layout.target_chunk
                        or len(plan.contexts) != 2):
                    raise ValueError('Prepared request identity/layout/grid mismatch')
                _tensor(proprio, (geometry.depth + 1, 20), torch.float32, 'late proprio')
                actions = plan.actions
                proprio = proprio.to(actions.device)[None, geometry.depth:geometry.depth+1]
                cache = self.new_projection_cache()
                for step, (time, next_time) in enumerate(zip(contract.TIMESTEPS, contract.TIMESTEPS[1:])):
                    features, embedding = plan.contexts[step]
                    with cache.step(phase=step+1):
                        context = self.prepare(
                            trunk_features=[value[:, geometry.global_tokens:] for value in features],
                            global_tokens=embedding[:, :geometry.global_tokens], projection_cache=cache)
                        delta = self.predict(actions=actions, proprio=proprio, time=time, context=context)
                    actions = model.euler_step(actions, delta, next_time-time)
                actions = actions.detach().cpu().clone()
                if tuple(actions.shape) != (1, 6, 80) or actions.dtype != torch.float32:
                    raise ValueError('Distributed expert returned an invalid action interface')
                return dict(pred_actions_norm=actions, execution_witness=dict(
                    distributed_action_context=self.witness(), original_action_graphs=False,
                    original_action_query_equations=True, original_action_projection_cache=True,
                    prepared_trunk_before_late_proprio=True, full_context_kv_precomputed=False,
                    context_prepared_for_query_body_inside_finish=True,
                    context_timing='owned projection, pack and allgather occur inside finish',
                    routed_experts='BF16', dense_ffn='BF16', attention_stabilization='row maximum',
                    action_euler_dtype='float32', request_identity=plan.identity.__dict__))
            finally:
                if cache is not None:
                    cache.close()
                self._last_context = self._last_context_stamp = None
                plan.close()

    def close(self):
        for cache in (self._cache, self._reference_cache):
            if cache is not None:
                cache.close()
        self._last_context = self._last_context_stamp = None
        self.closed = True
