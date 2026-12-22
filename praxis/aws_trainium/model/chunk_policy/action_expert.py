"""Chunk-causal action expert with externally named checkpoint heads.

Layouts are prepared on CPU before compilation. A target layout removes other
chunks' noised keys and queries, preserving the original RoPE ids and chunk
embedding; the reference masks make those chunks independent.

Served requests run the split-attention path of the action-expert-nki-kernels
branch (new_split_cache): a target layout attends to every key, so cross
attention runs over the [text | history | target] K/V parts separately and
merges them by log-sum-exp (split_dense_attention), and self attention is its one part.
The K/V depend on the trunk taps only, never on the actions or the late proprio,
so their production is separate from the steps: prefill_split returns the text,
history and target K/V of Euler step 0, then the target K/V of step 1, as explicit
graph outputs owned by the request (graphs _split_prefill0/1). Each step's query
graph (_split_query0/1) accepts those outputs. The prepared sampler can prefill both
steps before the late request (warm_actions); a step that was not prefilled
prefills itself first. velocity() keeps the original masked arithmetic for full
window layouts and as the reference.

With enable_layer_parallel_kv (contract feature action_expert_layer_parallel), the
K/V production is split by layer, as in the PR's DistributedActionContext but inside
the same two step graphs: each of the ``degree`` TP ranks produces the K/V of its
num_cross_layers / degree contiguous cross layers, and one BF16 all-gather shares
them (at step 1, of the target rows only). The rank's to_kv weights are held in
per-rank attributes and _split_forward passes the step graphs only the rank's taps,
so every rank traces the same graph.
"""
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from praxis.aws_trainium.model.architecture.action_expert import AdaLN, EmbedTimesteps, rms_norm
from praxis.aws_trainium.model.architecture.core import ApplyRoPE
from praxis.aws_trainium.model.neuron.attention import masked_attention, split_dense_attention
from praxis.aws_trainium.model.neuron.action_cache import ActionProjectionCache, project_tap


from .checkpoint_contract import SUPPORTED_LAYOUT_STAMP, validate_layout_stamp
ROPE_BASE = 26_000_000
ROPE_STRIDE = 1_000_000


def gather_layers(packed, *, world_size):
    """All-gather this rank's [2, B, heads, rows, d] K/V record over the world_size TP ranks: [world_size, 2, B, heads, rows, d]."""
    from .distributed_action_context import gather_owned_pair
    return gather_owned_pair(packed, world_size=world_size)


def rope_cache_cpu(ids, head_dim):
    """Only the requested entries of the reference's strided FP32 cache.

    Reference cache construction computes trig in FP64, rounds each low/high
    cache to FP32, then combines the two in FP64 and rounds again to FP32.
    Direct cos(position*theta) skips these rounding boundaries.
    """
    if ids.device.type != 'cpu' or ids.dtype != torch.int64:
        raise ValueError('RoPE layout requires CPU int64 ids')
    if head_dim <= 0 or head_dim % 2 or bool((ids < 0).any()) or bool((ids >= 90_000_000).any()):
        raise ValueError('Invalid policy RoPE ids or head dimension')
    theta = 1.0 / (ROPE_BASE ** (torch.arange(0, head_dim, 2).float() / head_dim))
    low = (ids % ROPE_STRIDE).double()[..., None] * theta.double()
    high = ((ids // ROPE_STRIDE) * ROPE_STRIDE).double()[..., None] * theta.double()
    lc, ls = low.cos().float().double(), low.sin().float().double()
    hc, hs = high.cos().float().double(), high.sin().float().double()
    return torch.stack((hc * lc - hs * ls, hs * lc + hc * ls), dim=-1).float()


@dataclass(frozen=True)
class ExpertLayout:
    num_global_tokens: int
    num_clean_frames: int
    num_noised_frames: int
    tokens_per_frame: int
    chunk_size: int
    target_chunk: int | None
    action_tokens: int
    chunks: int
    frame_tokens: int


class _ActionTauEncoder(nn.Module):
    def __init__(self, action_patch_dim, dim, *, head_key):
        super().__init__()
        self._head_key = head_key
        self.w1 = nn.ModuleDict({head_key: nn.Linear(action_patch_dim, dim)})
        self.tau = EmbedTimesteps(frequency_embedding_size=256, dim_out=dim)
        self.w2 = nn.Linear(2 * dim, dim)
        self.w3 = nn.Linear(dim, dim)

    def forward(self, actions, tau):
        a = self.w1[self.head_key](actions)
        t = self.tau(tau).to(a.dtype)
        return self.w3(F.silu(self.w2(torch.cat((a, t), dim=-1))))

    @property
    def head_key(self):
        return self._head_key


class ChunkPolicyActionExpertBlock(nn.Module):
    def __init__(self, *, dim, num_heads, head_dim, is_cross):
        super().__init__()
        self.is_cross = is_cross
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner = num_heads * head_dim
        self.adaln_attn = AdaLN(dim)
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(dim, 2 * inner, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)
        self.adaln_mlp = AdaLN(dim)
        self.mlp_in = nn.Linear(dim, 8 * dim)
        self.mlp_out = nn.Linear(4 * dim, dim)
        self.apply_rope = ApplyRoPE()

    def forward(self, x, adaln, *, kv_source, mask, q_cache, k_cache):
        b, n, _ = x.shape
        h = self.adaln_attn(x, adaln)
        q = self.to_q(h)
        source = kv_source if self.is_cross else h
        k, v = self.to_kv(source).chunk(2, dim=-1)

        def split(value):
            return value.reshape(b, value.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

        q, k = split(q), split(k)
        q = self.apply_rope(q, q, q_cache)[0]
        k = self.apply_rope(k, k, k_cache)[1]
        attn = masked_attention(rms_norm(q), rms_norm(k), split(v), mask[None, None])
        x = x + self.to_out(attn.transpose(1, 2).reshape(b, n, -1))
        first, second = self.mlp_in(self.adaln_mlp(x, adaln)).chunk(2, dim=-1)
        return x + self.mlp_out(F.gelu(first, approximate='tanh') * second)

    def forward_dense(self, x, adaln, *, kv_parts, q_cache, key_masks=None):
        """Target-layout attention with optional padded-text key masks and the same casts.

        A cross block attends to ``kv_parts``, [(K [b, heads, L, d], V [b, L, heads, d]), ...] in
        the reference key order, with split_dense_attention: the parts are never concatenated.
        A self block (``kv_parts`` None) projects its own rows and attends to them as one part.
        """
        b, n, _ = x.shape
        h = self.adaln_attn(x, adaln)

        def split(value):
            return value.reshape(b, value.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

        q = split(self.to_q(h))
        q = rms_norm(self.apply_rope(q, q, q_cache)[0])
        if self.is_cross:
            attn = split_dense_attention(q, [(k, v.transpose(1, 2)) for k, v in kv_parts], key_masks)
        else:
            k, v = self.to_kv(h).chunk(2, dim=-1)
            k = split(k)
            attn = split_dense_attention(q, [(rms_norm(self.apply_rope(k, k, q_cache)[1]), split(v))])
        x = x + self.to_out(attn.transpose(1, 2).reshape(b, n, -1))
        first, second = self.mlp_in(self.adaln_mlp(x, adaln)).chunk(2, dim=-1)
        return x + self.mlp_out(F.gelu(first, approximate='tanh') * second)


class SplitAttnProjectionCache:
    """Per-request ownership of explicit split-attention graph outputs.

    phase 0 -> step(phase=1) -> step(phase=2) -> closed (-1). The K/V of the steps are written in
    order, step 0's then step 1's: ahead of the steps (prefill, before step 1) or by the step
    itself. ``write`` records them, and each step ``read``s its K/V once, inside the step. An
    exception inside a step, or in a write's graph, closes the cache. Requests do not interleave
    on one expert. Layout, mask, selected head and layer ownership cannot change
    while a request owns K/V. Compiled producers never mutate shared input buffers.
    """

    def __init__(self, owner):
        self.owner = owner
        self.phase = 0
        self.filled = 0
        self._active = self._done = False
        self.layout = getattr(owner, '_layout', None)
        self.mask = getattr(owner, '_text_mask', None)
        self.head_key = getattr(owner, 'head_key', None)
        self.layers = getattr(owner, '_kv_layers', None)
        self.text = self.history = None
        self.targets = [None, None]

    @property
    def active(self):
        return self._active

    def close(self):
        self.phase = -1
        self._active = False
        self.text = self.history = self.mask = None
        self.targets = [None, None]
        if getattr(self.owner, '_split_cache', None) is self:
            self.owner._split_cache = None

    @contextmanager
    def step(self, *, phase):
        if phase != self.phase + 1 or phase not in (1, 2):
            raise RuntimeError('Action projection requires collect then reuse')
        self.phase, self._active, self._done = phase, True, False
        try:
            yield self
            if not self._done:
                raise RuntimeError('Incomplete action projection step')
        except BaseException:
            self.close()
            raise
        finally:
            self._active = False
            if phase == 2:
                self.close()


    def write(self, *, phase):
        """Record the K/V of step ``phase``, written next."""
        ahead = self.phase == 0  # a prefill, before step 1
        own_step = self._active and self.phase == phase  # a step writing its own K/V
        if type(phase) is not int or phase not in (1, 2) or phase != self.filled + 1 or not (ahead or own_step):
            raise RuntimeError('Action K/V written out of order, or after its step')
        self.filled = phase

    def read(self):
        if not self._active or self._done or self.filled < self.phase:
            raise RuntimeError('Action K/V read outside its step, before its write, or twice')
        self._done = True


class ChunkPolicyActionExpert(nn.Module):
    """One selected checkpoint pair, with full-window and target-only layouts.

    ``prepare_layout`` receives original full-window frame counts. In target
    mode its physical K/V contains globals, all earlier clean frames and only
    the selected chunk's noised frames, in that order. The supplied ids MUST
    remain the original trunk ids; this class never renumbers them.
    """
    def __init__(self, *, action_patch_dim=80, proprio_patch_dim=20,
                 trunk_dim=3072, dim=1024, num_layers=16, num_heads=16,
                 head_dim=64, num_future_per_chunk=8, max_chunks=16,
                 tap_norm=True, clean_only_conditioning=False,
                 layout_stamp=SUPPORTED_LAYOUT_STAMP, head_key='actions'):
        super().__init__()
        if not isinstance(head_key, str) or not head_key or '.' in head_key:
            raise ValueError('Head key must be a nonempty module name without periods')
        if num_layers <= 0 or num_layers % 2:
            raise ValueError('policy expert requires alternating cross/self blocks')
        validate_layout_stamp(layout_stamp)
        if clean_only_conditioning:
            raise ValueError('Require noised conditioning')
        self._head_key = head_key
        self.dim, self.trunk_dim = dim, trunk_dim
        self.num_cross_layers = num_layers // 2
        self.num_future_per_chunk = num_future_per_chunk
        self.action_patch_dim = action_patch_dim
        self.proprio_patch_dim = proprio_patch_dim
        self.head_dim, self.max_chunks = head_dim, max_chunks
        self.action_encoder = _ActionTauEncoder(action_patch_dim, dim, head_key=head_key)
        self.timestep_embedder = EmbedTimesteps(frequency_embedding_size=256, dim_out=dim)
        self.future_tokens = nn.Parameter(torch.zeros(num_future_per_chunk, dim))
        self.future_chunk_embed = nn.Embedding(max_chunks, dim)
        self.proprio_token = nn.Parameter(torch.zeros(1, dim))
        self.embed_proprio = nn.ModuleDict({head_key: nn.Linear(proprio_patch_dim, dim)})
        self.tap_proj = nn.Linear(trunk_dim, dim, bias=False)
        self.text_proj = nn.Linear(trunk_dim, dim, bias=False)
        self.tap_norm_scale = nn.Parameter(torch.ones(trunk_dim)) if tap_norm else None
        self.blocks = nn.ModuleList([ChunkPolicyActionExpertBlock(dim=dim,
            num_heads=num_heads, head_dim=head_dim, is_cross=i % 2 == 0)
            for i in range(num_layers)])
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.head = nn.ModuleDict({head_key: nn.Linear(dim, action_patch_dim)})
        self.register_buffer('layout_stamp', torch.tensor(layout_stamp, dtype=torch.int64))
        self._layout = None
        self._kv_buffers = self._kv_buffer_device = None
        self._split_cache = None
        self._kv_layers, self._owned_to_kv_weights = None, ()
        for name, dtype in (('_query_rope', torch.float32), ('_key_rope', torch.float32),
                            ('_cross_mask', torch.bool), ('_self_mask', torch.bool),
                            ('_chunk_ids', torch.int64), ('_query_time_indices', torch.int64)):
            self.register_buffer(name, torch.empty(0, dtype=dtype), persistent=False)

    @property
    def head_key(self):
        """Checkpoint head namespace fixed when the module is constructed."""
        return self._head_key

    def prepare_layout(self, kv_rope_idx, *, num_global_tokens, num_clean_frames,
                       num_noised_frames, tokens_per_frame, chunk_size=6,
                       target_chunk=None, device=None):
        """Prepare exact masks/cache values once, outside the compiled call."""
        if self._split_cache is not None:
            raise RuntimeError('Close the owned split cache before changing its layout')
        if any(type(x) is not int for x in (num_global_tokens, num_clean_frames,
                                            num_noised_frames, tokens_per_frame, chunk_size)):
            raise ValueError('Expert layout dimensions must be integers')
        if (num_global_tokens < 0 or num_clean_frames < 0 or chunk_size < 1
                or tokens_per_frame < 1 or num_noised_frames < chunk_size
                or num_noised_frames % chunk_size
                or num_clean_frames != num_noised_frames - chunk_size):
            raise ValueError('Require policy contiguous full-window clean/noised geometry')
        total_chunks = num_noised_frames // chunk_size
        if total_chunks > self.max_chunks:
            raise ValueError('Window exceeds policy chunk embeddings')
        if target_chunk is not None and (type(target_chunk) is not int or target_chunk != total_chunks - 1):
            raise ValueError('Target layout must retain the final full-window chunk')
        n = num_noised_frames if target_chunk is None else chunk_size
        chunks = n // chunk_size
        frame_tokens = (num_clean_frames + n) * tokens_per_frame
        if (not isinstance(kv_rope_idx, torch.Tensor) or kv_rope_idx.device.type != 'cpu'
                or kv_rope_idx.dtype != torch.int64
                or tuple(kv_rope_idx.shape) != (1, num_global_tokens + frame_tokens)):
            raise ValueError('Expected original CPU int64 RoPE ids for retained physical K/V')
        q_chunk = torch.cat((torch.arange(chunks),
            torch.arange(chunks).repeat_interleave(self.num_future_per_chunk),
            torch.arange(n) // chunk_size))
        frame_ids = kv_rope_idx[:, num_global_tokens:].reshape(
            1, num_clean_frames + n, tokens_per_frame).amin(-1)
        noised_ids = frame_ids[:, num_clean_frames:]
        n_prefix = q_chunk.numel() - n
        q_frame = torch.cat((q_chunk[:n_prefix] * chunk_size, torch.arange(n)))
        q_ids = noised_ids[:, q_frame]
        if target_chunk is None:
            physical = torch.arange(num_global_tokens + frame_tokens)
            relative = physical - num_global_tokens
            is_global = physical < num_global_tokens
            is_clean = (~is_global) & (relative < num_clean_frames * tokens_per_frame)
            is_noised = relative >= num_clean_frames * tokens_per_frame
            clean_frame = relative // tokens_per_frame
            noised_chunk = (relative - num_clean_frames * tokens_per_frame) // (tokens_per_frame * chunk_size)
            cross = (is_global[None] | (is_clean[None] &
                (clean_frame[None] < q_chunk[:, None] * chunk_size)) |
                (is_noised[None] & (noised_chunk[None] == q_chunk[:, None])))
            chunk_ids = torch.arange(chunks)
        else:
            cross = torch.ones(q_chunk.numel(), kv_rope_idx.shape[1], dtype=torch.bool)
            chunk_ids = torch.tensor([target_chunk])
        values = dict(_query_rope=rope_cache_cpu(q_ids, self.head_dim),
                      _key_rope=rope_cache_cpu(kv_rope_idx, self.head_dim),
                      _cross_mask=cross, _self_mask=q_chunk[:, None] == q_chunk[None],
                      _chunk_ids=chunk_ids, _query_time_indices=q_chunk * chunk_size)
        device = self.future_tokens.device if device is None else device
        for name, value in values.items():
            setattr(self, name, value.to(device).contiguous())
        self._layout = ExpertLayout(num_global_tokens, num_clean_frames, num_noised_frames,
            tokens_per_frame, chunk_size, target_chunk, n, chunks, frame_tokens)
        return self

    def _embed_queries(self, actions, proprio, time):
        layout = self._layout
        if layout is None:
            raise RuntimeError('Prepare the policy expert layout before compilation')
        b = actions.shape[0]
        if (tuple(actions.shape[1:]) != (layout.action_tokens, self.action_patch_dim)
                or tuple(proprio.shape) != (b, layout.chunks, self.proprio_patch_dim)):
            raise ValueError('Inputs do not match the prepared policy expert layout')
        selected = actions.to(self.future_tokens.dtype)
        if isinstance(time, torch.Tensor):
            tau = time.to(device=selected.device, dtype=torch.float32)
            if tau.ndim == 0:
                tau = tau.expand(b, layout.action_tokens)
            elif tau.ndim == 1:
                tau = tau[:, None].expand(b, layout.action_tokens)
            elif tuple(tau.shape) != (b, layout.action_tokens):
                raise ValueError('Expected scalar, batch or per-action timesteps')
        else:
            tau = torch.full((b, layout.action_tokens), time,
                             dtype=torch.float32, device=selected.device)
        act = self.action_encoder(selected, tau)
        future = self.future_tokens[None, None].expand(b, layout.chunks, -1, -1)
        future = future + self.future_chunk_embed(self._chunk_ids)[None, :, None].to(future.dtype)
        future = future.reshape(b, layout.chunks * self.num_future_per_chunk, self.dim)
        prop = self.proprio_token[None].expand(b, layout.chunks, -1).to(act.dtype)
        prop = prop + self.embed_proprio[self.head_key](proprio.to(prop.dtype))
        x = torch.cat((prop, future.to(act.dtype), act), dim=1)
        tok_t = tau[:, self._query_time_indices]
        adaln = self.timestep_embedder(tok_t).to(x.dtype)
        return x, adaln

    def _validate_taps(self, trunk_features, global_tokens):
        layout = self._layout
        if layout is None:
            raise RuntimeError('Prepare the policy expert layout before compilation')
        b = global_tokens.shape[0]
        if (tuple(global_tokens.shape) != (b, layout.num_global_tokens, self.trunk_dim)
                or len(trunk_features) != self.num_cross_layers
                or any(tuple(x.shape) != (b, layout.frame_tokens, self.trunk_dim) for x in trunk_features)):
            raise ValueError('Inputs do not match the prepared policy expert layout')

    def initialize_runtime_buffers(self, device):
        """Select the target-layout split path; request K/V are explicit graph outputs."""
        if self._split_cache is not None:
            raise RuntimeError('Close the owned split cache before initializing its layout')
        layout = self._layout
        if layout is None or self._key_rope.device != torch.device(device):
            raise ValueError('Prepare the policy layout on the inference device first')
        self._kv_buffers = self._kv_buffer_device = None
        if layout.target_chunk is None:
            return
        if not (bool(self._cross_mask.all()) and bool(self._self_mask.all())):
            raise ValueError('A target layout attends to every key: require all-True masks')
        self._kv_buffer_device = torch.device(device)

    def enable_layer_parallel_kv(self, degree):
        """Produce only this TP rank's cross layers' K/V and all-gather them (split path only).

        ``degree`` ranks each own num_cross_layers / degree contiguous cross layers; the all-gather
        runs over the TP group, so the degree must be its size. Call after loading and
        initialize_runtime_buffers, before compile_split_attention. The rank's to_kv weights are
        held in per-rank attributes (views of the parameters, no copy), so every rank compiles
        the same graph.
        """
        from praxis.aws_trainium.model.neuron.parallel import tp_index
        from praxis.aws_trainium.model.neuron.parallel_runtime import get_tp_group
        if self._split_cache is not None:
            raise RuntimeError('Close the owned split cache before changing layer ownership')
        if self._kv_buffer_device is None:
            raise ValueError('Layer-parallel K/V needs the split path (a target layout and its runtime buffers)')
        if type(degree) is not int or degree < 1 or self.num_cross_layers % degree:
            raise ValueError(f'Layer-parallel K/V degree {degree!r} does not divide the '
                             f'{self.num_cross_layers} cross layers')
        if degree != len(get_tp_group().ranks):
            raise ValueError(f'Layer-parallel K/V degree {degree} must be the TP group size '
                             f'{len(get_tp_group().ranks)}, which the all-gather spans')
        per_rank = self.num_cross_layers // degree
        layers = tuple(range(tp_index() * per_rank, (tp_index() + 1) * per_rank))
        weights = [self.blocks[2 * i].to_kv.weight for i in layers]
        if any(weight.device.type == 'meta' for weight in weights):
            raise ValueError('Layer-parallel K/V needs loaded to_kv weights')
        self._kv_layers = layers
        self._owned_to_kv_weights = tuple(weight.detach() for weight in weights)

    def new_split_cache(self):
        if self._kv_buffer_device is None:
            raise RuntimeError('The split-attention path needs a target layout and its runtime buffers')
        if self._split_cache is not None:
            raise RuntimeError('Consume or close the owned split cache first')
        cache = SplitAttnProjectionCache(self)
        self._split_cache = cache
        return cache

    def _require_split_cache(self, cache):
        if (not isinstance(cache, SplitAttnProjectionCache) or cache.owner is not self
                or self._split_cache is not cache or cache.phase == -1):
            raise RuntimeError("Require this expert's split cache")
        if (cache.layout is not self._layout or cache.mask is not getattr(self, '_text_mask', None)
                or cache.head_key != self.head_key or cache.layers != self._kv_layers):
            raise RuntimeError('Cannot rebind layout, text mask, head or layers of owned K/V')

    def new_request_cache(self):
        """The cache of one request: the split cache, or the projection cache of the velocity
        graph when contract feature action_split_attention is False."""
        from praxis.aws_trainium.model import contract
        if contract.ENABLED_FEATURES.get('action_split_attention', True):
            return self.new_split_cache()
        return self.new_projection_cache()

    def new_projection_cache(self):
        layout = self._layout
        if layout is None:
            raise ValueError('Prepare layout before creating the main projection cache')
        prefix = layout.num_clean_frames * layout.tokens_per_frame
        factory = ActionProjectionCache if prefix else _EmptyHistoryProjectionCache
        cache = factory(target_rows=layout.action_tokens * layout.tokens_per_frame,
                        tap_count=self.num_cross_layers)
        cache.prefix_rows = prefix
        return cache

    def forward(self, *, actions, proprio, time, trunk_features=None, global_tokens=None,
                target_chunk=None, projection_cache=None):
        """trunk_features and global_tokens may be None only for a split cache step that was prefilled."""
        if trunk_features is not None or not isinstance(projection_cache, SplitAttnProjectionCache):
            self._validate_taps(trunk_features, global_tokens)
            if actions.shape[0] != global_tokens.shape[0]:
                raise ValueError('Action and trunk batch dimensions differ')
        if target_chunk is not None and target_chunk != self._layout.target_chunk:
            raise ValueError('Target differs from the prepared original policy layout')
        if isinstance(projection_cache, SplitAttnProjectionCache):
            return self._split_forward(actions=actions, proprio=proprio, time=time,
                trunk_features=trunk_features, global_tokens=global_tokens, cache=projection_cache)
        return self.velocity(actions=actions, proprio=proprio, time=time,
            trunk_features=trunk_features, global_tokens=global_tokens,
            projection_cache=projection_cache)

    # ----- split-attention path (compile_split_attention compiles the prefill and query graphs)

    def _split_forward(self, *, actions, proprio, time, trunk_features, global_tokens, cache):
        self._require_split_cache(cache)
        if not cache.active:
            raise RuntimeError("Require this expert's split cache, inside a step")
        if cache.filled < cache.phase:
            if trunk_features is None:
                raise ValueError('A step that was not prefilled needs its trunk taps')
            self.prefill_split(cache, phase=cache.phase, trunk_features=trunk_features,
                               global_tokens=global_tokens)
        cache.read()
        query = self._split_query0 if cache.phase == 1 else self._split_query1
        return query(actions, proprio, time, cache.text, cache.history, cache.targets[cache.phase - 1])

    @torch.inference_mode()
    def prefill_split(self, cache, *, phase, trunk_features, global_tokens=None):
        """Own the K/V outputs of Euler step ``phase``: step 0's text, history and target
        K/V (phase 1, from its taps and global tokens), or step 1's target K/V (phase 2, from its
        taps). Independent of the actions and proprio, so it can run before the request."""
        self._require_split_cache(cache)
        if phase == 1:
            if global_tokens is None:
                raise ValueError("Step 0's K/V need the global tokens")
            self._validate_taps(trunk_features, global_tokens)
        elif (len(trunk_features) != self.num_cross_layers or any(  # the buffers hold one request
                tuple(x.shape) != (1, self._layout.frame_tokens, self.trunk_dim) for x in trunk_features)):
            raise ValueError('Inputs do not match the prepared policy expert layout')
        # Layer-parallel K/V: this rank projects only its own cross layers' taps.
        taps = list(trunk_features) if self._kv_layers is None else [trunk_features[i] for i in self._kv_layers]
        cache.write(phase=phase)
        try:
            if phase == 1:
                text, history, target = self._split_prefill0(global_tokens, taps)
                cache.text, cache.history = text, history
            else:
                clean = self._layout.num_clean_frames * self._layout.tokens_per_frame
                target = self._split_prefill1([feat[:, clean:] for feat in taps])
            cache.targets[phase - 1] = target
        except BaseException:
            cache.close()
            raise

    def _rope_kv(self, projected, start):
        """K (RoPE, then per-head RMS: [b, heads, L, d]) and V ([b, L, heads, d], a view of the
        projection) of ``projected``, the to_kv output of the physical K/V rows from ``start``."""
        first = self.blocks[0]
        b, n, _ = projected.shape
        key, value = projected.chunk(2, dim=-1)
        key = key.reshape(b, n, first.num_heads, first.head_dim).transpose(1, 2)
        key = rms_norm(first.apply_rope(key, key, self._key_rope[:, start:start + n])[1])
        return key, value.view(b, n, first.num_heads, first.head_dim)

    def _cross_kv(self, cross_index, rows, start):
        """_rope_kv of cross layer ``cross_index``'s to_kv of ``rows``."""
        return self._rope_kv(self.blocks[2 * cross_index].to_kv(rows), start)

    def _owned_kv_gathered(self, parts):
        """Layer-parallel K/V: this rank's cross layers' K/V of ``parts`` ([[(rows, physical start), ...]
        per owned layer], contiguous in row order), all-gathered: num_cross_layers x (K [b, heads, L, d],
        V [b, L, heads, d]) in layer order.

        Each part gets its own to_kv and RoPE; only their K/V are concatenated. A row concatenation
        upstream of to_kv, followed by RoPE's head_dim halves, makes neuronx-cc spill the to_kv output
        with size-2 innermost axes and move it one bf16 element per DMA descriptor.
        The owned layers are stacked along the batch dimension: the record keeps gather_owned_pair's
        [2, B, heads, L, d] ABI, with B = layers per rank x batch.
        """
        keys, values = [], []
        for weight, layer_parts in zip(self._owned_to_kv_weights, parts, strict=True):
            layer_keys, layer_values = [], []
            for rows, start in layer_parts:
                key, value = self._rope_kv(F.linear(rows, weight), start)  # to_kv has no bias
                layer_keys.append(key)
                layer_values.append(value.transpose(1, 2))
            keys.append(torch.cat(layer_keys, dim=2) if len(layer_keys) > 1 else layer_keys[0])
            values.append(torch.cat(layer_values, dim=2) if len(layer_values) > 1 else layer_values[0])
        cat = lambda x: torch.cat(x) if len(x) > 1 else x[0]
        gathered = gather_layers(torch.stack((cat(keys), cat(values))),
                                 world_size=self.num_cross_layers // len(self._kv_layers))
        b = gathered.shape[2] // len(self._kv_layers)
        return [(gathered[r, 0, j * b:(j + 1) * b], gathered[r, 1, j * b:(j + 1) * b].transpose(1, 2))
                for r in range(gathered.shape[0]) for j in range(len(self._kv_layers))]

    def _split_velocity(self, actions, proprio, time, cached, target):
        """cached[i]: the K/V parts [text] or [text, history] of cross layer i; target[i]: its target K/V."""
        x, adaln = self._embed_queries(actions, proprio, time)
        cross_index = 0
        for block in self.blocks:
            parts = None
            key_masks = None
            if block.is_cross:
                parts = [*cached[cross_index], target[cross_index]]
                text_mask = getattr(self, '_text_mask', None)
                if text_mask is not None:
                    from praxis.aws_trainium.model.neuron.text_padding import canonical_row_mask
                    key_masks = [canonical_row_mask(text_mask, self._layout.num_global_tokens),
                                 *[None for _ in parts[1:]]]
                cross_index += 1
            x = block.forward_dense(x, adaln, kv_parts=parts, q_cache=self._query_rope,
                                    key_masks=key_masks)
        return self.head[self.head_key](self.norm_out(x[:, -self._layout.action_tokens:]))

    def _split_prefill0(self, global_tokens, trunk_features):
        """Return Euler step 0's text, history and target K/V for every cross layer."""
        layout = self._layout
        globals_, clean = layout.num_global_tokens, layout.num_clean_frames * layout.tokens_per_frame
        text = self.text_proj(self.mask_global_tokens(global_tokens))
        if self._kv_layers is None:
            text_kv = [self._cross_kv(i, text, 0) for i in range(self.num_cross_layers)]
            taps = [project_tap(self, feat) for feat in trunk_features]
            history_kv = [self._cross_kv(i, tap[:, :clean], globals_) for i, tap in enumerate(taps)] if clean else []
            target_kv = [self._cross_kv(i, tap[:, clean:], globals_ + clean) for i, tap in enumerate(taps)]
        else:
            # This rank's layers' K/V of [text | history | target], then one gather of all the layers.
            text = text.to(trunk_features[0].dtype)
            gathered = self._owned_kv_gathered([[(text, 0), (project_tap(self, feat), globals_)]
                                                for feat in trunk_features])

            def part(start, stop=None):
                return [(k[:, :, start:stop], v[:, start:stop]) for k, v in gathered]
            text_kv, target_kv = part(0, globals_), part(globals_ + clean)
            history_kv = part(globals_, globals_ + clean) if clean else []
        mask = getattr(self, '_text_mask', None)
        if mask is not None:
            from praxis.aws_trainium.model.neuron.text_padding import canonical_row_mask
            valid = canonical_row_mask(mask, globals_)
            text_kv = [(torch.where(valid[:, None, :, None], key, 0),
                        torch.where(valid[:, :, None, None], value, 0)) for key, value in text_kv]
        return tuple([(key.contiguous(), value.contiguous()) for key, value in pairs]
                     for pairs in (text_kv, history_kv, target_kv))

    def _split_prefill1(self, target_features):
        """Euler step 1's K/V: the target K/V only (the text and history K/V are step 0's)."""
        layout = self._layout
        start = layout.num_global_tokens + layout.num_clean_frames * layout.tokens_per_frame
        if self._kv_layers is None:
            target_kv = [self._cross_kv(i, project_tap(self, feat), start) for i, feat in enumerate(target_features)]
        else:
            target_kv = self._owned_kv_gathered([[(project_tap(self, feat), start)] for feat in target_features])
        return [(key.contiguous(), value.contiguous()) for key, value in target_kv]

    def _split_query(self, actions, proprio, time, text_buffers, history_buffers, target_buffers):
        """One Euler step's velocity from the buffered text, history and target K/V."""
        cached = ([[t, h] for t, h in zip(text_buffers, history_buffers)] if history_buffers
                  else [[t] for t in text_buffers])
        return self._split_velocity(actions, proprio, time, cached, target_buffers)

    # One compiled entry point per Euler step (compile_split_attention replaces them on the instance).
    _split_query0 = _split_query1 = _split_query

    def compile_split_attention(self, *, backend='neuron'):
        """Compile the two prefill and the two step query entry points on the instance (one graph each);
        returns their count."""
        names = ('_split_prefill0', '_split_prefill1', '_split_query0', '_split_query1')
        for name in names:
            setattr(self, name, torch.compile(getattr(self, name), backend=backend, fullgraph=True, dynamic=False))
        return len(names)

    def velocity(self, *, actions, proprio, time, trunk_features, global_tokens,
                 projection_cache=None):
        """Actual main projection cache and full-head cross/self block order."""
        x, adaln = self._embed_queries(actions, proprio, time)
        layout = self._layout
        global_tokens = self.mask_global_tokens(global_tokens)
        text = (self.text_proj(global_tokens) if projection_cache is None else
                projection_cache.project_text(self, global_tokens))
        cross_index = 0
        for block in self.blocks:
            if block.is_cross:
                feat = trunk_features[cross_index]
                feat = (project_tap(self, feat) if projection_cache is None else
                        projection_cache.project_tap(self, cross_index, feat))
                kv = torch.cat((text.to(feat.dtype), feat), dim=1)
                x = block(x, adaln, kv_source=kv, mask=self.cross_attention_mask(),
                          q_cache=self._query_rope, k_cache=self._key_rope)
                cross_index += 1
            else:
                x = block(x, adaln, kv_source=None, mask=self._self_mask,
                          q_cache=self._query_rope, k_cache=self._query_rope)
        return self.head[self.head_key](self.norm_out(x[:, -layout.action_tokens:]))

    def mask_global_tokens(self, tokens):
        mask = getattr(self, '_text_mask', None)
        if mask is None:
            return tokens
        from praxis.aws_trainium.model.neuron.text_padding import canonical_row_mask
        return torch.where(canonical_row_mask(mask, tokens.shape[1])[:, :, None], tokens, 0)

    def cross_attention_mask(self):
        mask = getattr(self, '_text_mask', None)
        if mask is None:
            return self._cross_mask
        from praxis.aws_trainium.model.neuron.text_padding import canonical_row_mask
        return self._cross_mask & canonical_row_mask(mask, self._cross_mask.shape[-1])


class _EmptyHistoryProjectionCache(ActionProjectionCache):
    """Main's cache with no nonexistent clean tensors in the native graph ABI."""
    def project_tap(self, module, index, feat):
        if index != self._next or not self._text_done:
            raise RuntimeError('Action taps must be consumed in order')
        if self.prefix_rows or feat.shape[1:] != (self.target_rows, module.trunk_dim):
            raise ValueError('Empty-history action tap geometry changed')
        self._next += 1
        return project_tap(module, feat)
