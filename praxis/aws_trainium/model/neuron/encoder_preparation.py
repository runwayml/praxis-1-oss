from contextlib import contextmanager
from dataclasses import dataclass
from types import MethodType
import torch
from praxis.aws_trainium.model import contract
from praxis.aws_trainium.model.engine import EngineRequestContext
from .attention import AttentionRegion, PolicyMask
from .prefix_cache import _attend, _project
from . import parallel
from .parallel import sp_kwargs

def closed_prefix_masks(plan, known_clean_chunks):
    if plan.decoder or type(known_clean_chunks) is not int or (not 0 <= known_clean_chunks < plan.target_chunk):
        raise ValueError('Require encoder plan and fewer known clean chunks than target')
    cut = plan.global_tokens + known_clean_chunks * plan.chunk_tokens
    prefix_regions, suffix_regions = ([], [])
    for region in plan.mask.regions:
        if region.query_stop <= cut:
            if any((stop > cut for _, stop in region.key_spans)):
                raise ValueError('Prefix is not dependency-closed')
            prefix_regions.append(region)
        elif region.query_start >= cut:
            suffix_regions.append(AttentionRegion(region.query_start - cut, region.query_stop - cut, region.key_spans))
        else:
            raise ValueError('Cannot split inside an attention region')
    return (cut, PolicyMask(cut, cut, tuple(prefix_regions)), PolicyMask(plan.mask.q_length - cut, plan.mask.kv_length, tuple(suffix_regions)))

def prefix_attention(module, x, rope, mask, prior_key=None, prior_value=None, sp_len=None):
    # sp_len: x is the whole sequence (sp_attention_input), so K/V are whole, and the output
    # projection reduce-scatters back to this rank's token shard.
    q, k, v = _project(module, x, rope)
    if prior_key is not None:
        k, v = (torch.cat((prior_key, k), 2), torch.cat((prior_value, v), 2))
    return (_attend(module, x, q, k, v, mask, sp_len), k, v)

@dataclass
class PreparedEncoderPrefix:
    embedding: torch.Tensor
    key_values: list
    taps: dict
    cut: int
    used: bool = False

    def close(self):
        self.used = True
        self.embedding = None
        self.key_values.clear()
        self.taps.clear()

def prepare_core_prefix(core, embedding, rope, mask):
    if embedding.shape[1] != mask.q_length or mask.q_length != mask.kv_length:
        raise ValueError('Prepared prefix geometry differs from its closed mask')
    x = embedding
    prepared = PreparedEncoderPrefix(embedding.detach().clone(), [], {}, x.shape[1])
    # Sequence parallel: the residual stream is this rank's token shard; each tap is
    # gathered to the whole sequence (see sp_tap).
    sp_len = x.shape[1] if getattr(core, '_encoder_sp_enabled', False) else None
    try:
        x, gathered = sp_shard_stream(core, x, sp_len), None
        for index, block in enumerate(core.blocks):
            attention_input = sp_attention_input(block, x, gathered, sp_len)
            attention, key, value = block._prepared_prefix_attention(attention_input, rope, mask, **sp_kwargs(sp_len))
            prepared.key_values.append((key.clone(), value.clone()))
            x = x + attention
            x = x + block.ffn_branch(x, sp_len)
            gathered = None
            if index in core.tap_blocks:
                tap = sp_tap(x, sp_len)
                prepared.taps[index] = tap.clone()
                gathered = None if sp_len is None else tap
        return prepared
    except BaseException:
        prepared.close()
        raise

def resume_core_prefix(core, embedding, rope, mask, prepared):
    if prepared.used or len(prepared.key_values) != len(core.blocks):
        raise ValueError('Prefix is closed, consumed, or incomplete')
    if embedding.shape[1] != mask.q_length or prepared.cut + mask.q_length != mask.kv_length:
        raise ValueError('Resume geometry does not match the prefix')
    prepared.used = True
    x, taps, keys = (embedding, [], [])
    sp_len = x.shape[1] if getattr(core, '_encoder_sp_enabled', False) else None
    x, gathered = sp_shard_stream(core, x, sp_len), None
    for index, block in enumerate(core.blocks):
        key, value = prepared.key_values[index]
        attention_input = sp_attention_input(block, x, gathered, sp_len)
        attention, full_key, full_value = block._prepared_prefix_attention(attention_input, rope, mask, key, value,
                                                                           **sp_kwargs(sp_len))
        keys.append((full_key, full_value))
        x = x + attention
        x = x + block.ffn_branch(x, sp_len)
        gathered = None
        if index in core.tap_blocks:
            tap = sp_tap(x, sp_len)
            taps.append(torch.cat((prepared.taps[index], tap), dim=1))
            gathered = None if sp_len is None else tap
    return (sp_gather_stream(x, sp_len, gathered), taps, keys)

# Encoder sequence parallelism (contract flag encoder_sequence_parallel, encoder_sp.py). Only the
# residual stream, with its norms and residual adds, is token sharded. Each attention and FFN
# gathers at its entry and reduce-scatters at its exit (core.py, prefix_cache.py). These helpers
# are shared by the target pass (FixedTower.forward, architecture/model.py) and the prepare / resume
# passes above.

def sp_shard_stream(core, x, sp_len):
    """Keep this rank's token rows of the residual stream, at the start of an encoder pass.

    No collective runs: the embedding is whole on every rank. The rows are selected with the
    core's ``_sp_rank`` buffer (compile_regions), so the graph holds no rank constant.

    Example:

        >>> sp_shard_stream(core, x, None) is x  # sequence parallelism off
        True
    """
    return x if sp_len is None else parallel.sp_shard(x, core._sp_rank)

def sp_gather_stream(x, sp_len, gathered=None):
    """Gather the residual stream to the whole sequence, at the end of an encoder pass.

    ``gathered`` is the tap gather of the last block, when the last block is a tap block.
    It already holds the whole sequence, so it is returned and no second gather runs.

    Example:

        >>> sp_gather_stream(x, None) is x  # sequence parallelism off
        True
    """
    if sp_len is None:
        return x
    return parallel.sp_gather(x, sp_len) if gathered is None else gathered

def sp_attention_input(block, x, gathered, sp_len):
    """Return the attention input ``ln_in(x) * s`` of one encoder block, for every real row.

    The attention reads every row (a shard's queries attend to the whole sequence), so a
    shard is normed, then gathered. After a tap block, ``gathered`` is that block's tap
    gather: every row of the stream already. The norm then runs on all rows and nothing
    is gathered again, so one gather serves both the tap and this attention.

    Example:

        >>> sp_attention_input(block, x, None, None)  # sequence parallelism off: ln_in(x) * s
    """
    if sp_len is None or gathered is not None:
        return block.ln_in(x if gathered is None else gathered) * block.s
    return parallel.sp_gather(block.ln_in(x) * block.s, sp_len)

def sp_tap(x, sp_len):
    """Return one action tap of a pass: the residual stream for every real row.

    The action expert is replicated and reads every row, so a sharded stream is gathered
    to the whole sequence, without the pad rows. The action expert gets the same tap as
    under TP.

    Example:

        >>> sp_tap(x, None) is not x
        True
    """
    # The tap outlives the pass (tower._target_taps), so it holds no autograd history.
    # The gather writes a new buffer and has none to drop, so only the whole stream detaches.
    if sp_len is None:
        return x.detach()
    return parallel.sp_gather(x, sp_len)

def prepare_prefix(tower, text, references, known_clean_chunks, rope, mask):
    return prepare_core_prefix(tower.core, known_embedding(tower, text, references, known_clean_chunks), rope, mask)

def known_embedding(tower, text, references, known_clean_chunks):
    values = [tower.registers.expand(1, -1, -1)]
    for index, tensor in enumerate([text, *references[:known_clean_chunks + 1]]):
        kind = 'TextEncodingTensor' if index == 0 else 'VideoTensor'
        values.append(tower.input_projections[kind]([tensor])[0].flatten(1, -2))
    x = torch.cat(values, dim=1)
    return x

def unknown_embedding(tower, references, target_noise, known_clean_chunks, time_value, modulate):
    values = []
    for tensor in references[known_clean_chunks + 1:]:
        values.append(tower.input_projections['VideoTensor']([tensor])[0].flatten(1, -2))
    target = tower.input_projections['VideoTensor']([target_noise])[0].flatten(1, -2)
    drv = tower.t_proj['VideoTensor'](tower.t_embedding(time_value))
    tm, ts = drv[:, None, :].chunk(2, dim=-1)
    values.append(modulate(target, tm[0:1], 1 + ts[0:1]))
    x = torch.cat(values, dim=1)
    return x

def install_handoff(tower, prepared, suffix_embedding, taps, key_values):
    plan, _ = tower._target_plans[tower._target_chunk]
    prefix_rows = plan.mask.q_length - plan.chunk_tokens
    full_embedding = torch.cat((prepared.embedding, suffix_embedding), dim=1)
    if full_embedding.shape[1] != plan.mask.q_length or len(key_values) != len(tower.core.blocks):
        raise ValueError('Incomplete first-step prefix handoff')
    if len(taps) != len(tower.core.tap_blocks):
        raise ValueError('Missing first-step action taps')
    if any((value.shape[1] != plan.mask.q_length for value in taps)):
        raise ValueError('Action taps must retain global and every clean/target row')
    tower._prefix_embedding = full_embedding[:, :prefix_rows].detach().clone()
    tower._prefix_key_values = [(key[:, :, :prefix_rows].clone(), value[:, :, :prefix_rows].clone()) for key, value in key_values]
    tower._prefix_taps = {index: value[:, :prefix_rows].detach().clone() for index, value in zip(tower.core.tap_blocks, taps)}
    tower.core.tap_block0_input = full_embedding
    tower.core.tap_features = list(taps)
    tower._target_taps = (tower.target_taps(taps, tower._target_chunk), full_embedding.detach())
    tower._target_encoder_calls = 1

@dataclass
class _BoundPrefix:
    owner: object
    context: EngineRequestContext
    depth: int
    core: PreparedEncoderPrefix
    closed: bool = False

    def close(self):
        if not self.closed:
            self.closed = True
            self.core.close()

def resume_first_forward(tower, target_noise, time):
    from praxis.aws_trainium.model.architecture.core import modulate
    prepared, references, calls = tower._prepared_first
    target, known = (len(references) - 1, len(references) - 2)
    plan, rope = tower._target_plans[target]
    cut, _, mask = closed_prefix_masks(plan, known)
    if calls['first'] or prepared.cut != cut or tower._target_chunk != target:
        raise ValueError('Prepared prefix is single-use and target bound')
    suffix = unknown_embedding(tower, references, target_noise, known, time, modulate)
    x, taps, keys = resume_core_prefix(tower.core, suffix, rope[:, cut:], mask, prepared)
    install_handoff(tower, prepared, suffix, taps, keys)
    calls['first'] += 1
    rows = x[:, -plan.chunk_tokens:].reshape(1, *contract.FUTURE_SHAPE[2:], x.shape[-1])
    return [[tower.output_projections['VideoTensor']([rows])[0]]]

class EncoderPrefixRunner:

    def __init__(self, model, text, *, compile_backend):
        tower = model.denoiser.encoder
        if model.training or getattr(tower, '_target_prefix_reuse', False) is not True:
            raise ValueError('Prepared encoder requires a frozen target-pruned prefix-reuse model')
        if not isinstance(text, torch.Tensor) or text.dtype != torch.bfloat16 or tuple(text.shape) != contract.TEXT_SHAPE or text.requires_grad:
            raise ValueError('Expected frozen BF16 text [1,13,2048]')
        if type(compile_backend) is not str or not compile_backend:
            raise ValueError('Explicit static compile backend is required')
        if hasattr(tower, '_prepared_encoder_runner'):
            raise ValueError('Prepared encoder runner is already installed')
        for block in tower.core.blocks:
            block._prepared_prefix_attention = MethodType(prefix_attention, block.mha)
        # The prefix pass is its own encoder graph; resume runs inside the encoder forward.
        self._prepare_prefix = torch.compile(prepare_prefix, backend=compile_backend, fullgraph=True, dynamic=False)
        self.tower, self.text = tower, text
        self._pending = None
        self._active = False
        tower._prepared_encoder_runner = self

    @staticmethod
    def _validate_context(context, depth):
        if not isinstance(context, EngineRequestContext):
            raise TypeError('Expected immutable engine-owned request context')
        if type(depth) is not int or depth not in (2, 3) or min(context.sequence_id, 3) != depth or context.predict_video:
            raise ValueError('Prepared encoder requires matching action-only history depth2/3')

    @torch.inference_mode()
    def prepare(self, packed_prefix, *, depth, request_context, readiness_agreement=None):
        self._validate_context(request_context, depth)
        if self._active or self._pending is not None:
            raise RuntimeError('Previous encoder preparation must be consumed or discarded')
        if readiness_agreement is not None and (not callable(readiness_agreement)):
            raise TypeError('readiness_agreement must be a callable or None')
        expected = (1, contract.PACKED_LATENT_CHANNELS, (depth - 1) * contract.CHUNK_FRAMES, contract.LATENT_HEIGHT, contract.LATENT_WIDTH)
        if not isinstance(packed_prefix, torch.Tensor) or packed_prefix.device.type != 'cpu' or packed_prefix.dtype != torch.bfloat16 or (tuple(packed_prefix.shape) != expected) or (packed_prefix.layout != torch.strided) or (not packed_prefix.is_contiguous()) or packed_prefix.requires_grad or (not bool(torch.isfinite(packed_prefix).all())):
            raise ValueError('Expected finite owned packed CPU BF16 closed-prefix latents')
        # Slice on host, then upload each reference: no device copy programs.
        frames = contract.CHUNK_FRAMES
        references = [packed_prefix[:, :, :1].contiguous()] + [packed_prefix[:, :, k * frames:(k + 1) * frames].contiguous() for k in range(depth - 1)]
        references = [value.to(self.text.device) for value in references]
        plan, rope = self.tower._target_plans[depth]
        cut, mask, _ = closed_prefix_masks(plan, depth - 1)
        prefix_rope = rope[:, :cut]
        if readiness_agreement is not None:
            ready = readiness_agreement(True)
            if type(ready) is not bool:
                raise TypeError('Encoder readiness agreement must return a boolean')
            if not ready:
                return None
        state = self._prepare_prefix(self.tower, self.text, references, depth - 1, prefix_rope, mask)
        self._pending = _BoundPrefix(self, request_context, depth, state)
        return self._pending

    def discard(self):
        if self._active:
            raise RuntimeError('Cannot discard during an active source sampler')
        if self._pending is not None:
            self._pending.close()
            self._pending = None

    @contextmanager
    def use(self, prepared, references, *, request_context):
        if not isinstance(prepared, _BoundPrefix) or prepared.owner is not self or prepared is not self._pending or prepared.closed or self._active:
            raise ValueError('Encoder preparation is foreign or consumed')
        try:
            self._validate_context(request_context, prepared.depth)
            if request_context != prepared.context or len(references) != prepared.depth + 1:
                raise ValueError('Encoder preparation belongs to another request')
            self._active = True
            calls = {'first': 0, 'delegated_second': 0}
            self.tower._prepared_first = (prepared.core, references, calls)
            with torch.inference_mode():
                yield calls
            if calls != {'first': 1, 'delegated_second': 1}:
                raise RuntimeError('Expected exactly two Euler encoder calls')
        finally:
            self.tower._prepared_first = None
            self._active = False
            prepared.close()
            self._pending = None
