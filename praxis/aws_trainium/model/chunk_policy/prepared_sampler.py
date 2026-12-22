"""MCC1 trunk preparation followed by the expert with late proprio.

E0,D0,video Euler,E1 run before A0/action Euler/A1. warm_actions then writes the
expert's cross K/V of both Euler steps from the trunk contexts, which need no
proprio, so finish runs only the expert's query graphs; a plan that was not warmed
has each step write its own K/V first. The K/V writes and the queries are separate
compiled graphs either way, so the actions differ from one fused graph per step by
rounding.
The caller must bind stream rows and prompt/seed to the same request identity.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import torch
from praxis.aws_trainium.model import contract
from .sampler import _LOCK, _validate_loaded_weights


@dataclass(frozen=True)
class RequestIdentity:
    session: str
    call: int
    seed: int
    observation_digest: str

    def __post_init__(self):
        if (not isinstance(self.session, str) or not self.session
                or type(self.call) is not int or self.call < 0
                or type(self.seed) is not int
                or not isinstance(self.observation_digest, str)
                or len(self.observation_digest) != 64
                or any(c not in '0123456789abcdef' for c in self.observation_digest)):
            raise ValueError('Require a session/call/seed and SHA256 of the bound early inputs')


@dataclass
class PreparedActions:
    model: object
    identity: RequestIdentity
    geometry: object
    contexts: tuple
    actions: torch.Tensor | None
    closed: bool = False
    action_cache: object = None
    text_lease: object = None

    def close(self):
        try:
            if self.action_cache is not None:
                self.action_cache.close()
        finally:
            if getattr(self.model, '_chunk_policy_prepared_actions', None) is self:
                self.model._chunk_policy_prepared_actions = None
            self.contexts, self.actions, self.closed, self.action_cache = (), None, True, None
            if self.text_lease is not None:
                self.text_lease.close()
                self.text_lease = None


@contextmanager
def _exclusive():
    if not _LOCK.acquire(blocking=False):
        raise RuntimeError('Main preparation/expert execution is single-request per worker')
    try:
        yield
    finally:
        _LOCK.release()


def _clear_towers(model):
    for tower in (model.denoiser.encoder, model.denoiser.decoder.decoder):
        cache = getattr(tower, '_action_projection_cache', None)
        if cache is not None:
            cache.close()
        tower._action_projection_cache = tower._target_chunk = None
        tower._target_taps = tower._target_rope = None
        tower._target_encoder_calls = 0
        tower.core.tap_features, tower.core.tap_block0_input = [], None
        tower._prefix_key_values, tower._prefix_taps, tower._prefix_embedding = [], {}, None


def _tensor(value, shape, dtype, name):
    if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
            or tuple(value.shape) != tuple(shape) or value.dtype != dtype
            or not bool(torch.isfinite(value).all())):
        raise ValueError('Invalid early input: ' + name)


@torch.inference_mode()
def prepare(model, *, text, references, video_noise, action_noise, identity, device,
            text_mask=None, text_valid_length=None):
    from .text_padding import acquire_text
    _validate_loaded_weights(model)
    lease = acquire_text(model, text, text_mask, text_valid_length, device=device)
    try:
        plan = _prepare(model, text=text if lease is None else lease.text,
                        references=references, video_noise=video_noise,
                        action_noise=action_noise, identity=identity, device=device)
        plan.text_lease = lease
        return plan
    except BaseException:
        if lease is not None:
            lease.close()
        raise


@torch.inference_mode()
def _prepare(model, *, text, references, video_noise, action_noise, identity, device):
    """Prepare both trunk states without accepting or reading proprioception.

    Inputs are owned CPU tensors: BF16 text, FP32 latent references and the exact
    target-window FP32 noise draws. Returned context tensors own their native
    storage; clearing tower caches does not mutate those tensors.
    """
    g = model.geometry
    if g.depth not in (0, 1) or tuple(contract.TIMESTEPS) != (1., .5, 0.):
        raise ValueError('Prepared sampler currently supports MCC1 and the qualified two-step grid')
    if not isinstance(identity, RequestIdentity):
        raise TypeError('Require an explicit request identity')
    _tensor(text, (1, g.text_tokens, 2048), torch.bfloat16, 'text')
    if not isinstance(references, (tuple, list)) or len(references) != g.depth + 1:
        raise ValueError('Require the anchor and exact retained clean history')
    for i, value in enumerate(references):
        _tensor(value, (1, 192, 1 if i == 0 else 6, g.height, g.width),
                torch.float32, 'reference ' + str(i))
    _tensor(video_noise, contract.FUTURE_SHAPE, torch.float32, 'video noise')
    _tensor(action_noise, contract.ACTIONS_SHAPE, torch.float32, 'action noise')
    with _exclusive():
        towers = model.denoiser.encoder, model.denoiser.decoder.decoder
        if (getattr(model, '_chunk_policy_prepared_actions', None) is not None
                or any(tower._target_chunk is not None for tower in towers)):
            raise RuntimeError('Discard or consume the outstanding request first')
        text = text.to(device)
        references = [value.to(device=device, dtype=torch.bfloat16) for value in references]
        video = video_noise.to(device=device, dtype=torch.bfloat16)
        actions = action_noise.to(device=device, dtype=torch.float32, copy=True)
        for tower in towers:
            tower._target_chunk, tower._target_encoder_calls = g.depth, 0
        contexts = []
        try:
            towers[1]._target_rope = towers[1]._target_plans[g.depth][1]
            for step, (time, next_time) in enumerate(zip(contract.TIMESTEPS, contract.TIMESTEPS[1:])):
                times = [torch.full((1,), time, dtype=torch.bfloat16).to(device)]
                args = [[text], *[[ref] for ref in references], [video]]
                if step == 0:
                    velocity = model.denoiser(*args, t=times)[0][0]
                else:
                    model.denoiser.encode(*args, t=times)
                tower = towers[0]
                if tower._target_encoder_calls != step + 1:
                    raise RuntimeError('Encoder did not execute the expected Euler phase')
                features = tuple(tower.core.tap_features)
                embedding = tower.core.tap_block0_input
                if len(features) != model.action_expert.num_cross_layers or embedding is None:
                    raise RuntimeError('Trunk did not publish every action tap')
                contexts.append((features, embedding))
                tower._target_taps = None
                if step == 0:
                    video = model.euler_step(video, velocity, next_time - time)
        finally:
            _clear_towers(model)
        plan = PreparedActions(model, identity, g, tuple(contexts), actions)
        model._chunk_policy_prepared_actions = plan
        return plan


def _owned(plan):
    if not isinstance(plan, PreparedActions):
        raise TypeError('Require prepared actions')
    if plan.closed or getattr(plan.model, '_chunk_policy_prepared_actions', None) is not plan:
        raise RuntimeError('Prepared request is closed or no longer owned by this model')


@torch.inference_mode()
def warm_actions(plan):
    """Write the expert's cross K/V of both Euler steps from the plan's trunk contexts, before the
    request: they need no proprio or actions. finish then runs only the expert's query graphs."""
    with _exclusive():
        _owned(plan)
        if plan.action_cache is not None:
            raise RuntimeError('Prepared actions are already warm')
        if plan.model.geometry != plan.geometry:
            plan.close()
            raise ValueError('Prepared request identity/layout mismatch')
        g, expert = plan.geometry, plan.model.action_expert
        if not contract.ENABLED_FEATURES['action_split_attention']:
            raise RuntimeError('Prefilling the cross K/V needs the split-attention action expert')
        cache = expert.new_split_cache()
        try:
            for step, (features, embedding) in enumerate(plan.contexts):
                expert.prefill_split(cache, phase=step + 1,
                    trunk_features=[value[:, g.global_tokens:] for value in features],
                    global_tokens=embedding[:, :g.global_tokens])
        except BaseException:
            try:
                cache.close()
            finally:
                plan.close()
            raise
        plan.action_cache = cache
    return plan


@torch.inference_mode()
def finish(plan, *, proprio, identity):
    """Consume one prepared request with its actual late pose; never reuse a plan."""
    if not isinstance(plan, PreparedActions):
        raise TypeError('Require prepared actions')
    with _exclusive():
        model, g = plan.model, plan.geometry
        _owned(plan)
        cache, warm = None, plan.action_cache is not None
        try:
            if identity != plan.identity or model.geometry != g:
                raise ValueError('Prepared request identity/layout mismatch')
            _tensor(proprio, (g.depth + 1, 20), torch.float32, 'late proprio')
            actions = plan.actions
            proprio = proprio.to(actions.device)[None, g.depth:g.depth + 1]
            cache = plan.action_cache if warm else model.action_expert.new_request_cache()
            for step, (time, next_time) in enumerate(zip(contract.TIMESTEPS, contract.TIMESTEPS[1:])):
                features, embedding = plan.contexts[step]
                with cache.step(phase=step + 1):
                    context = {} if warm else dict(
                        trunk_features=[value[:, g.global_tokens:] for value in features],
                        global_tokens=embedding[:, :g.global_tokens])
                    delta = model.action_expert(actions=actions, proprio=proprio, time=time,
                        target_chunk=g.depth, projection_cache=cache, **context)
                actions = model.euler_step(actions, delta, next_time - time)
            actions = actions.detach().cpu().clone()
            split = bool(contract.ENABLED_FEATURES['action_split_attention'])
            if tuple(actions.shape) != (1, 6, 80) or actions.dtype != torch.float32:
                raise ValueError('Prepared expert returned an invalid action interface')
            return {'pred_actions_norm': actions, 'execution_witness': dict(
                original_main_predict_chunk=False, original_main_compile_regions=True,
                prepared_trunk_before_late_proprio=True, full_context_kv_precomputed=warm,
                split_attention_action_expert=split, cached_text_history_kv=split,
                action_expert_layer_parallel_layers=model.action_expert._kv_layers,
                routed_experts='BF16', dense_ffn='BF16', attention_stabilization='row maximum',
                video_euler_dtype='bfloat16', action_euler_dtype='float32',
                stored_noise_slice='full_window_last6', request_identity=plan.identity.__dict__)}
        finally:
            try:
                if cache is not None:
                    cache.close()
            finally:
                plan.close()


def early_kwargs(inputs, geometry, *, identity, device):
    """Stored-input adapter: deliberately never accesses sampler_proprio."""
    g = geometry
    if identity.seed != int(inputs['seed_A']):
        raise ValueError('Request seed differs from the stored noise identity')
    if (inputs['timesteps'].tolist() != [1., .5, 0.]
            or tuple(inputs['action_shape'].tolist()) != (g.noised_frames, 80)):
        raise ValueError('Stored grid/action shape differs from the qualified sampler')
    _tensor(inputs['sampler_x0'], (1, 192, g.noised_frames, g.height, g.width),
            torch.float32, 'full latent window')
    _tensor(inputs['noise_video_seedA'], (1, 192, g.noised_frames, g.height, g.width),
            torch.float32, 'full video noise')
    _tensor(inputs['noise_action_seedA'], (g.noised_frames, 80),
            torch.float32, 'full action noise')
    text_fields = {key: inputs[key] for key in ('text_mask', 'text_valid_length') if key in inputs}
    return dict(text=inputs['text_emb'], **text_fields,
                references=[inputs['sampler_ref'], *[
                    inputs['sampler_x0'][:, :, 6*i:6*(i+1)].contiguous()
                    for i in range(geometry.depth)]],
                video_noise=inputs['noise_video_seedA'][:, :, -6:].contiguous(),
                action_noise=inputs['noise_action_seedA'][-6:][None].contiguous(),
                identity=identity, device=device)
