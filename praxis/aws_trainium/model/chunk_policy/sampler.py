"""Exact stored noise and policy expert inputs around ACTUAL MAIN predict_chunk.

The original main sampler has no callback/input hooks. A scoped module-local
Torch proxy supplies only its two CPU randn draws, and a scoped action_velocity
binding adapts the required policy head. The sampler loop, Euler equations/dtypes,
time construction and cleanup all execute from unmodified main source.
"""
from contextlib import contextmanager, nullcontext
from threading import Lock
import torch
from praxis.aws_trainium.model import contract
from praxis.aws_trainium.model.architecture import sampler as original
from praxis.aws_trainium.model.engine import EngineRequestContext
from .preparation import ChunkPolicyPrefixRunner

_LOCK = Lock()


class _FixtureTorch:
    def __init__(self, real, video, actions):
        self.real, self.values = real, (video, actions)
        self.draws = 0

    def __getattr__(self, name):
        return getattr(self.real, name)

    def randn(self, shape, *, generator, device):
        shapes = (contract.FUTURE_SHAPE, contract.ACTIONS_SHAPE)
        if (self.draws >= 2 or tuple(shape) != shapes[self.draws]
                or torch.device(device).type != 'cpu' or not isinstance(generator, torch.Generator)):
            raise ValueError('Main sampler noise draw contract changed')
        value = self.values[self.draws]
        self.draws += 1
        return value.clone()


@contextmanager
def _fixture(video, actions, action_velocity):
    # The caller holds _LOCK (see sample).
    prior_torch, prior_action = original.torch, original.action_velocity
    proxy = _FixtureTorch(prior_torch, video, actions)
    original.torch, original.action_velocity = proxy, action_velocity
    try:
        yield proxy
    finally:
        original.torch, original.action_velocity = prior_torch, prior_action


def validate_inputs(inputs, g):
    shapes = {'sampler_ref': ((1,192,1,g.height,g.width),torch.float32),
        'sampler_x0': ((1,192,g.noised_frames,g.height,g.width),torch.float32),
        'sampler_proprio': ((g.depth+1,20),torch.float32),
        'text_emb': ((1,g.text_tokens,2048),torch.bfloat16),
        'noise_video_seedA': ((1,192,g.noised_frames,g.height,g.width),torch.float32),
        'noise_action_seedA': ((g.noised_frames,80),torch.float32)}
    for name,(shape,dtype) in shapes.items():
        value=inputs[name]
        if (not isinstance(value,torch.Tensor) or value.device.type!='cpu'
                or value.shape!=shape or value.dtype!=dtype or not bool(torch.isfinite(value).all())):
            raise ValueError('Invalid golden input '+name)
    if inputs['timesteps'].tolist()!=[1.,.5,0.] or tuple(inputs['action_shape'].tolist())!=(g.noised_frames,80):
        raise ValueError('Golden grid/action shape differs from original main sampler')
    if tuple(contract.TIMESTEPS)!=(1.,.5,0.):
        raise ValueError('Main sampler grid changed')


def execution_witness(model, *, prefix_prepared, video_dtype, action_dtype, projection_cache):
    """Describe installed model state instead of assuming the baseline switches."""
    from praxis.aws_trainium.model.architecture.core import SwiGLUFFN
    from praxis.aws_trainium.model.neuron.moe import NeuronMoE

    encoder, decoder = model.denoiser.encoder, model.denoiser.decoder.decoder
    workers = contract.POLICY_WORKERS
    ep = contract.ENABLED_FEATURES['expert_parallel_size'] // contract.ENABLED_FEATURES['moe_tp_degree']
    encoder_cp = bool(getattr(encoder.core, '_context_parallel', False))
    decoder_cp = bool(getattr(decoder.core, '_context_parallel', False))
    encoder_sp = bool(getattr(encoder.core, '_encoder_sp_enabled', False))
    encoder_mode = 'SP' if encoder_sp else 'CP' if encoder_cp else 'TP'
    decoder_mode = 'CP' if decoder_cp else 'TP'
    modules = tuple(model.modules()) if isinstance(model, torch.nn.Module) else ()
    routed_formats = {module.routed_format.upper() for module in modules
                      if isinstance(module, NeuronMoE) and hasattr(module, 'routed_format')}
    dense_dtypes = {value.dtype for module in modules if isinstance(module, SwiGLUFFN)
                    for value in (module.a_weight, module.b_weight, module.down_weight)}
    dense_formats = {'BF16' if dtype == torch.bfloat16 else str(dtype).removeprefix('torch.')
                     for dtype in dense_dtypes}

    def uniform(values):
        return next(iter(values)) if len(values) == 1 else sorted(values) if values else None

    return dict(
        original_main_predict_chunk=True,
        target_pruning=bool(contract.ENABLED_FEATURES['target_pruning']),
        encoder_prefix_reuse=bool(encoder._target_prefix_reuse),
        encoder_prefix_preparation=prefix_prepared,
        policy_parallelism=f'encoder {encoder_mode}{workers} / decoder {decoder_mode}{workers} / MoE EP{ep}',
        encoder_step0_cp8=encoder_cp and workers in (4, 8),
        decoder_cp8=decoder_cp and workers in (4, 8),
        routed_experts=uniform(routed_formats), dense_ffn=uniform(dense_formats),
        action_projection_cache=type(projection_cache).__name__,
        # These name fixed algorithms executed by this sampler, not optional flags.
        attention_stabilization='row maximum', stored_noise_slice='full_window_last6',
        video_euler_dtype=str(video_dtype).removeprefix('torch.'),
        action_euler_dtype=str(action_dtype).removeprefix('torch.'))


@torch.inference_mode()
def sample(model, inputs, *, device, compile_backend='neuron'):
    from .text_padding import acquire_text
    _validate_loaded_weights(model)
    # acquire_text briefly checks _LOCK itself. Bind the request mask first, then
    # hold execution admission for the whole sampler without nesting that lock.
    lease = acquire_text(model, inputs['text_emb'], inputs.get('text_mask'),
                         inputs.get('text_valid_length'), device=device)
    try:
        if lease is not None:
            inputs = dict(inputs, text_emb=lease.text)
        if not _LOCK.acquire(blocking=False):
            raise RuntimeError('Main stored-noise replay is single-request per worker')
        try:
            return _sample(model, inputs, device=device, compile_backend=compile_backend)
        finally:
            _LOCK.release()
    finally:
        if lease is not None:
            lease.close()


@torch.inference_mode()
def _sample(model, inputs, *, device, compile_backend='neuron'):
    if getattr(model, '_chunk_policy_prepared_actions', None) is not None:
        raise RuntimeError('Discard or consume the outstanding request first')
    g=model.geometry
    validate_inputs(inputs,g)
    text=inputs['text_emb'].to(device)
    references=[inputs['sampler_ref'].to(device=device,dtype=torch.bfloat16)]
    references.extend(inputs['sampler_x0'][:,:,6*i:6*(i+1)].contiguous().to(
        device=device,dtype=torch.bfloat16) for i in range(g.depth))
    tower=model.denoiser.encoder
    seed=int(inputs['seed_A'])
    context=EngineRequestContext('main-policy-golden',g.depth,seed=seed-g.depth)
    runner=prepared=None
    action_cache=None
    if g.depth in (2,3):
        runner=getattr(model,'_chunk_policy_prefix_runner',None)
        if runner is None:
            runner=ChunkPolicyPrefixRunner(model,text,compile_backend=compile_backend)
            object.__setattr__(model,'_chunk_policy_prefix_runner',runner)
        if runner._pending is not None or runner._active:
            raise RuntimeError('Previous main prefix is still active')
        runner.text=text
        prepared=runner.prepare_references(references[:-1],depth=g.depth,request_context=context)

    def action_velocity(current_model,actions,proprio,time):
        nonlocal action_cache
        current=current_model.denoiser.encoder
        phase=current._target_encoder_calls
        features,embedding=current.core.tap_features,current.core.tap_block0_input
        current._target_taps=None
        if phase==1:
            current._action_projection_cache=current_model.action_expert.new_request_cache()
        cache=current._action_projection_cache
        action_cache=cache
        with cache.step(phase=phase):
            return current_model.action_expert(actions=actions,proprio=proprio,time=time,
                target_chunk=g.depth,projection_cache=cache,
                trunk_features=[value[:,g.global_tokens:] for value in features],
                global_tokens=embedding[:,:g.global_tokens])

    try:
        active=runner.use(prepared,references,request_context=context) if prepared is not None else nullcontext()
        with active, _fixture(inputs['noise_video_seedA'][:,:,-6:].contiguous(),
                              inputs['noise_action_seedA'][-6:][None].contiguous(),action_velocity) as fixture:
            _,actions=original.predict_chunk(model,text,references,inputs['sampler_proprio'],seed=seed)
        if fixture.draws!=2:
            raise RuntimeError('Main sampler did not consume both stored noise tensors')
    finally:
        if prepared is not None and not prepared.closed:
            runner.discard()
    actions=actions.detach().cpu().clone()
    if actions.shape!=(1,6,80) or actions.dtype!=torch.float32:
        raise ValueError('Main sampler returned invalid action interface')
    return {'pred_actions_norm': actions, 'execution_witness': execution_witness(
        model, prefix_prepared=prepared is not None, video_dtype=references[0].dtype,
        action_dtype=actions.dtype, projection_cache=action_cache)}


def _validate_loaded_weights(model):
    """Keep weight guards ahead of input inspection and device transfers."""
    for name in ('_encoder_gated_oproj_owners', '_encoder_rope_norm_owners'):
        for owner in getattr(model, name, ()):
            owner.validate_loaded_weights()
