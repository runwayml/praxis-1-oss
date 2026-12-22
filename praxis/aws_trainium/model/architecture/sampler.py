import torch
from praxis.aws_trainium.model import contract
from praxis.aws_trainium.model.neuron.action_cache import ActionProjectionCache
from praxis.aws_trainium.model.contract import FUTURE_SHAPE as VIDEO_SHAPE, ANCHOR_SHAPE, TEXT_SHAPE, ACTIONS_SHAPE as ACTION_SHAPE

def action_velocity(model, actions, proprio, time):
    tower = model.denoiser.encoder
    features, embedding = tower._target_taps
    tower._target_taps = None
    target = tower._target_chunk
    if tower._target_encoder_calls == 1:
        tower._action_projection_cache = ActionProjectionCache()
    cache = tower._action_projection_cache
    with cache.step(phase=tower._target_encoder_calls):
        return model.action_expert(actions=actions, proprio=proprio, time=time, target_chunk=target,
            trunk_features=[value[:, contract.ENCODER_GLOBAL_TOKENS:] for value in features],
            global_tokens=embedding[:, :contract.ENCODER_GLOBAL_TOKENS], projection_cache=cache)

# Inference mode at every depth: depths 2-3 resume a prepared prefix inside
# EncoderPrefixRunner.use's inference mode, and Dynamo guards the dispatch keys
# that differ from no_grad tensors, so a no_grad depth would need its own graphs.
@torch.inference_mode()
def predict_chunk(model, text, references, proprio, *, seed=contract.SEED, predict_video=False):
    depth = len(references) - 1
    if predict_video or depth not in range(contract.MAX_HISTORY + 1) or tuple(text.shape) != TEXT_SHAPE:
        raise ValueError('Fixed action-only sampler requires depth 0..3 and cached text')
    if tuple(references[0].shape) != ANCHOR_SHAPE or any(tuple(r.shape) != VIDEO_SHAPE for r in references[1:]):
        raise ValueError('Invalid reference geometry')
    if text.dtype != torch.bfloat16 or any(r.dtype != torch.bfloat16 for r in references):
        raise ValueError('Text and references must be BF16')
    towers = model.denoiser.encoder, model.denoiser.decoder.decoder
    if any(tower._target_chunk is not None for tower in towers):
        raise RuntimeError('Nested sampler request')
    device = references[0].device
    generator = torch.Generator(device='cpu').manual_seed(int(seed))
    video = torch.randn(VIDEO_SHAPE, generator=generator, device='cpu').to(device, torch.bfloat16)
    actions = torch.randn(ACTION_SHAPE, generator=generator, device='cpu').to(device, torch.float32)
    proprio = proprio.to(device)
    if proprio.ndim == 2:
        proprio = proprio[None]
    if tuple(proprio.shape) != (1, depth + 1, contract.ACTION_DIM):
        raise ValueError('Expected all historical pose boundaries')
    proprio = proprio[:, depth:depth + 1]
    for tower in towers:
        tower._target_chunk, tower._target_encoder_calls = depth, 0
    try:
        towers[1]._target_rope = towers[1]._target_plans[depth][1]
        for step, (time, next_time) in enumerate(zip(contract.TIMESTEPS, contract.TIMESTEPS[1:])):
            dt = next_time - time
            times = [torch.full((1,), time, dtype=torch.bfloat16).to(device)]
            args = [[text], *[[ref] for ref in references], [video]]
            if step == 0:
                velocity = model.denoiser(*args, t=times)[0][0]
            else:
                model.denoiser.encode(*args, t=times)
            delta = action_velocity(model, actions, proprio, time)
            if step == 0:
                video = model.euler_step(video, velocity, dt)
            actions = model.euler_step(actions, delta, dt)
        return None, actions
    finally:
        for tower in towers:
            cache = getattr(tower, '_action_projection_cache', None)
            if cache is not None:
                cache.close()
            tower._action_projection_cache = tower._target_chunk = tower._target_taps = tower._target_rope = None
            tower._target_encoder_calls = 0
            tower.core.tap_features, tower.core.tap_block0_input = [], None
            tower._prefix_key_values, tower._prefix_taps, tower._prefix_embedding = [], {}, None
