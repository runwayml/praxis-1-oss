"""Build streaming windows from the benchmark's existing observation assets."""
import sys

from praxis.aws_trainium.model import contract
from praxis.aws_trainium.model.streaming_protocol import CHUNKS, FIRST_CHUNK, FRAME_ADVANCE, WINDOW_FRAMES


def configure_text_contract(tokens):
    """Set cached text geometry before importing/constructing model modules.

    Architecture modules capture geometry in imports and model state. Changing
    it afterward requires a fresh process; repeating the current geometry is
    harmless and is allowed during worker startup.
    """
    if type(tokens) is not int or tokens < 1:
        raise ValueError('Cached text must have at least one token')
    global_tokens = (contract.REGISTER_TOKENS + tokens
                     + contract.LATENT_HEIGHT * contract.LATENT_WIDTH)
    geometry = dict(TEXT_TOKENS=tokens, TEXT_SHAPE=(1, tokens, contract.TEXT_DIM),
                    ENCODER_GLOBAL_TOKENS=global_tokens,
                    ENCODER_SOURCE_TOKENS=global_tokens + (
                        contract.SOURCE_HISTORY_SLOTS + contract.SOURCE_FUTURE_SLOTS
                    ) * contract.CHUNK_TOKENS)
    if all(getattr(contract, name) == value for name, value in geometry.items()):
        return
    imported = sorted(name for name, module in tuple(sys.modules.items())
                      if module is not None and name.startswith('praxis.aws_trainium.model.architecture.'))
    if imported:
        raise RuntimeError('Configure cached text geometry before importing model architecture; '
                           'changing it now requires a fresh process. Already imported: '
                           + ', '.join(imported))
    for name, value in geometry.items():
        setattr(contract, name, value)


def build_streaming_requests(payload):
    """Stops69/93/117/141/165, with the final image withheld from ingestion.

    As in the native replay, observation0 is an anchor-only request. The first
    history contributes21 images, then each observation contributes24; its
    last pose is the boundary pose. Images at the boundary itself are excluded.
    """
    import torch

    if not isinstance(payload, dict):
        raise ValueError('Expected an input mapping')
    text = payload.get('text')
    if (not isinstance(text, torch.Tensor) or text.ndim != 3
            or text.shape[0] != 1 or text.shape[1] < 1 or text.shape[2] != contract.TEXT_DIM
            or text.dtype != torch.bfloat16 or text.device.type != 'cpu'
            or not bool(torch.isfinite(text).all())):
        raise ValueError('Expected finite CPU BF16 cached text [1,tokens,2048]')
    observations = payload.get('observations')
    if not isinstance(observations, (list, tuple)) or len(observations) <= CHUNKS[-1]:
        raise ValueError('Streaming timing requires at least eight ordered observations')
    for observation in observations[:CHUNKS[-1] + 1]:
        if not isinstance(observation, dict):
            raise ValueError('Expected observation mappings')
        for name, shape, dtype in (('frames', contract.FRAMES_SHAPE, torch.uint8),
                                   ('poses', contract.POSES_SHAPE, torch.float32)):
            value = observation.get(name)
            if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                    or value.dtype != dtype or value.device.type != 'cpu'
                    or value.layout != torch.strided or not bool(torch.isfinite(value).all())):
                raise ValueError('Invalid observation ' + name)
    frames = poses = None
    requests = []
    for chunk, observation in enumerate(observations[1:CHUNKS[-1] + 1], 1):
        count = 21 if frames is None else FRAME_ADVANCE
        new_frames = observation['frames'][-(count + 1):-1]
        new_poses = observation['poses'][-(count + 1):-1]
        frames = new_frames.clone() if frames is None else torch.cat((frames, new_frames))[-WINDOW_FRAMES:]
        poses = new_poses.clone() if poses is None else torch.cat((poses, new_poses))[-WINDOW_FRAMES:]
        if chunk < FIRST_CHUNK:
            continue
        stop = WINDOW_FRAMES + FRAME_ADVANCE * (chunk - FIRST_CHUNK)
        boundaries = torch.cat((poses[[0, 21, 45]], observation['poses'][-1:])).contiguous()
        window = frames.contiguous().clone()  # Owned frame-major TCHW for rank-local crops.
        requests.append(dict(chunk=chunk, stop=stop, window=window,
            boundary_poses=boundaries, observed_rows=[stop - WINDOW_FRAMES, stop], final_observed_row=stop - 1))
    return requests
