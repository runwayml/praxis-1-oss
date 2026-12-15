from dataclasses import dataclass
import torch

from .contract import FRAMES_SHAPE, POSES_SHAPE, SEED


@dataclass(frozen=True)
class EngineRequestContext:
    session_id: str
    sequence_id: int
    seed: int = SEED
    predict_video: bool = False


def _clone_output(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _clone_output(item) for key, item in value.items()}
    return value


def predict_owned(policy, snapshotter, request, context):
    if request['session_id'] != context.session_id or request['sequence_id'] != context.sequence_id:
        raise RuntimeError('Unexpected fixed observation identity')
    frames = snapshotter(request)
    poses = request['poses'].detach().clone(memory_format=torch.contiguous_format)
    if frames is None:
        if getattr(policy, 'role', None) != 'policy':
            raise ValueError('VAE workers require owned observation frames')
    elif frames.shape != FRAMES_SHAPE or frames.dtype != torch.uint8 or frames.device.type != 'cpu' or not frames.is_contiguous():
        raise ValueError('Invalid owned observation frames')
    if poses.shape != POSES_SHAPE or poses.dtype != torch.float32 or poses.device.type != 'cpu' or not torch.isfinite(poses).all():
        raise ValueError('Invalid owned observation poses')
    result = _clone_output(policy.predict_with_context(frames, poses, request_context=context))
    result.update(session_id=context.session_id, sequence_id=context.sequence_id)
    return result
