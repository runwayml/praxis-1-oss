"""Request-time bimanual observation normalization.

The incoming row is two ``[xyz, quaternion_wxyz, grip]`` arms. Proprio is
absolute in each arm's world frame, unlike the relative action output. The
golden codec contains the effective (already floored) statistics.
"""
from collections.abc import Mapping

import numpy as np
import torch


def _array(value, name, shape):
    if isinstance(value, torch.Tensor):
        if value.device.type != 'cpu' or not value.is_floating_point():
            raise ValueError(f'{name} must be a CPU floating-point tensor')
        value = value.detach().float().numpy()
    out = np.asarray(value, dtype=np.float32)
    if out.shape != shape or not np.isfinite(out).all():
        raise ValueError(f'{name} must be finite with shape {shape}')
    return out


def _rotation(q):
    # Keep the source's float32 arithmetic and epsilon, including operation
    # order. scipy's float64 quaternion normalization does not match it.
    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-8)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        1 - 2 * (y * y + z * z),
        2 * (x * y - w * z),
        2 * (x * z + w * y),
        2 * (x * y + w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z - w * x),
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        1 - 2 * (x * x + y * y),
    ], axis=-1).reshape(*q.shape[:-1], 3, 3)


def validate_codec_identity(codec, identity=None):
    expected = ({'pair': 'actions', 'grammar': 'relative-observation-world', 'codec': 'q01q99'}
                if identity is None else dict(identity))
    if (set(expected) != {'pair', 'grammar', 'codec'}
            or any(not isinstance(value, str) or not value for value in expected.values())
            or any(type(codec.get(key)) is not str or codec[key] != value
                   for key, value in expected.items())):
        raise ValueError('Codec identity does not match the external contract')


def normalize_proprio(boundary_poses16, *, codec: Mapping, codec_identity=None) -> torch.Tensor:
    """Convert actual boundary observations to CPU float32 ``[N, 20]``.

Call this when the request's current pose arrives, then bind the result as
``sampler_proprio`` for ``overlap.run_expert``. This never reads stored sampler
proprio. Historical boundary rows and the newest row use the same conversion.
The input and codec are not mutated. Mean/std normalization is not clipped;
optional proprio q01/q99 bounds use the training codec's clipped affine.
"""
    validate_codec_identity(codec, codec_identity)
    if tuple(codec.get('layout', ())) != ('pose', 'grip', 'pose', 'grip'):
        raise ValueError('Expected bimanual pose/grip codec layout')
    shape = tuple(boundary_poses16.shape) if hasattr(boundary_poses16, 'shape') else np.shape(boundary_poses16)
    if len(shape) != 2 or shape[0] < 1 or shape[1] != 16:
        raise ValueError('boundary_poses16 must have shape [N, 16] with N >= 1')
    poses = _array(boundary_poses16, 'boundary_poses16', shape)
    dims = np.asarray(codec.get('prop_dims'))
    if (dims.ndim != 1 or not np.issubdtype(dims.dtype, np.integer)
            or np.any(dims < 0) or np.any(dims >= 20)
            or len(np.unique(dims)) != len(dims)):
        raise ValueError('codec prop_dims must be distinct indices in [0, 20)')
    dims = dims.astype(np.int64)
    arms = []
    for offset in (0, 8):
        arm = poses[:, offset:offset + 8]
        rotation = _rotation(arm[:, 3:7])
        arms.append(np.concatenate((arm[:, :3], rotation[:, :, 0],
                                    rotation[:, :, 1], arm[:, 7:8]), axis=-1))
    out = np.concatenate(arms, axis=-1).astype(np.float32)
    lo, hi = codec.get('p_q01'), codec.get('p_q99')
    if (lo is None) != (hi is None):
        raise ValueError('codec p_q01 and p_q99 must both be present or both absent')
    if lo is not None:
        lo = _array(lo, 'codec p_q01', (20,))
        hi = _array(hi, 'codec p_q99', (20,))
        if np.any(hi[dims] <= lo[dims]):
            raise ValueError('codec p_q99 must exceed p_q01 on prop_dims')
        out[:, dims] = np.clip(2.0 * (out[:, dims] - lo[dims])
                              / (hi[dims] - lo[dims] + np.float32(1e-8)) - 1.0, -1, 1)
    else:
        mean = _array(codec['p_mean'], 'codec p_mean', (20,))
        std = _array(codec['p_std'], 'codec p_std', (20,))
        if np.any(std[dims] <= 0):
            raise ValueError('codec p_std must be positive on prop_dims')
        out[:, dims] = (out[:, dims] - mean[dims]) / std[dims]
    if not np.isfinite(out).all():
        raise ValueError('Proprio conversion produced nonfinite values')
    return torch.from_numpy(out)
