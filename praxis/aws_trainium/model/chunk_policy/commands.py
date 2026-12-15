"""CPU decoding for contiguous, unsmoothed bimanual action chunks at 15 Hz.

The external codec supplies quantile bounds and identity; operation order
preserves the reference wire conversion.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
import torch


_ROW_DIMS = (0, 1, 2, 9, 10, 11, 12, 19)


def _float32_array(value: Any, name: str, shape: tuple[int, ...]) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        if not value.is_floating_point():
            raise ValueError(f"{name} must be floating point")
        value = value.detach().to(device="cpu", dtype=torch.float32).numpy()
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite with shape {shape}, got {array.shape}")
    return array.copy()


def _bounds(codec: Mapping[str, Any], codec_identity=None) -> tuple[np.ndarray, np.ndarray]:
    from praxis.aws_trainium.model.streaming_vae.proprio import validate_codec_identity
    validate_codec_identity(codec, codec_identity)
    if tuple(codec.get("layout", ())) != ("pose", "grip", "pose", "grip"):
        raise ValueError("Bimanual codec layout must be pose/grip/pose/grip")
    if tuple(codec.get("row_dims", ())) != _ROW_DIMS:
        raise ValueError("Bimanual codec row_dims must normalize xyz and grip only")
    lo = _float32_array(codec["q01"], "codec q01", (20,))
    hi = _float32_array(codec["q99"], "codec q99", (20,))
    if np.any(hi <= lo):
        raise ValueError("codec q99 bounds must be greater than q01")
    return lo, hi


def _rotation(rot6d: np.ndarray) -> np.ndarray:
    # Keep the serve's float64 operation order and epsilon. The training eval
    # helper instead uses max(norm, 1e-9), which does not reproduce wire output.
    a0 = rot6d[:3].astype(np.float64)
    a1 = rot6d[3:6].astype(np.float64)
    c0 = a0 / (np.linalg.norm(a0) + 1e-8)
    a1 = a1 - np.dot(c0, a1) * c0
    c1 = a1 / (np.linalg.norm(a1) + 1e-8)
    return np.stack([c0, c1, np.cross(c0, c1)], axis=1)


def add_wire_outputs(
    result: Mapping[str, Any], inputs: Mapping[str, Any], *,
    codec: Mapping[str, Any], chunk: int | None = None, codec_identity=None,
) -> dict[str, Any]:
    """Add decoded rows and wire tensors to a sampler result, without mutation.

    ``pred_actions_norm`` must contain the final target chunk, shape (1, 6, 80).
    Window depth comes from ``sampler_x0``: depth zero owns the anchor latent
    and emits 21 rows; positive depth emits 24. This is the reference serve's
    rule, independent of RNG seeds. Optional ``chunk`` checks the external
    golden session index (MCC >= 1), preventing accidental first-call padding.

    ``pose16_now`` is the current observed pose in each arm's world frame;
    it must agree with the last of ``boundary_poses16``. Returned CPU tensors
    match the golden capture's names and dtypes, including float64 timestamps.
    """
    lo, hi = _bounds(codec, codec_identity)
    shape = tuple(inputs["sampler_x0"].shape)
    if len(shape) != 5 or shape[:2] != (1, 192) or shape[2] < 6 or shape[2] % 6:
        raise ValueError(f"sampler_x0 must contain whole six-latent chunks, got {shape}")
    depth = shape[2] // 6 - 1
    if chunk is not None:
        if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 0:
            raise ValueError("chunk must be a nonnegative integer")
        if (chunk == 0) != (depth == 0) or depth > chunk:
            raise ValueError("chunk index and sampler window depth disagree")
    anchors = _float32_array(inputs["boundary_poses16"], "boundary_poses16", (depth + 1, 16))
    anchor = _float32_array(inputs["pose16_now"], "pose16_now", (16,))
    if not np.array_equal(anchors[-1], anchor):
        raise ValueError("pose16_now does not equal the last window boundary pose")
    tok = _float32_array(result["pred_actions_norm"], "pred_actions_norm", (1, 6, 80))[0]
    if depth == 0:
        rows = np.concatenate([tok[0, :20][None], tok[1:].reshape(20, 20)], axis=0)
    else:
        rows = tok.reshape(24, 20)
    dims = np.asarray(_ROW_DIMS)
    clipped = rows.copy()
    clipped[:, dims] = np.clip(clipped[:, dims], -1.0, 1.0)
    denorm = clipped.copy()
    denorm[:, dims] = (denorm[:, dims] + 1.0) / 2.0 * (hi[dims] - lo[dims]) + lo[dims]
    wire_rows = denorm.copy()
    wire_rows[:, [9, 19]] = np.clip(wire_rows[:, [9, 19]], 0.0, 1.0)
    out = dict(result)
    out.update({
        "actions_norm_rows": torch.from_numpy(rows),
        "actions_norm_rows_clipped": torch.from_numpy(clipped),
        "actions_denorm_rel20": torch.from_numpy(denorm),
        "wire_anchor_pose16": torch.from_numpy(anchor),
        "wire_timestamp": torch.tensor([float(t * (1.0 / 15.0)) for t in range(len(rows))],
                                       dtype=torch.float64),
    })
    for i, side in enumerate(("left", "right")):
        a8 = anchor[8 * i:8 * i + 8].astype(np.float64)
        if np.linalg.norm(a8[3:7]) == 0:
            raise ValueError(f"{side} anchor has a zero quaternion")
        anchor_rotation = Rotation.from_quat(a8[[4, 5, 6, 3]]).as_matrix()
        offset = i * 10
        poses = []
        for row in wire_rows:
            xyz = row[offset:offset + 3].astype(np.float64) + a8[:3]
            rotation = _rotation(row[offset + 3:offset + 9]) @ anchor_rotation
            poses.append(np.concatenate([xyz, rotation.reshape(-1)]).astype(np.float32))
        out[f"wire_pose12_{side}"] = torch.from_numpy(np.stack(poses))
        out[f"wire_grip_{side}"] = torch.from_numpy(wire_rows[:, offset + 9].copy())
    return out
