from __future__ import annotations
import numpy as np
import torch
from scipy.spatial.transform import Rotation

def proprio20(pose16):
    poses = np.asarray(pose16, dtype=np.float32)
    arms = []
    for lo in (0, 8):
        pose = poses[..., lo:lo + 8]
        q = pose[..., 3:7]
        q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-08)
        w, x, y, z = (q[..., 0], q[..., 1], q[..., 2], q[..., 3])
        matrix = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1).reshape(*q.shape[:-1], 3, 3)
        rot6 = np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1)
        arms.append(np.concatenate([pose[..., :3], rot6, pose[..., 7:8]], axis=-1).astype(np.float32))
    return np.concatenate(arms, axis=-1).astype(np.float32)

def normalized_proprio(pose16, stats):
    p = proprio20(pose16)
    return (p - stats['p_mean'].astype(np.float32)) / np.maximum(stats['p_std'].astype(np.float32), np.float32(1e-06))

def unpack_actions(packed, depth, stats):
    values = packed.detach().cpu().numpy().astype(np.float32).reshape(6, 4, 20)
    rows = [values[k, f] for k in range(6) for f in range(4) if not (depth == 0 and k == 0 and (f > 0))]
    out = np.stack(rows, axis=0).astype(np.float32)
    dims = np.array([0, 1, 2, 9, 10, 11, 12, 19])
    lo = stats['a_q01'][dims].astype(np.float32)
    hi = stats['a_q99'][dims].astype(np.float32)
    out[..., dims] = (out[..., dims] + 1.0) / 2.0 * (hi - lo) + lo
    return out.astype(np.float32)

def robot_commands(relative, current_pose16):
    anchors = []
    for arm in (0, 1):
        pose = np.asarray(current_pose16[8 * arm:8 * arm + 8], dtype=np.float64)
        anchors.append((pose[:3], Rotation.from_quat(pose[3:7][[1, 2, 3, 0]]).as_matrix()))
    poses, grips = ([], [])
    for row in relative:
        pair, grip = ([], [])
        for arm in (0, 1):
            offset = arm * 10
            xyz, anchor_rotation = anchors[arm]
            c0 = row[offset + 3:offset + 6].astype(np.float64)
            c1 = row[offset + 6:offset + 9].astype(np.float64)
            c0 = c0 / (np.linalg.norm(c0) + 1e-08)
            c1 = c1 - np.dot(c0, c1) * c0
            c1 = c1 / (np.linalg.norm(c1) + 1e-08)
            rotation = np.stack([c0, c1, np.cross(c0, c1)], axis=1) @ anchor_rotation
            absolute = row[offset:offset + 3].astype(np.float64) + xyz
            pair.append(np.concatenate([absolute, rotation.reshape(-1)]).astype(np.float32))
            grip.append(row[offset + 9])
        poses.append(pair)
        grips.append(grip)
    return {'pose': torch.from_numpy(np.asarray(poses, dtype=np.float32)), 'grip': torch.from_numpy(np.asarray(grips, dtype=np.float32)), 'timestamp': torch.tensor([float(i * (1.0 / 15.0)) for i in range(len(relative))], dtype=torch.float64)}
