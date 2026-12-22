"""Observed-pixel windows for the pinned policy contiguous bimanual stream.

The first request uses its current camera row as an anchor. Later requests
append executed rows, excluding the current boundary row: 21 rows first, then
24. The retained 21/45/69-row window is encoded afresh after its start moves.
Row IDs here are positions on the canonical 15 Hz observation grid.
"""
from dataclasses import dataclass

import torch

CAMERA_VIEWS = ('top_left', 'wrist_left', 'wrist_right')


def compose_camera_canvas(views):
    """Pinned policy fit_frames_row for three equally sized decoded RGB views.

    Inputs are numpy uint8 [T,H,W,3]; output is CPU uint8 [T,3,H,1248].
    The source uses fit416 followed by a centre trim to the 32-pixel grid,
    without an aspect-crop or an upscale. Already client-fitted JPEGs only
    require the centre trim (260 -> 256, or 312 -> 288).
    """
    import numpy as np
    arrays = [views[name] for name in CAMERA_VIEWS]
    if any(not isinstance(array, np.ndarray) or array.dtype != np.uint8
           or array.ndim != 4 or array.shape[-1] != 3 for array in arrays):
        raise ValueError('Expected three decoded uint8 RGB view stacks')
    if len({tuple(array.shape) for array in arrays}) != 1 or not arrays[0].shape[0]:
        raise ValueError('policy bimanual views must have equal nonempty geometry')
    _, height, width, _ = arrays[0].shape
    rh, rw = min(height, 416, height * 416 // width), min(width, 416, width * 416 // height)
    tile_h, tile_w = rh // 32 * 32, rw // 32 * 32
    if tile_h not in (256, 288) or tile_w != 416:
        raise ValueError('Views do not compose to the policy 256|288 by 1248 canvas')
    top, left = (rh - tile_h) // 2, (rw - tile_w) // 2
    tiles = []
    for array in arrays:
        value = torch.from_numpy(np.ascontiguousarray(array)).permute(0, 3, 1, 2)
        if (height, width) != (rh, rw):
            value = torch.cat([torch.nn.functional.interpolate(
                chunk.float(), size=(rh, rw), mode='bilinear', align_corners=False,
                antialias=True) for chunk in value.split(32)])
            value = value.round().clamp(0, 255).to(torch.uint8)
        tiles.append(value[..., top:top + tile_h, left:left + tile_w])
    return torch.cat(tiles, dim=-1).contiguous()


def decode_camera_jpeg_row(blobs):
    """Decode the three received JPEG byte strings and compose one real row."""
    import io
    import numpy as np
    from PIL import Image
    views = {}
    for view in CAMERA_VIEWS:
        blob = blobs[view]
        if not isinstance(blob, (bytes, bytearray, memoryview)) or not len(blob):
            raise ValueError('Expected nonempty received JPEG bytes for each bimanual view')
        with Image.open(io.BytesIO(blob)) as image:
            views[view] = np.array(image.convert('RGB'), copy=True)[None]
    return compose_camera_canvas(views)


class JPEGRowStore:
    """Read golden wire_jpeg bytes only; no stored image or latent substitution."""
    def __init__(self, path):
        import numpy as np
        with np.load(path, allow_pickle=False) as archive:
            self.data = {view: archive[view + '_data'] for view in CAMERA_VIEWS}
            lengths = {view: archive[view + '_lens'] for view in CAMERA_VIEWS}
        if len({len(value) for value in lengths.values()}) != 1:
            raise ValueError('JPEG view archives have different row counts')
        self.offsets = {}
        for view in CAMERA_VIEWS:
            data, sizes = self.data[view], lengths[view]
            if (data.dtype != np.uint8 or data.ndim != 1 or sizes.ndim != 1
                    or not np.issubdtype(sizes.dtype, np.integer) or np.any(sizes <= 0)
                    or int(sizes.sum()) != len(data)):
                raise ValueError('Invalid packed JPEG view archive')
            self.offsets[view] = np.concatenate(([0], np.cumsum(sizes)))
        self.rows = len(lengths[CAMERA_VIEWS[0]])

    def __len__(self):
        return self.rows

    def row(self, index):
        if type(index) is not int or not 0 <= index < self.rows:
            raise IndexError('JPEG row is outside the recorded episode')
        return {view: self.data[view][self.offsets[view][index]:
                                     self.offsets[view][index + 1]].tobytes()
                for view in CAMERA_VIEWS}


def _capacity(max_context_chunks):
    if type(max_context_chunks) is not int or max_context_chunks not in (1, 2, 3):
        raise ValueError('policy context must be 1, 2 or 3 chunks')
    return 21 + 24 * (max_context_chunks - 1)


def retained_rows(previous, stack_rows, *, call_index, max_context_chunks):
    """Return retained executed rows; the first call has no clean history."""
    capacity = _capacity(max_context_chunks)
    stack_rows = tuple(int(row) for row in stack_rows)
    previous = tuple(int(row) for row in previous)
    if type(call_index) is not int or call_index < 0 or not stack_rows:
        raise ValueError('Expected a nonnegative call and a nonempty observation stack')
    if call_index == 0:
        if previous:
            raise ValueError('First call cannot retain history from another session')
        return ()
    need = 21 if call_index == 1 else 24
    if len(stack_rows) < need + 1:
        raise ValueError('Observation stack does not contain the executed interval')
    executed = stack_rows[-need - 1:-1]
    if any(right != left + 1 for left, right in zip(executed, executed[1:])):
        raise ValueError('Executed rows must be contiguous on the observation grid')
    if stack_rows[-1] != executed[-1] + 1:
        raise ValueError('Current boundary must follow the last executed row')
    if previous and executed[0] != previous[-1] + 1:
        raise ValueError('Executed interval does not continue this session')
    if call_index > 1 and not previous:
        raise ValueError('Later calls require retained history')
    return (previous + executed)[-capacity:]


def validate_canvas(frames):
    if (not isinstance(frames, torch.Tensor) or frames.device.type != 'cpu'
            or frames.dtype != torch.uint8 or frames.ndim != 4
            or frames.shape[0] < 1 or frames.shape[1] != 3
            or frames.shape[2] not in (256, 288) or frames.shape[3] != 1248):
        raise ValueError('Expected CPU uint8 composed canvas [T,3,256|288,1248]')


@dataclass(frozen=True)
class PolicyFrameWindow:
    frames: torch.Tensor
    row_ids: tuple[int, ...]
    depth: int
    boundary_row: int
    boundary_poses16: torch.Tensor | None = None

    def __post_init__(self):
        validate_canvas(self.frames)
        expected = 1 if self.depth == 0 else 21 + 24 * (self.depth - 1)
        if (type(self.depth) is not int or self.depth not in range(4)
                or len(self.row_ids) != expected or self.frames.shape[0] != expected):
            raise ValueError('Pixel window and policy context depth disagree')
        if self.boundary_poses16 is not None:
            poses = self.boundary_poses16
            if (poses.device.type != 'cpu' or poses.shape != (self.depth + 1, 16)
                    or not poses.is_floating_point() or not torch.isfinite(poses).all()):
                raise ValueError('Expected finite CPU boundary poses [depth+1,16]')

    @property
    def final_required_row(self):
        return self.row_ids[-1]

    @property
    def anchor_row(self):
        return self.row_ids[0]

    @property
    def prefix(self):
        return self.frames[:-1]

    @property
    def final_frame(self):
        return self.frames[-1:]


class PolicyFrameStream:
    """One session's owned decoded canvases, independent of any stored latents."""

    def __init__(self, max_context_chunks=1):
        self.capacity = _capacity(max_context_chunks)
        self.max_context_chunks = max_context_chunks
        self.call_index = 0
        self.rows = ()
        self.frames = self.poses = None
        self.last_boundary = None

    def push(self, frames, row_ids, *, poses16=None):
        validate_canvas(frames)
        rows = tuple(int(row) for row in row_ids)
        if len(rows) != frames.shape[0]:
            raise ValueError('Every canvas must have an observation row ID')
        if poses16 is not None and (not isinstance(poses16, torch.Tensor)
                or poses16.device.type != 'cpu' or poses16.shape != (len(rows), 16)
                or not poses16.is_floating_point() or not torch.isfinite(poses16).all()):
            raise ValueError('Expected finite CPU pose16 values for the observation stack')
        if self.call_index and ((poses16 is None) != (self.poses is None)):
            raise ValueError('Pose availability cannot change within a session')
        selected = retained_rows(self.rows, rows, call_index=self.call_index,
                                 max_context_chunks=self.max_context_chunks)
        if self.call_index == 0:
            window = PolicyFrameWindow(frames[-1:].clone(), (rows[-1],), 0, rows[-1],
                                   None if poses16 is None else poses16[-1:].clone())
            # Remember whether this session carries poses before its first append.
            retained_frames = frames[:0].clone()
            retained_poses = None if poses16 is None else poses16[:0].clone()
        else:
            need = 21 if self.call_index == 1 else 24
            if rows[-need - 1] != self.last_boundary:
                raise ValueError('Executed interval must begin at the preceding boundary')
            incoming = frames[-need - 1:-1]
            if incoming.shape[1:] != self.frames.shape[1:]:
                raise ValueError('Canvas geometry cannot change within a session')
            retained_frames = torch.cat((self.frames, incoming))[-self.capacity:].contiguous()
            retained_poses = None
            if poses16 is not None:
                retained_poses = torch.cat((self.poses, poses16[-need - 1:-1]))[-self.capacity:]
            depth = 1 + (len(selected) - 21) // 24
            boundaries = None if retained_poses is None else torch.cat((
                retained_poses[[0, 21, 45][:depth]], poses16[-1:]))
            window = PolicyFrameWindow(retained_frames, selected, depth, rows[-1], boundaries)
        self.rows, self.frames, self.poses = selected, retained_frames, retained_poses
        self.last_boundary = rows[-1]
        self.call_index += 1
        return window
