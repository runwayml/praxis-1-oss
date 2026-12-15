"""Time-splittable, full-history policy adapter for the response benchmark.

The model, prefix runner, two-step sampler, random draw order, pose processing,
and command conversion are the dev baseline implementations.  This adapter
schedules encoder prefill before the final image arrives and returns device
actions before the ordinary CPU command conversion.  Proprio normalization
and upload belong inside the response interval, after the final image arrives.

No method synchronizes the accelerator: the benchmark owns all timed boundary
synchronizations.  Noise generation and its upload remain inside ``sample``.
"""

import numpy as np
import torch

from praxis.aws_trainium.model import contract
from praxis.aws_trainium.model.engine import EngineRequestContext
from praxis.aws_trainium.model.architecture import stream


class ResponsePolicy:
    """Single-use prepared requests with exactly three history chunks."""

    depth = 3

    def __init__(self, factory, *, source_stream=None):
        self.model = factory.model
        self.text = factory.text
        self.runner = factory.encoder_preparation
        self.source = stream if source_stream is None else source_stream
        self.stats = self.source.numpy_stats()
        self._clear()

    def _clear(self):
        self.context = None
        self.known_prefix = None
        self.encoder_state = None
        self.proprio = None
        self.current_pose = None
        self.actions = None
        self.sampled = False
        self.failed = False

    def reset(self):
        """Release an unused prefix or completed request before another one."""
        self.runner.discard()
        self._clear()

    discard = reset

    def _bind(self, request_context):
        if (not isinstance(request_context, EngineRequestContext)
                or type(request_context.sequence_id) is not int
                or request_context.sequence_id < self.depth
                or request_context.seed != contract.SEED
                or request_context.predict_video):
            raise ValueError('Expected seed1234 actions-only depth3 request context')
        if self.failed or self.sampled:
            raise RuntimeError('Reset the completed or failed response policy first')
        if self.context is not None and request_context != self.context:
            raise RuntimeError('Response preparation belongs to another request')
        self.context = request_context

    @staticmethod
    def _validate_packed(value, frames):
        expected = (1, contract.PACKED_LATENT_CHANNELS, frames,
                    contract.LATENT_HEIGHT, contract.LATENT_WIDTH)
        if (not isinstance(value, torch.Tensor)
                or value.device.type != 'cpu'
                or value.dtype != torch.bfloat16
                or tuple(value.shape) != expected
                or value.layout != torch.strided
                or not value.is_contiguous()
                or value.requires_grad
                or not bool(torch.isfinite(value).all())):
            raise ValueError('Expected finite contiguous packed CPU BF16 history')

    @torch.inference_mode()
    def prefill(self, known_prefix_cpu, request_context):
        """Prepare the encoder from the known 45 images (12 packed frames)."""
        self._bind(request_context)
        if self.encoder_state is not None or self.known_prefix is not None:
            raise RuntimeError('Encoder prefix was already prepared')
        frames = (self.depth - 1) * contract.CHUNK_FRAMES
        self._validate_packed(known_prefix_cpu, frames)
        # Own the checksum input: later VAE work must not mutate this snapshot.
        self.known_prefix = known_prefix_cpu.detach().clone()
        try:
            self.encoder_state = self.runner.prepare(
                self.known_prefix, depth=self.depth,
                request_context=self.context)
            if self.encoder_state is None:
                raise RuntimeError('Encoder prefix preparation unexpectedly declined')
        except BaseException:
            self.failed = True
            self.runner.discard()
            raise

    prepare_prefix = prefill

    @torch.inference_mode()
    def setup(self, boundary_poses, request_context=None):
        """Normalize/upload baseline boundaries at offsets 0, 21, 45, 69.

        ``boundary_poses`` is [4,16] FP32, with its final row the pose at the
        prediction boundary.  The VAE history itself ends one image earlier.
        Call this inside the timed response so current-pose copies are charged.
        """
        if request_context is not None:
            self._bind(request_context)
        elif self.context is None or self.failed or self.sampled:
            raise RuntimeError('Bind a live request before proprio preparation')
        if self.proprio is not None:
            raise RuntimeError('Proprio was already prepared')
        if isinstance(boundary_poses, torch.Tensor):
            if boundary_poses.device.type != 'cpu' or boundary_poses.requires_grad:
                raise ValueError('Boundary poses must be owned CPU values')
            boundary_poses = boundary_poses.numpy()
        rows = np.asarray(boundary_poses)
        if (rows.shape != (self.depth + 1, 16)
                or rows.dtype != np.float32 or not np.isfinite(rows).all()):
            raise ValueError('Expected four finite FP32 pose16 boundary rows')
        rows = rows.copy()
        self.current_pose = rows[-1].copy()
        normalized = np.ascontiguousarray(
            self.source.normalized_proprio(rows, self.stats))
        self.proprio = torch.from_numpy(normalized).to(self.text.device)

    # Compatibility alias; the response benchmark calls setup inside response.
    early_setup = setup

    @torch.inference_mode()
    def sample(self, full_history_cpu, request_context=None):
        """Return actions on the model device after the unchanged two steps."""
        if request_context is not None:
            self._bind(request_context)
        if (self.context is None or self.failed or self.sampled
                or self.encoder_state is None or self.proprio is None):
            raise RuntimeError('A fresh encoder prefix and proprio are required')
        try:
            frames = contract.CHUNK_FRAMES
            self._validate_packed(full_history_cpu, self.depth * frames)
            prefix = full_history_cpu[:, :, :(self.depth - 1) * frames].contiguous()
            if not torch.equal(prefix.reshape(-1).view(torch.uint8),
                               self.known_prefix.reshape(-1).view(torch.uint8)):
                raise RuntimeError('Completed VAE history changed the prepared prefix')
            # Match the current baseline: slice on host before each upload,
            # avoiding separate eager device copy programs for latent slices.
            references = [full_history_cpu[:, :, :1].contiguous()] + [
                full_history_cpu[:, :, k * frames:(k + 1) * frames].contiguous()
                for k in range(self.depth)]
            references = [value.to(self.text.device) for value in references]
            with self.runner.use(self.encoder_state, references,
                                 request_context=self.context):
                video, actions = self.source.predict_chunk(
                    self.model, self.text, references, self.proprio,
                    seed=self.context.seed + self.context.sequence_id,
                    predict_video=False)
            if video is not None:
                raise RuntimeError('Actions-only sampler returned video')
            if (not isinstance(actions, torch.Tensor)
                    or actions.device != self.text.device
                    or tuple(actions.shape) != contract.ACTIONS_SHAPE):
                raise RuntimeError('Sampler actions left the model device or changed shape')
            self.actions = actions
            self.sampled = True
            return actions
        except BaseException:
            self.failed = True
            self.runner.discard()
            raise
        finally:
            self.encoder_state = None

    @torch.inference_mode()
    def convert(self, actions):
        """Run baseline CPU output/robot-command conversion outside response."""
        if not self.sampled or self.failed or actions is not self.actions:
            raise RuntimeError('Conversion requires this request\'s returned actions')
        relative = self.source.unpack_actions(actions, self.depth, self.stats)
        return dict(
            chunk_id=self.context.sequence_id, depth=self.depth,
            actions=actions.detach().cpu(),
            relative_actions=torch.from_numpy(relative),
            commands=self.source.robot_commands(relative, self.current_pose),
            video_latents=None)
