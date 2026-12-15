"""Trained causal encoder adapters for policy observed-pixel idle preparation.

This preserves the native source_fp16 encoder and its strict encoder/conv1
checkpoint mapping. It changes the permitted height and streaming schedule;
it does not load or substitute golden latents. VAE accuracy must be qualified
against the separate policy VAE oracle before end-to-end results are accepted.
"""
import torch

from praxis.aws_trainium.model.neuron.frame_upload import _normalize_frames
from praxis.aws_trainium.model.neuron.vae import FrameWindow, NeuronCausalVAE
from praxis.aws_trainium.model.neuron.vae_parallel import CompiledWidthChunk, WidthParallelChunk
from .frames import validate_canvas


def _height(pixel_height):
    if type(pixel_height) is not int or pixel_height not in (256, 288):
        raise ValueError('policy canvas height must be 256 or 288')
    return pixel_height


class PolicyNeuronCausalVAE(NeuronCausalVAE):
    pixel_height = 256

    @classmethod
    def load(cls, checkpoint, *, device='neuron:0', pixel_height=256):
        _height(pixel_height)
        result = super().load(checkpoint, device=device)
        result.pixel_height = pixel_height
        return result

    def _validate_pixels(self, pixels):
        if (not isinstance(pixels, FrameWindow) or len(pixels) < 1
                or any(segment.device != self.device or segment.dtype != torch.float32
                       or tuple(segment.shape[1:3]) != (3, self.pixel_height)
                       for segment in pixels.segments)):
            raise ValueError('Expected uploaded normalized FP32 policy rank-local frames')


class _PolicyChunkGeometry:
    def _validate_chunk(self, pixels, *, allowed_frames=(1, 4)):
        begin, end = self.plan.pixel_span
        if (not isinstance(pixels, torch.Tensor) or pixels.ndim != 4
                or tuple(pixels.shape[1:]) != (3, self.pixel_height, end - begin)
                or pixels.dtype != torch.float32 or not pixels.is_contiguous()
                or pixels.requires_grad or pixels.shape[0] not in allowed_frames):
            raise ValueError('Expected normalized policy rank-local T1/T4 FP32 pixels')


class PolicyWidthParallelChunk(_PolicyChunkGeometry, WidthParallelChunk):
    def __init__(self, core, plan, pixel_height):
        super().__init__(core, plan)
        self.pixel_height = _height(pixel_height)


class PolicyCompiledWidthChunk(_PolicyChunkGeometry, CompiledWidthChunk):
    def __init__(self, original, vae, history_norm, compiled):
        super().__init__(original, vae, history_norm, compiled)
        self.pixel_height = vae.pixel_height


def configure_width_parallel(vae, *, tp_rank, gather_fn, compile_backend='neuron'):
    """Install the native TP8 group4 encoder without legacy 69-frame shortcuts."""
    from praxis.aws_trainium.model.architecture.causal_vae import count_conv3d
    from praxis.aws_trainium.model.neuron.history_norm_compile import install_history_norm_compile
    from praxis.aws_trainium.model.neuron.vae_parallel import parallelize_encoder_chunk, frame_major_chunk
    if (not isinstance(vae, PolicyNeuronCausalVAE) or compile_backend != 'neuron'
            or vae.device.type != 'neuron' or vae._chunk is not vae.core
            or vae.precision_recipe != 'source_fp16' or vae.encode_chunk_frames != 4
            or not vae.core.folded_head or vae.core.compute_dtype != torch.float16
            or vae.core.training or any(p.requires_grad for p in vae.core.parameters())
            or vae.cache_slots != count_conv3d(vae.core.encoder)):
        raise ValueError('Require a fresh frozen native policy source_fp16 group4 encoder')
    original = parallelize_encoder_chunk(vae.core, tp_rank=tp_rank,
        gather_fn=gather_fn, compile_backend=compile_backend)
    original = PolicyWidthParallelChunk(original.core, original.plan, vae.pixel_height)
    norm = install_history_norm_compile(vae, compile_backend=compile_backend)

    def chunk(pixels, *feature_cache):
        return vae.core(frame_major_chunk(pixels), *feature_cache)

    compiled = torch.compile(chunk, backend=compile_backend, fullgraph=True, dynamic=False)
    vae._chunk = PolicyCompiledWidthChunk(original, vae, norm, compiled)
    return norm


class PolicyRankFrameUploader:
    """Copy only this width rank's actual uint8 pixels; normalize on device."""
    def __init__(self, *, device, pixel_span, pixel_height, compile_backend='neuron'):
        self.device = torch.device(device)
        self.pixel_height = _height(pixel_height)
        self.pixel_span = tuple(pixel_span)
        begin, end = self.pixel_span
        if not 0 <= begin < end <= 1248 or self.device.type != 'neuron' or compile_backend != 'neuron':
            raise ValueError('Expected a native policy width partition')
        self.normalize = torch.compile(_normalize_frames, backend=compile_backend,
                                       fullgraph=True, dynamic=False)

    def __call__(self, frames):
        from praxis.aws_trainium.model.neuron.guard import native_compute_guard
        validate_canvas(frames)
        if frames.shape[2] != self.pixel_height:
            raise ValueError('Canvas height differs from this compiled encoder')
        begin, end = self.pixel_span
        host = frames[..., begin:end].contiguous()
        with native_compute_guard():
            value = self.normalize(host.to(self.device))
            if (value.device != self.device or value.dtype != torch.float32
                    or value.shape != host.shape or not value.is_contiguous()):
                raise RuntimeError('Invalid native policy frame upload')
            return value


def sampler_latents(encoded, *, depth, anchor=None):
    """Build sampler inputs from an explicitly published T1 anchor and clean VAE.

    The source separately encodes its anchor: its first clean latent is not a
    bitwise substitute. The native group4 encoder publishes its real T1 result
    through PolicyVAEStream.snapshot_prefix(frames=1), before any history groups.
    """
    if type(depth) is not int or depth not in range(4):
        raise ValueError('policy depth must be in [0,3]')
    expected = 1 if depth == 0 else depth * 6
    if (not isinstance(encoded, torch.Tensor) or encoded.device.type != 'cpu'
            or encoded.dtype != torch.bfloat16 or encoded.ndim != 5
            or tuple(encoded.shape[:3]) != (1, 192, expected)
            or encoded.shape[3] not in (8, 9) or encoded.shape[4] != 39
            or not torch.isfinite(encoded).all()):
        raise ValueError('Expected finite packed CPU BF16 policy VAE latents')
    if depth == 0 and anchor is None:
        anchor = encoded
    if (not isinstance(anchor, torch.Tensor) or anchor.device.type != 'cpu'
            or anchor.dtype != torch.bfloat16
            or tuple(anchor.shape) != (1, 192, 1, *encoded.shape[3:])
            or not torch.isfinite(anchor).all()):
        raise ValueError('History requires its explicitly encoded CPU BF16 T1 anchor')
    anchor = anchor.float().contiguous()
    current = torch.zeros((1, 192, 6, *encoded.shape[3:]), dtype=torch.float32)
    x0 = current if depth == 0 else torch.cat((encoded.float(), current), dim=2)
    return dict(sampler_ref=anchor, sampler_x0=x0)


class PolicyVAEStream:
    """Single-use incremental prefix; final-frame work happens in complete().

    In history windows, 17/41/65 frames are encoded before the final required
    frame. The last three available pixels remain on CPU. When the final frame
    arrives we upload a contiguous T4 group and encode it against that cache.
    This avoids a hidden device concatenation and includes all required upload
    work in the response interval. A cold request has no encoded prefix.
    """
    def __init__(self, vae, uploader, *, total_frames):
        if type(total_frames) is not int or total_frames not in (1, 21, 45, 69):
            raise ValueError('Expected a policy 1/21/45/69-row pixel window')
        self.vae, self.uploader, self.total_frames = vae, uploader, total_frames
        self.used = False
        self.prepared = self.uploaded = None
        self.received_frames = self.encoded_frames = 0
        self.pending = torch.empty((0, 3, vae.pixel_height, 1248), dtype=torch.uint8)

    def ingest(self, frames):
        """Advance on real arriving rows; never accept the final required row here."""
        if self.used:
            raise RuntimeError('Prepared policy pixels have already been consumed')
        validate_canvas(frames)
        if (frames.shape[2] != self.vae.pixel_height
                or self.received_frames + len(frames) >= self.total_frames):
            raise ValueError('Ingestion requires a proper prefix of this policy window')
        self.pending = torch.cat((self.pending, frames), dim=0)
        self.received_frames += len(frames)
        try:
            while len(self.pending) >= (1 if self.prepared is None else 4):
                count = 1 if self.prepared is None else 4
                uploaded = FrameWindow((self.uploader(self.pending[:count]),))
                if self.prepared is None:
                    self.prepared = self.vae.prepare(uploaded, total_frames=self.total_frames)
                    self.uploaded = uploaded
                else:
                    self.prepared.extend_prefix(uploaded)
                    self.uploaded = self.uploaded + uploaded
                self.encoded_frames += count
                self.pending = self.pending[count:]
        except BaseException:
            self.close()
            raise

    def snapshot_prefix(self, *, frames=None):
        if self.used or self.prepared is None:
            raise RuntimeError('No live history prefix is available')
        return self.prepared.snapshot_encoded_prefix(
            frames=self.encoded_frames if frames is None else frames)

    def complete(self, final_frame):
        if self.used:
            raise RuntimeError('Prepared policy pixels have already been consumed')
        validate_canvas(final_frame)
        if (final_frame.shape[0] != 1 or final_frame.shape[2] != self.vae.pixel_height):
            raise ValueError('Completion requires one matching final camera row')
        if self.received_frames != self.total_frames - 1:
            raise RuntimeError('The observed prefix is incomplete')
        self.used = True
        try:
            suffix = torch.cat((self.pending, final_frame), dim=0)
            uploaded = FrameWindow((self.uploader(suffix),))
            if self.prepared is None:
                return self.vae.encode(uploaded)
            return self.prepared.complete(self.uploaded + uploaded)
        finally:
            self.close()

    def close(self):
        self.used = True
        if self.prepared is not None:
            self.prepared.close()
        self.prepared = self.uploaded = self.pending = None


class PreparedPolicyFrames(PolicyVAEStream):
    """Convenience staging when an entire prefix has already arrived on CPU."""
    def __init__(self, vae, uploader, prefix, *, total_frames):
        super().__init__(vae, uploader, total_frames=total_frames)
        if (not isinstance(prefix, torch.Tensor) or prefix.device.type != 'cpu'
                or prefix.dtype != torch.uint8 or prefix.ndim != 4
                or tuple(prefix.shape[1:]) != (3, vae.pixel_height, 1248)
                or prefix.shape[0] != total_frames - 1):
            raise ValueError('Expected all but the last CPU camera row of this policy window')
        if len(prefix):
            self.ingest(prefix)
