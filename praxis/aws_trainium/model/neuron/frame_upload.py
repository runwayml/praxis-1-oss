import torch
from praxis.aws_trainium.model.contract import FRAMES_SHAPE
from .guard import native_compute_guard


def _normalize_frames(value):
    return value.to(dtype=torch.float32) / 255 * 2 - 1


class RankFrameUploader:
    """Upload and normalize this VAE rank's width span of one owned clip, frame-major.

    The span is copied on host, so the device receives only the 1/8-width uint8
    frames its chunk graph reads. One fixed-shape graph normalizes the whole clip;
    every VAE chunk is then a contiguous view of it.
    """

    def __init__(self, *, device, pixel_span, compile_backend='neuron'):
        self.device = torch.device(device)
        self.pixel_span = pixel_span
        self.normalize = torch.compile(_normalize_frames, backend=compile_backend, fullgraph=True, dynamic=False)

    def __call__(self, frames):
        import torch_neuronx
        if (not isinstance(frames, torch.Tensor) or frames.device.type != 'cpu' or frames.dtype != torch.uint8
                or tuple(frames.shape) != FRAMES_SHAPE):
            raise ValueError('Expected owned host uint8 frames [25,3,256,1248]')
        begin, end = self.pixel_span
        host = frames[..., begin:end].contiguous()
        with native_compute_guard():
            if any('neuron_to_cpu' in str(op) for op in torch_neuronx.get_executed_ops()):
                raise RuntimeError('Unexpected device-to-host frame upload')
            clip = self.normalize(host.to(self.device))
            if clip.device != self.device or clip.dtype != torch.float32 or clip.shape != host.shape or not clip.is_contiguous():
                raise RuntimeError('Invalid rank-local frame upload')
            if any('neuron_to_cpu' in str(op) for op in torch_neuronx.get_executed_ops()):
                raise RuntimeError('Unexpected device-to-host frame upload')
            return clip
