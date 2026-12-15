from contextlib import contextmanager
import torch
from .vae import _source_attention_norm
PHASES = ('history', 'history_resume', 'history_fresh', 'prepare')

class HistoryNorm:
    """History phase and chunk-execution ownership; math stays in the chunk graph."""

    def __init__(self, vae):
        self.vae = vae
        self.phase = None
        self.executing = False
        self.norm = vae.core.encoder.middle[1].norm
        if vae.device.type != 'neuron' or vae.precision_recipe != 'source_fp16' or vae.encode_chunk_frames != 4:
            raise ValueError('Require native source_fp16 four-frame VAE')
        if (self.norm.forward.__func__ is not _source_attention_norm
                or tuple(self.norm.gamma.shape) != (640, 1, 1)
                or self.norm.gamma.dtype != torch.float16 or self.norm.gamma.requires_grad):
            raise ValueError('Require the original FP16 attention normalization')

    def assert_idle_owned(self, vae):
        if vae is not self.vae or self.phase is not None or self.executing:
            raise RuntimeError('History normalization must be idle on its VAE')

    @contextmanager
    def history(self, phase='history'):
        if phase not in PHASES:
            raise ValueError('Expected an explicit history phase, never current')
        with self.vae._lock:
            self.assert_idle_owned(self.vae)
            self.phase = phase
            try:
                yield self
            finally:
                self.phase = None

def install_history_norm_compile(vae, *, compile_backend='neuron'):
    if compile_backend != 'neuron':
        raise ValueError('Require the native Neuron compiler')
    return HistoryNorm(vae)
