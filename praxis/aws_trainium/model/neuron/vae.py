from __future__ import annotations
import os
from pathlib import Path
import threading
import types
from collections.abc import Mapping
import torch
from torch import nn
from torch.nn import functional as F

def patchify_pixels(value: torch.Tensor) -> torch.Tensor:
    b, c, t, h, w = value.shape
    return value.reshape(b, c, t, h // 2, 2, w // 2, 2).permute(0, 1, 6, 4, 2, 3, 5).reshape(b, c * 4, t, h // 2, w // 2)

def pack_latents(value: torch.Tensor) -> torch.Tensor:
    b, c, t, h, w = value.shape
    return value.reshape(b, c, t, h // 2, 2, w // 2, 2).permute(0, 1, 4, 6, 2, 3, 5).reshape(b, c * 4, t, h // 2, w // 2).contiguous()

def _neuron_attention_forward(module, x):
    identity = x
    b, c, t, h, w = x.shape
    rows = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    rows = module.norm(rows)
    q, k, v = module.to_qkv(rows).reshape(b * t, 1, c * 3, h * w).permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * c ** (-0.5)
    attended = torch.matmul(torch.softmax(scores, dim=-1), v.float()).to(x.dtype)
    attended = attended.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)
    projected = module.proj(attended).reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
    return projected + identity

def _neuron_causal_conv_forward(module, x, cache_x=None):
    padding = list(module._padding)
    if cache_x is not None and module._padding[4] > 0:
        x = torch.cat((cache_x.to(x.device), x), dim=2)
        padding[4] -= cache_x.shape[2]
    x = F.pad(x, padding)
    b, c, t, h, w = x.shape
    kt, kh, kw = module.kernel_size
    st, sh, sw = module.stride
    dt, dh, dw = module.dilation
    output_t = (t - dt * (kt - 1) - 1) // st + 1
    taps = [x[:, :, i * dt:i * dt + output_t * st:st] for i in range(kt)]
    rows = torch.stack(taps, dim=2).reshape(b, c * kt, output_t, h, w)
    rows = rows.permute(0, 2, 1, 3, 4).reshape(b * output_t, c * kt, h, w)
    weight = module.weight.reshape(module.out_channels, c // module.groups * kt, kh, kw)
    convolved = F.conv2d(rows, weight, module.bias, (sh, sw), 0, (dh, dw), module.groups)
    return convolved.reshape(b, output_t, module.out_channels, *convolved.shape[-2:]).permute(0, 2, 1, 3, 4)

def _nki_stage0_causal_forward(module, pixels, cache_x=None):
    padding = list(module._padding)
    if cache_x is not None:
        pixels = torch.cat((cache_x, pixels), dim=2)
        padding[4] -= cache_x.shape[2]
    if padding[4] < 0:
        raise ValueError('Causal feature cache exceeds the convolution halo')
    nki_padding = (padding[4], padding[5], padding[2], padding[3], padding[0], padding[1])
    return module._nki_stage0_kernel(pixels.contiguous(), module._nki_stage0_filters, module.bias, nki_padding)

def install_nki_convolutions(core):
    """Prepare the twenty native entries captured by the whole-chunk graph."""
    if (core.training or not core.folded_head or core.compute_dtype != torch.float16
            or any(p.requires_grad for p in core.parameters())):
        raise ValueError('NKI convolutions require frozen eval source_fp16 weights')
    modules = [core.encoder.downsamples[0].downsamples[block].residual[index] for block in (0, 1) for index in (2, 6)]
    _install_nki_causal_convolutions(modules, c_in=160, c_out=160, start_index=0)
    modules = [core.encoder.downsamples[1].downsamples[block].residual[index] for block, index in ((0, 6), (1, 2), (1, 6))]
    _install_nki_causal_convolutions(modules, c_in=320, c_out=320, start_index=4)
    modules = [core.encoder.downsamples[stage].downsamples[block].residual[index]
               for stage, pairs in ((2, ((0, 6), (1, 2), (1, 6))),
                                    (3, ((0, 2), (0, 6), (1, 2), (1, 6))))
               for block, index in pairs]
    modules += [core.encoder.middle[block].residual[index] for block in (0, 2) for index in (2, 6)]
    _install_nki_causal_convolutions(modules, c_in=640, c_out=640, start_index=7)
    # The first convolution of the stage-1 and stage-2 blocks changes the width (160->320, 320->640).
    _install_nki_causal_convolutions([core.encoder.downsamples[1].downsamples[0].residual[2]], c_in=160, c_out=320, start_index=18)
    _install_nki_causal_convolutions([core.encoder.downsamples[2].downsamples[0].residual[2]], c_in=320, c_out=640, start_index=19)

def nki_entry_name(prefix, index, c_in, c_out):
    """Return the distinct kernel-entry name of NKI convolution site ``index``."""
    width = f'c{c_out}' if c_in == c_out else f'c{c_in}_{c_out}'
    return f'{prefix}_{index}_{width}'

def _install_nki_causal_convolutions(modules, *, c_in, c_out, start_index):
    for module in modules:
        if (module.in_channels, module.out_channels, module.kernel_size, module.stride, module.dilation, module.groups) != (c_in, c_out, (3, 3, 3), (1, 1, 1), (1, 1, 1), 1):
            raise ValueError(f'NKI kernel requires the pinned C{c_in}->C{c_out} causal convolution geometry')
        if module.weight.device.type != 'neuron' or module.weight.dtype != torch.float16:
            raise ValueError('NKI convolution weights must be FP16 on Neuron')
        if module.weight.requires_grad or module.bias is None or module.bias.requires_grad:
            raise ValueError('NKI convolution requires frozen weights and bias')
        if (tuple(module.weight.shape) != (c_out, c_in, 3, 3, 3)
                or tuple(module.bias.shape) != (c_out,)
                or module.bias.dtype != torch.float16 or module.bias.device != module.weight.device
                or module._padding != (1, 1, 1, 1, 2, 0)):
            raise ValueError('NKI convolution requires the fixed causal FP16 tensor layout')
        if hasattr(module, '_nki_stage0_filters'):
            raise ValueError('NKI convolution was already configured')
    from .kernels.nkilib_conv3d.conv3d import conv3d
    from torch_neuronx import wrap_nki
    from .guard import native_compute_guard
    compute = wrap_nki(conv3d)

    def entry(pixels, filters, bias, padding):
        return compute[2](x_in=pixels, filters=filters, bias=bias, stride=(1, 1, 1), padding=padding, dilation=(1, 1, 1), activation_fn=None, lnc_shard=True)
    kernels = []
    for index in range(len(modules)):
        name = nki_entry_name('width_stage_nki', start_index + index, c_in, c_out)
        code = entry.__code__.replace(co_name=name)
        distinct_entry = types.FunctionType(code, globals(), name, closure=entry.__closure__)
        kernels.append(distinct_entry)
    with native_compute_guard():
        for module, kernel in zip(modules, kernels):
            module.register_buffer('_nki_stage0_filters', module.weight.detach().permute(2, 3, 4, 1, 0).contiguous(), persistent=False)
            module._nki_stage0_kernel = kernel

def _adapt_encoder(encoder, source):
    for module in encoder.modules():
        if isinstance(module, source.CausalConv3d):
            module.forward = types.MethodType(_neuron_causal_conv_forward, module)
        elif isinstance(module, source.AttentionBlock):
            module.forward = types.MethodType(_neuron_attention_forward, module)

class EncoderChunk(nn.Module):

    def __init__(self, encoder, conv1, mean, inverse_std, *, compute_dtype=torch.bfloat16):
        super().__init__()
        self.encoder = encoder
        self.conv1 = conv1
        self.compute_dtype = compute_dtype
        self.folded_head = False
        self.register_buffer('latent_mean', mean.float().reshape(1, -1, 1, 1, 1), persistent=False)
        self.register_buffer('inverse_std', inverse_std.float().reshape(1, -1, 1, 1, 1), persistent=False)

    def forward(self, pixels, *feature_cache):
        cache = list(feature_cache)
        value = patchify_pixels(pixels).to(self.compute_dtype)
        encoded = self.encoder(value, feat_cache=cache, feat_idx=[0])
        return (pack_latents(encoded.to(torch.bfloat16)), tuple(cache))

def copy_checkpoint_weights(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    targets = model.state_dict()
    if targets.keys() != state.keys():
        raise ValueError('causal encoder checkpoint keys do not match the source architecture')
    for name, target in targets.items():
        value = state[name]
        if not isinstance(value, torch.Tensor) or value.shape != target.shape or (not value.is_floating_point()):
            raise ValueError(f'causal encoder checkpoint tensor mismatch: {name}')
        if target.dtype != torch.bfloat16:
            raise ValueError('causal encoder checkpoint target weights must be BF16')
    with torch.no_grad():
        for name, target in targets.items():
            rounded = state[name].detach().to(device='cpu', dtype=torch.float32).to(torch.float16).to(torch.bfloat16)
            target.copy_(rounded)

class _SourceNormSiLU(nn.Module):

    def __init__(self, rms):
        super().__init__()
        if isinstance(rms.bias, torch.Tensor) or float(rms.bias) != 0:
            raise ValueError('Source fused encoder normalization requires no bias')
        self.scale = float(rms.scale)
        self.register_buffer('gamma', rms.gamma.detach().float().clone(), persistent=False)

    def forward(self, x):
        rows = x.contiguous().reshape(x.shape[1], -1)
        return _source_norm_matrix(rows, self.gamma.reshape(x.shape[1], 1), self.scale).reshape(x.shape)

def _source_norm_matrix(x, gamma, scale):
    value = x.float()
    denominator = value.square().sum(dim=0, keepdim=True).sqrt().clamp_min(1e-12)
    normalized = value / denominator * scale * gamma.float()
    return F.silu(normalized).to(x.dtype)

def _source_attention_norm(module, x):
    denominator = x.float().square().sum(dim=1, keepdim=True).sqrt().to(x.dtype).clamp_min(1e-12)
    return x / denominator * module.scale * module.gamma.to(x.dtype)

@torch.no_grad()
def apply_source_precision_recipe(core, source):
    if core.folded_head:
        raise ValueError('Source VAE precision recipe was already applied')
    head = core.encoder.head[-1]
    z = core.latent_mean.numel()
    a = core.conv1.weight.detach()[:z, :, 0, 0, 0].to(torch.bfloat16)
    w = head.weight.detach().to(torch.bfloat16)
    folded = (a @ w.reshape(w.shape[0], -1)).reshape(z, *w.shape[1:])
    bias = (a @ head.bias.detach().to(torch.bfloat16)).float() + core.conv1.bias.detach()[:z].float()
    inverse = core.inverse_std.reshape(z).float()
    mean = core.latent_mean.reshape(z).float()
    head.weight = nn.Parameter((folded.float() * inverse.reshape(z, 1, 1, 1, 1)).to(torch.bfloat16), requires_grad=False)
    head.bias = nn.Parameter(((bias - mean) * inverse).to(torch.bfloat16), requires_grad=False)
    head.out_channels = z
    for module in core.encoder.modules():
        if isinstance(module, source.ResidualBlock):
            for index in (0, 3):
                module.residual[index] = _SourceNormSiLU(module.residual[index])
                module.residual[index + 1] = nn.Identity()
        elif isinstance(module, source.AttentionBlock):
            module.norm.forward = types.MethodType(_source_attention_norm, module.norm)
    core.encoder.head[0] = _SourceNormSiLU(core.encoder.head[0])
    core.encoder.head[1] = nn.Identity()
    original_mean, original_inverse = (core.latent_mean, core.inverse_std)
    fused_gammas = [(module, module.gamma) for module in core.encoder.modules() if isinstance(module, _SourceNormSiLU)]
    core.to(dtype=torch.float16)
    core.latent_mean, core.inverse_std = (original_mean, original_inverse)
    for module, gamma in fused_gammas:
        module.gamma = gamma
    core.compute_dtype = torch.float16
    core.folded_head = True
    return core

def _require_native_runtime():
    from .runtime import REQUIRED_FALLBACK_ENV
    for name, value in REQUIRED_FALLBACK_ENV.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f'Native VAE requires {name}={value} before initializing the Neuron SDK')

def _window_spans(total, chunk_frames):
    return [(0, 1), *[(i, min(i + chunk_frames, total)) for i in range(1, total, chunk_frames)]]

class FrameWindow:
    """A VAE window held as views of uploaded rank-local, frame-major normalized clips.

    Every chunk is then one contiguous view that the chunk graph reads in place,
    so slicing and window concatenation need no device op.
    """

    def __init__(self, segments):
        self.segments = tuple(segments)
        if any(not isinstance(s, torch.Tensor) or s.ndim != 4 or s.dtype != self.segments[0].dtype
               or not s.is_contiguous() or s.shape[1:] != self.segments[0].shape[1:] for s in self.segments):
            raise ValueError('Frame windows hold contiguous [T,3,H,W] segments of one dtype and geometry')

    def __len__(self):
        return sum(segment.shape[0] for segment in self.segments)

    def __getitem__(self, key):
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError('Frame windows support contiguous frame slices only')
        start, stop, _ = key.indices(len(self))
        segments, offset = [], 0
        for segment in self.segments:
            low, high = max(start - offset, 0), min(stop - offset, segment.shape[0])
            if low < high:
                segments.append(segment[low:high])
            offset += segment.shape[0]
        return FrameWindow(segments)

    def __add__(self, other):
        return FrameWindow(self.segments + other.segments)

    def chunk(self, start, stop):
        segments = self[start:stop].segments
        if len(segments) != 1 or segments[0].shape[0] != stop - start:
            raise ValueError('A VAE chunk must lie inside one uploaded clip')
        return segments[0]

    def frame_addresses(self):
        return [(s.device, s.data_ptr() + index * s.stride(0) * s.element_size())
                for s in self.segments for index in range(s.shape[0])]

    def same_frames(self, other):
        # Uploaded clips are never written, so the same frame storage means the same pixels.
        return (len(self) == len(other) > 0 and self.segments[0].shape[1:] == other.segments[0].shape[1:]
                and self.frame_addresses() == other.frame_addresses())

def _host_latents(latents, host):
    """Copy the not-yet-copied chunk latents to host and join them there."""
    for latent in latents[len(host):]:
        if latent.device.type != 'neuron':
            raise RuntimeError('VAE encoder returned a non-Neuron result; CPU fallback is prohibited')
        host.append(latent.cpu())
    return torch.cat(host, dim=2)

class NeuronCausalVAE:
    encode_chunk_frames = 4

    def __init__(self, core, cache_slots):
        self.core = core.eval().requires_grad_(False)
        self.precision_recipe = 'source_fp16'
        self.device = next(core.encoder.parameters()).device
        if self.device.type != 'neuron' or not core.folded_head or core.compute_dtype != torch.float16:
            raise ValueError('Require source_fp16 encoder on Neuron')
        self.cache_slots = cache_slots
        self._chunk = core
        self._lock = threading.RLock()

    @classmethod
    def load(cls, checkpoint, *, device='neuron:0'):
        _require_native_runtime()
        from ..architecture import causal_vae as source, vae as constants
        from .guard import native_compute_guard
        target_device = torch.device(device)
        if target_device.type != 'neuron':
            raise ValueError('Expected a native Neuron device')
        with torch.device('meta'):
            model = source.CausalVAE()
        state = torch.load(Path(checkpoint), map_location='cpu', mmap=True, weights_only=True)
        if not isinstance(state, Mapping):
            raise ValueError('Expected an encoder state dictionary')
        mean = torch.tensor(constants.LATENT_MEAN, dtype=torch.float32)
        inverse_std = torch.tensor(constants.LATENT_STD, dtype=torch.float32).reciprocal()
        core = EncoderChunk(model.encoder, model.conv1, mean, inverse_std)
        selected = {name: tensor for name, tensor in state.items() if name.startswith(('encoder.', 'conv1.'))}
        core = core.to(dtype=torch.bfloat16).to_empty(device=target_device)
        core.latent_mean = mean.to(target_device).reshape(1, 48, 1, 1, 1)
        core.inverse_std = inverse_std.to(target_device).reshape(1, 48, 1, 1, 1)
        copy_checkpoint_weights(core, selected)
        del model, state, selected
        _adapt_encoder(core.encoder, source)
        with native_compute_guard():
            apply_source_precision_recipe(core, source)
        return cls(core, source.count_conv3d(core.encoder))

    def _validate_pixels(self, pixels):
        if not isinstance(pixels, FrameWindow) or len(pixels) < 1 or any(segment.device != self.device or segment.dtype != torch.float32 or segment.shape[1:3] != (3, 256) for segment in pixels.segments):
            raise ValueError('Expected a frame window of uploaded normalized FP32 [T,3,256,W] clips')

    @torch.no_grad()
    def encode(self, pixels):
        """Encode a 1+4k-frame window; the packed BF16 latents are returned on host."""
        from .guard import native_compute_guard
        self._validate_pixels(pixels)
        total = len(pixels)
        if (total - 1) % 4:
            raise ValueError('A VAE window must have 1+4k frames')
        with native_compute_guard(), self._lock:
            cache = (None,) * self.cache_slots
            outputs = []
            for start, stop in _window_spans(total, self.encode_chunk_frames):
                latent, cache = self._chunk(pixels.chunk(start, stop), *cache)
                outputs.append(latent)
            return _host_latents(outputs, [])

    def prepare(self, prefix, *, total_frames):
        self._validate_pixels(prefix)
        if type(total_frames) is not int or total_frames < 1 or (total_frames - 1) % 4 or (len(prefix) >= total_frames):
            raise ValueError('Preparation requires a proper prefix of a 1+4k-frame window')
        return _PreparedPrefix(self, prefix, total_frames)

class _PreparedPrefix:
    reused = False

    @torch.no_grad()
    def __init__(self, vae, prefix, total_frames):
        from .guard import native_compute_guard
        self.vae = vae
        self.total_frames = total_frames
        self._prefix_frames = len(prefix)
        self.chunk_frames = vae.encode_chunk_frames
        self._encoded_frames = 1 + self.chunk_frames * ((self.prefix_frames - 1) // self.chunk_frames)
        self.used = False
        self._pixels = None
        self._cache = None
        self._outputs = []
        # Host copies of the device latents in _outputs, filled in order.
        self._host = []
        try:
            with native_compute_guard(), vae._lock:
                self._pixels = prefix
                self._cache = (None,) * vae.cache_slots
                for start, stop in _window_spans(self.encoded_frames, self.chunk_frames):
                    latent, self._cache = vae._chunk(prefix.chunk(start, stop), *self._cache)
                    self._outputs.append(latent)
        except BaseException:
            self.close()
            raise

    @property
    def prefix_frames(self):
        return self._prefix_frames

    @property
    def encoded_frames(self):
        return self._encoded_frames

    def is_ready(self, *, prefix_frames, total_frames, published_frames=None):
        """Check complete-prefix ownership without tensor work or collectives.

        A distributed caller must agree on this result before extending a cache.
        ``published_frames`` additionally requires the matching host publication.
        """
        with self.vae._lock:
            if (type(prefix_frames) is not int or prefix_frames < 1
                    or type(total_frames) is not int
                    or self.used or self.total_frames != total_frames
                    or self.prefix_frames != prefix_frames or self.encoded_frames != prefix_frames
                    or self.chunk_frames != 4 or (prefix_frames - 1) % self.chunk_frames
                    or self._pixels is None or len(self._pixels) != prefix_frames
                    or self._cache is None or len(self._cache) != self.vae.cache_slots
                    or len(self._outputs) != (prefix_frames - 1) // self.chunk_frames + 1
                    or len(self._host) > len(self._outputs)):
                return False
            if published_frames is not None:
                if (type(published_frames) is not int or not 1 <= published_frames <= prefix_frames
                        or (published_frames - 1) % self.chunk_frames
                        or len(self._host) != (published_frames - 1) // self.chunk_frames + 1):
                    return False
            return True

    @torch.no_grad()
    def extend_prefix(self, extension):
        """Append complete causal groups to a live prefix, retaining frame views.

        Callers establish rank agreement before entering this method; encoding
        may contain collectives. An encoding failure consumes and releases the
        cache so that partly advanced causal state can never be reused.
        """
        from .guard import native_compute_guard
        with native_compute_guard(), self.vae._lock:
            if not self.is_ready(prefix_frames=self.prefix_frames, total_frames=self.total_frames):
                raise RuntimeError('No complete prepared prefix is available for extension')
            self.vae._validate_pixels(extension)
            if len(extension) % self.chunk_frames or self.prefix_frames + len(extension) >= self.total_frames:
                raise ValueError('Extension requires complete groups within a proper window prefix')
            try:
                for start in range(0, len(extension), self.chunk_frames):
                    latent, self._cache = self.vae._chunk(
                        extension.chunk(start, start + self.chunk_frames), *self._cache)
                    self._outputs.append(latent)
                self._pixels = self._pixels + extension
                self._prefix_frames += len(extension)
                self._encoded_frames = self.prefix_frames
            except BaseException:
                self.close()
                raise

    @torch.no_grad()
    def snapshot_encoded_prefix(self, *, frames):
        """Publish encoded groups on host, copying each latent at most once.

        This operation checks the cache layout. The caller validates its packed
        output contract, including finiteness, in the same measured phase.
        """
        from .guard import native_compute_guard
        with native_compute_guard(), self.vae._lock:
            if not self.is_ready(prefix_frames=self.prefix_frames, total_frames=self.total_frames):
                raise RuntimeError('No complete prepared prefix is available for publication')
            if (type(frames) is not int or not 1 <= frames <= self.encoded_frames
                    or (frames - 1) % self.chunk_frames
                    or getattr(self.vae, 'precision_recipe', None) != 'source_fp16'):
                raise ValueError('Publication requires an encoded source_fp16 group4 prefix')
            count = (frames - 1) // self.chunk_frames + 1
            latents = self._outputs[:count]
            if any(value.shape[2] != 1 for value in latents):
                raise RuntimeError('Expected one packed latent slice per group4 call')
            # A shorter repeated publication needs no new device transfers.
            host = self._host if len(self._host) <= count else self._host[:count]
            return _host_latents(latents, host)

    def window_with_suffix(self, suffix):
        """Join retained prefix and authoritative suffix by view, without copies."""
        with self.vae._lock:
            if self.used or self._pixels is None:
                raise RuntimeError('No live prepared prefix is available for completion')
            self.vae._validate_pixels(suffix)
            if self.prefix_frames + len(suffix) != self.total_frames:
                raise ValueError('The authoritative suffix has the wrong total length')
            return self._pixels + suffix

    @torch.no_grad()
    def snapshot_prefix(self):
        from .guard import native_compute_guard
        with native_compute_guard(), self.vae._lock:
            if self.used or not self._outputs:
                raise RuntimeError('No live prepared prefix is available for publication')
            if self.chunk_frames != 4 or self.encoded_frames != self.prefix_frames or (self.prefix_frames, self.total_frames) not in ((21, 45), (45, 69)) or (getattr(self.vae, 'precision_recipe', None) != 'source_fp16'):
                raise ValueError('Publication requires complete source_fp16 group4 prefixes21/45')
            value = _host_latents(self._outputs, self._host)
            if value.dtype != torch.bfloat16 or value.ndim != 5 or tuple(value.shape[:3]) != (1, 192, (self.prefix_frames - 1) // 4 + 1) or (min(value.shape[3:]) < 1) or (not bool(torch.isfinite(value).all())):
                raise ValueError('Prepared publication must be finite already-packed BF16 latents')
            return value

    @torch.no_grad()
    def complete(self, pixels, *, reuse_agreement=None):
        from .guard import native_compute_guard
        with native_compute_guard(), self.vae._lock:
            if self.used:
                raise RuntimeError('Prepared window is already consumed or closed')
            if reuse_agreement is not None and (not callable(reuse_agreement)):
                raise TypeError('reuse_agreement must be a callable or None')
            self.vae._validate_pixels(pixels)
            if len(pixels) != self.total_frames:
                raise ValueError('The authoritative window has the wrong total length')
            self.used = True
            try:
                equal = pixels[:self.prefix_frames].same_frames(self._pixels)
                if reuse_agreement is not None:
                    agreed = reuse_agreement(bool(equal))
                    if type(agreed) is not bool or (agreed and (not equal)):
                        raise ValueError('VAE reuse agreement cannot accept a mismatched local prefix')
                    equal = agreed
                if not equal:
                    self._release()
                    return self.vae.encode(pixels)
                for start in range(self.encoded_frames, self.total_frames, self.chunk_frames):
                    stop = min(start + self.chunk_frames, self.total_frames)
                    latent, self._cache = self.vae._chunk(pixels.chunk(start, stop), *self._cache)
                    self._outputs.append(latent)
                result = _host_latents(self._outputs, self._host)
                self.reused = True
                return result
            finally:
                self._release()

    def _release(self):
        self._pixels = None
        self._cache = None
        self._outputs = []
        self._host = []

    def close(self):
        with self.vae._lock:
            self.used = True
            self._release()
