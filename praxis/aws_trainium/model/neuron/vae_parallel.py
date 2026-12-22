from __future__ import annotations
from dataclasses import dataclass
import types
from praxis.aws_trainium.model.contract import POLICY_WORKERS
import torch
from torch import nn
from torch.nn import functional as F
from .vae import _neuron_causal_conv_forward, _nki_stage0_causal_forward, _source_attention_norm, install_nki_convolutions
from .guard import native_compute_guard
from .history_norm_compile import PHASES

@dataclass(frozen=True)
class WidthPartition:
    degree: int
    rank: int
    pixel_width: int = 1248

    def __post_init__(self):
        if self.degree != POLICY_WORKERS or self.pixel_width != 1248 or type(self.rank) is not int or (not 0 <= self.rank < self.degree):
            raise ValueError('Require width TP8 over1248 pixels')

    @property
    def feature_widths(self):
        width, extra = divmod(self.pixel_width // 16, self.degree)
        return tuple((width + (rank < extra) for rank in range(self.degree)))

    @property
    def pixel_span(self):
        start = 16 * sum(self.feature_widths[:self.rank])
        return (start, start + 16 * self.feature_widths[self.rank])

def _validate_gather(value, gathered, degree):
    if tuple(gathered.shape) != (degree, *value.shape):
        raise ValueError('gather_fn must return a rank-major stack with unchanged per-rank shape')
    if gathered.dtype != value.dtype or gathered.device != value.device:
        raise ValueError('gather_fn must preserve dtype and compute device')
    return gathered

def _local_feature_widths(value, plan):
    scale, remainder = divmod(value.shape[-1], plan.feature_widths[plan.rank])
    if remainder or scale < 1:
        raise ValueError("Local width must preserve the partition's downsample phase")
    return tuple((width * scale for width in plan.feature_widths))

def _domain_halos(value, plan, radius):
    widths = _local_feature_widths(value, plan)
    return (min(radius, sum(widths[:plan.rank])), min(radius, sum(widths[plan.rank + 1:])))

def exchange_width_halos(value, plan, gather_fn, *, left=True, right=True, halo_width=1):
    if halo_width not in (1, 2, 4) or value.shape[-1] < halo_width:
        raise ValueError('Invalid fixed encoder halo')
    packet = (torch.stack((value[..., 0], value[..., -1]), dim=-1) if halo_width == 1 else torch.cat((value[..., :halo_width], value[..., -halo_width:]), dim=-1)).contiguous()
    gathered = _validate_gather(packet, gather_fn(packet), plan.degree)
    pieces = []
    if left and plan.rank > 0:
        pieces.append(gathered[plan.rank - 1, ..., halo_width:])
    pieces.append(value)
    if right and plan.rank < plan.degree - 1:
        pieces.append(gathered[plan.rank + 1, ..., :halo_width])
    return torch.cat(pieces, dim=-1).contiguous()

def width_causal_convolution(module, value, cache_x, plan, gather_fn, *, convolution_forward=None):
    if module.kernel_size[2] != 3 or module.stride[2] != 1 or module.dilation[2] != 1 or (module._padding[:2] != (1, 1)):
        raise ValueError('Width halo convolution requires k3/stride1/dilation1/padding1')
    if cache_x is not None and module._padding[4] <= 0:
        raise ValueError('Cached width convolution must have causal temporal padding')
    if cache_x is not None and (cache_x.shape[:2] != value.shape[:2] or cache_x.shape[3:] != value.shape[3:]):
        raise ValueError('Causal cache must retain the rank-local spatial interior')
    cache_t = 0 if cache_x is None else cache_x.shape[2]
    combined = value if cache_x is None else torch.cat((cache_x, value), dim=2)
    extended = exchange_width_halos(combined, plan, gather_fn)
    current = extended[:, :, cache_t:]
    cache = None if cache_x is None else extended[:, :, :cache_t]
    convolution_forward = _neuron_causal_conv_forward if convolution_forward is None else convolution_forward
    output = convolution_forward(module, current, cache)
    begin = int(plan.rank > 0)
    return output[..., begin:begin + value.shape[-1]].contiguous()

def width_stride2_resample(module, value, plan, gather_fn, original_forward):
    if value.shape[-1] % 2:
        raise ValueError('Each local width must retain the source stride-two phase')
    if plan.rank == plan.degree - 1:
        # The last rank has no right neighbour, but it must still use its gather: a
        # collective whose result one rank drops is compiled out of that rank's NEFF,
        # and the runtime rejects the mismatched peers. The zeroed column stands in
        # for the one the resample's own right zero-pad adds otherwise.
        packet = torch.stack((value[..., 0], value[..., -1]), dim=-1).contiguous()
        gathered = _validate_gather(packet, gather_fn(packet), plan.degree)
        extended = torch.cat((value, gathered[0, ..., :1] * 0), dim=-1).contiguous()
    else:
        extended = exchange_width_halos(value, plan, gather_fn, left=False)
    output = original_forward(extended)
    if output.shape[-1] != value.shape[-1] // 2:
        raise ValueError('Unexpected spatial resample geometry')
    return output

def gather_full_width(value, plan, gather_fn):
    widths = plan.feature_widths
    if value.shape[-1] != widths[plan.rank]:
        raise ValueError('Attention boundary has an unexpected rank-local width')
    padded = F.pad(value, (0, max(widths) - value.shape[-1])).contiguous()
    gathered = _validate_gather(padded, gather_fn(padded), plan.degree)
    return torch.cat([gathered[rank, ..., :width] for rank, width in enumerate(widths)], dim=-1).contiguous()

def _parallel_causal_forward(module, value, cache_x=None):
    return width_causal_convolution(module, value, cache_x, module._width_plan, module._width_gather, convolution_forward=module._width_inner_convolution)

def _parallel_stride_forward(module, value):
    return width_stride2_resample(module, value, module._width_plan, module._width_gather, module._width_original_forward)

def _parallel_attention_forward(module, value):
    full = gather_full_width(value, module._width_plan, module._width_gather)
    return module._width_original_forward(full)

def _parallel_residual_forward(module, value, feat_cache=None, feat_idx=None):
    plan = module._width_plan
    residual = module.shortcut(value)
    value = exchange_width_halos(value, plan, module._width_gather, halo_width=2)
    feat_idx = [0] if feat_idx is None else feat_idx
    conv_index = 0
    for layer in module.residual:
        if isinstance(layer, nn.Conv3d) and hasattr(layer, '_padding'):
            previous = None
            if feat_cache is not None:
                index = feat_idx[0]
                previous = feat_cache[index]
                if previous is not None and previous.shape[3:] != value.shape[3:]:
                    raise ValueError('Residual-domain causal caches must retain their exact spatial halos')
                updated = value[:, :, -2:].clone()
                if updated.shape[2] < 2 and previous is not None:
                    updated = torch.cat((previous[:, :, -1:].to(updated.device), updated), dim=2)
            value = layer._width_inner_convolution(layer, value.contiguous(), previous)
            begin = int(plan.rank > 0)
            stop = value.shape[-1] - int(plan.rank + 1 < plan.degree)
            value = value[..., begin:stop].contiguous()
            if feat_cache is not None:
                feat_cache[index] = updated
                feat_idx[0] += 1
            conv_index += 1
        else:
            value = layer(value)
    if conv_index != 2 or value.shape != residual.shape:
        raise ValueError('Residual-domain width closure did not restore the owned interior')
    return value + residual

def _stage_residual_forward(module, value, plan, feat_cache, feat_idx, halos):
    residual = module.shortcut(value)
    radius, left_limit, right_limit = halos
    left = min(radius, left_limit) - min(radius - 2, left_limit)
    stop = residual.shape[-1] - (min(radius, right_limit) - min(radius - 2, right_limit))
    residual = residual[..., left:stop].contiguous()
    conv_index = 0
    for layer in module.residual:
        if isinstance(layer, nn.Conv3d) and hasattr(layer, '_padding'):
            previous = None
            if feat_cache is not None:
                index = feat_idx[0]
                previous = feat_cache[index]
                if previous is not None and previous.shape[3:] != value.shape[3:]:
                    raise ValueError('Stage-domain causal caches must retain their exact spatial halos')
                updated = value[:, :, -2:].clone()
                if updated.shape[2] < 2 and previous is not None:
                    updated = torch.cat((previous[:, :, -1:].to(updated.device), updated), dim=2)
            value = layer._width_inner_convolution(layer, value.contiguous(), previous)
            begin = min(radius, left_limit) - min(radius - 1, left_limit)
            stop = value.shape[-1] - (min(radius, right_limit) - min(radius - 1, right_limit))
            value = value[..., begin:stop].contiguous()
            radius -= 1
            if feat_cache is not None:
                feat_cache[index] = updated
                feat_idx[0] += 1
            conv_index += 1
        else:
            value = layer(value)
    if conv_index != 2 or value.shape != residual.shape:
        raise ValueError('Stage residual failed to consume exactly two halo columns')
    return (value + residual, (radius, left_limit, right_limit))

def _parallel_stage_forward(module, value, feat_cache=None, feat_idx=None):
    plan = module._width_plan
    original = value.clone()
    halos = (4, *_domain_halos(value, plan, 4))
    value = exchange_width_halos(value, plan, module._width_gather, halo_width=4)
    feat_idx = [0] if feat_idx is None else feat_idx
    for block in module._width_stage_residuals:
        value, halos = _stage_residual_forward(block, value, plan, feat_cache, feat_idx, halos)
    if value.shape[-1] != original.shape[-1]:
        raise ValueError('Stage domain did not restore the owned interior')
    for layer in module._width_stage_tail:
        value = layer(value, feat_cache, feat_idx)
    return value + module.avg_shortcut(original)

def frame_major_chunk(pixels):
    """An uploaded clip's [T,3,H,W] frames as the encoder's NCTHW chunk; a view, so free in-graph."""
    return pixels.permute(1, 0, 2, 3).unsqueeze(0)

class WidthParallelChunk:

    def __init__(self, core, plan):
        self.core, self.plan = core, plan

    def _validate_chunk(self, pixels):
        begin, end = self.plan.pixel_span
        if (not isinstance(pixels, torch.Tensor) or pixels.ndim != 4
                or tuple(pixels.shape[1:]) != (3, 256, end - begin) or pixels.dtype != torch.float32
                or not pixels.is_contiguous() or pixels.requires_grad):
            raise ValueError("Expected this rank's normalized frame-major FP32 [T,3,256,W] pixel span")
        if pixels.shape[0] not in (1, 4):
            raise ValueError('Chunk phase is outside the explicitly configured width-encoder bound')

    def __call__(self, pixels, *feature_cache):
        if self.core.training or torch.is_grad_enabled():
            raise ValueError('Width-parallel VAE requires eval inference/no_grad')
        self._validate_chunk(pixels)
        return self.core(frame_major_chunk(pixels), *feature_cache)

def parallelize_encoder_chunk(core, *, tp_rank, tp_degree=POLICY_WORKERS, gather_fn, pixel_width=1248, compile_backend='neuron'):
    if compile_backend != 'neuron':
        raise ValueError('Require fixed native stage-domain NKI encoder')
    plan = WidthPartition(tp_degree, tp_rank, pixel_width)
    encoder = core.encoder
    if len(encoder.downsamples) != 4 or len(encoder.middle) != 3:
        raise ValueError('Expected four encoder stages')
    install_nki_convolutions(core)
    causal, spatial, residuals = ([], [], [])
    for root in [encoder.conv1, *encoder.downsamples, encoder.middle[0]]:
        for module in root.modules():
            if hasattr(module, 'residual') and hasattr(module, 'shortcut'):
                residuals.append(module)
            if isinstance(module, nn.Conv3d) and hasattr(module, '_padding') and (module.kernel_size[2] == 3):
                if module.stride[2] != 1 or module.dilation[2] != 1 or module._padding[:2] != (1, 1):
                    raise ValueError('Unsupported spatial convolution')
                causal.append(module)
            if getattr(module, 'mode', None) in ('downsample2d', 'downsample3d'):
                spatial.append(module.resample)
    stages = list(encoder.downsamples)
    # 18 of the 20 NKI convolutions (install_nki_convolutions) are in these roots; the other two
    # are encoder.middle[2]'s.
    if len(spatial) != 3 or len(residuals) != 9 or sum((hasattr(m, '_nki_stage0_filters') for m in causal)) != 18:
        raise ValueError('Unexpected encoder kernel selection')
    for stage in stages:
        stage._width_stage_residuals = tuple(stage.downsamples[:2])
        stage._width_stage_tail = tuple(stage.downsamples[2:])
    for module in causal:
        module._width_inner_convolution = _nki_stage0_causal_forward if hasattr(module, '_nki_stage0_filters') else _neuron_causal_conv_forward
    for index in (2, 6):
        module = encoder.middle[2].residual[index]
        module.forward = types.MethodType(_nki_stage0_causal_forward, module)
    patches = [(encoder.conv1, _parallel_causal_forward), *((m, _parallel_stride_forward) for m in spatial), (encoder.middle[0], _parallel_residual_forward), *((m, _parallel_stage_forward) for m in stages), (encoder.middle[1], _parallel_attention_forward)]
    for module, function in patches:
        module._width_plan, module._width_gather = (plan, gather_fn)
        if function in (_parallel_stride_forward, _parallel_attention_forward):
            module._width_original_forward = module.forward
        module.forward = types.MethodType(function, module)
    return WidthParallelChunk(core, plan)

def make_native_all_gather(group, *, degree, compile_backend):
    """Tensor-only collective captured inside the whole temporal-chunk graph."""
    if degree != POLICY_WORKERS or compile_backend != 'neuron':
        raise ValueError('Require the native width-TP8 gather')
    import torch.distributed as dist

    def gather(packet):
        flat = packet.contiguous().reshape(-1)
        output = torch.empty((degree * flat.numel(),), dtype=packet.dtype, device=packet.device)
        dist.all_gather_into_tensor(output, flat, group=group)
        return output.reshape(degree, *packet.shape)
    return gather


class CompiledWidthChunk(WidthParallelChunk):
    """Host validation/ownership stays outside the pure tensor graph."""
    def __init__(self, original, vae, history_norm, compiled):
        super().__init__(original.core, original.plan)
        self.vae, self.history_norm, self.compiled = vae, history_norm, compiled

    def __call__(self, pixels, *feature_cache):
        runner, vae = self.history_norm, self.vae
        with native_compute_guard(), vae._lock:
            if self.core.training or torch.is_grad_enabled():
                raise ValueError('Width-parallel VAE requires eval inference/no_grad')
            self._validate_chunk(pixels)
            if pixels.device != vae.device:
                raise ValueError('Chunk pixels must already be on the VAE device')
            if len(feature_cache) != vae.cache_slots:
                raise ValueError('Causal cache slot count changed')
            if (runner.vae is not vae or runner.norm is not self.core.encoder.middle[1].norm
                    or runner.phase not in (None, *PHASES) or runner.executing
                    or runner.norm.forward.__func__ is not _source_attention_norm):
                raise RuntimeError('Foreign, modified or nested history normalization owner')
            runner.executing = True
            try:
                result, updated = self.compiled(pixels, *feature_cache)
                if (result.device != vae.device or result.dtype != torch.bfloat16
                        or len(updated) != vae.cache_slots):
                    raise RuntimeError('Compiled VAE output or cache contract changed')
                return result, updated
            finally:
                runner.executing = False


def compile_encoder_chunk(vae, history_norm, *, compile_backend='neuron'):
    """Capture one T1/T4 chunk after native convolution and width setup."""
    from ..architecture.causal_vae import count_conv3d
    if (compile_backend != 'neuron' or vae.device.type != 'neuron'
            or vae.precision_recipe != 'source_fp16' or vae.encode_chunk_frames != 4
            or not vae.core.folded_head or vae.core.compute_dtype != torch.float16
            or vae.core.training or any(p.requires_grad for p in vae.core.parameters())
            or type(vae._chunk) is not WidthParallelChunk or vae._chunk.core is not vae.core
            or vae.cache_slots != count_conv3d(vae.core.encoder)):
        raise ValueError('Require fresh frozen native source_fp16 width-TP8 group4 VAE')
    history_norm.assert_idle_owned(vae)
    norm = vae.core.encoder.middle[1].norm
    if (history_norm.norm is not norm or norm.forward.__func__ is not _source_attention_norm
            or tuple(norm.gamma.shape) != (640, 1, 1)
            or norm.gamma.dtype != torch.float16 or norm.gamma.requires_grad):
        raise ValueError('Require the original frozen FP16 attention normalization owner')
    core = vae.core

    def chunk(pixels, *feature_cache):
        return core(frame_major_chunk(pixels), *feature_cache)
    compiled = torch.compile(chunk, backend=compile_backend, fullgraph=True, dynamic=False)
    vae._chunk = CompiledWidthChunk(vae._chunk, vae, history_norm, compiled)
