import torch
from torch import nn
from praxis.aws_trainium.model import contract
from .core import RMSNorm, PolicyTransformer, TimestepEmbedding, modulate
from .action_expert import ActionExpert, pad_target_taps
from praxis.aws_trainium.model.neuron.moe import NeuronMoE
from praxis.aws_trainium.model.neuron.pruning import prepare_target_tower

TIME_EMBED_DIM = 128
PROJECTION_HIDDEN_DIM = 4 * contract.TRUNK_DIM
AUDIO_CHANNELS = 256
POSITION_ROW_STRIDE = 360
POSITION_FRAME_STRIDE = POSITION_ROW_STRIDE**2

class Projection(nn.Module):
    def __init__(self, projection, *, input_channels, move_input=False, move_output=False):
        super().__init__()
        self.proj, self.input_channels = projection, input_channels
        self.move_dim, self.move_output = move_input, move_output

    def forward(self, values):
        if self.move_dim:
            values = [value.movedim(1, -1) for value in values]
        shapes = [value.shape for value in values]
        values = [value.flatten(1, -2) for value in values]
        lengths = [value.size(1) for value in values]
        values = list(self.proj(torch.cat(values, dim=1)).split(lengths, dim=1))
        values = [value.view(*shape[:-1], -1) for value, shape in zip(values, shapes)]
        return [value.movedim(-1, 1) for value in values] if self.move_output else values

def fixed_rope_indices(*, decoder=False, device='cpu'):
    indices = [0] * contract.REGISTER_TOKENS
    shift = 0
    if not decoder:
        indices.extend(range(1, contract.TEXT_TOKENS + 1))
        shift += POSITION_FRAME_STRIDE
        shapes = [contract.ANCHOR_SHAPE[2:]] + [contract.FUTURE_SHAPE[2:]] * (contract.SOURCE_HISTORY_SLOTS + contract.SOURCE_FUTURE_SLOTS)
    else:
        shapes = [contract.DECODER_SHAPE[2:]] * contract.SOURCE_FUTURE_SLOTS
    for frames, height, width in shapes:
        for frame in range(frames):
            for row in range(height):
                indices.extend(range(1 + shift + row * POSITION_ROW_STRIDE, width + 1 + shift + row * POSITION_ROW_STRIDE))
            shift += POSITION_FRAME_STRIDE
    return torch.tensor(indices, dtype=torch.int64, device=device)[None]


class FixedTower(nn.Module):
    def __init__(self, *, decoder=False):
        super().__init__()
        self.is_decoder = decoder
        width = contract.TRUNK_DIM
        self.t_embedding = TimestepEmbedding(dim=TIME_EMBED_DIM)
        self.t_proj = nn.ModuleDict({key: nn.Linear(TIME_EMBED_DIM, 2 * width) for key in ('VideoTensor', 'AudioTensor')})
        self.input_projections = nn.ModuleDict()
        if not decoder:
            self.input_projections['TextEncodingTensor'] = Projection(
                nn.Sequential(nn.Linear(contract.TEXT_DIM, PROJECTION_HIDDEN_DIM), nn.GELU(),
                              nn.Linear(PROJECTION_HIDDEN_DIM, width), RMSNorm(width)),
                input_channels=contract.TEXT_DIM)
        video_channels = contract.LATENT_CHANNELS if decoder else contract.PACKED_LATENT_CHANNELS
        self.input_projections['VideoTensor'] = Projection(
            nn.Linear(video_channels, width), input_channels=video_channels, move_input=True)
        self.input_projections['AudioTensor'] = Projection(
            nn.Sequential(nn.Linear(AUDIO_CHANNELS, PROJECTION_HIDDEN_DIM), nn.GELU(),
                          nn.Linear(PROJECTION_HIDDEN_DIM, width)),
            input_channels=AUDIO_CHANNELS, move_input=True)
        self.registers = nn.Parameter(torch.empty(1, contract.REGISTER_TOKENS, width))
        self.core = PolicyTransformer(decoder=decoder)
        self.output_projections = nn.ModuleDict()
        for key, channels in (('VideoTensor', contract.LATENT_CHANNELS), ('AudioTensor', AUDIO_CHANNELS)):
            layer = nn.Sequential(RMSNorm(width), nn.Linear(width, channels)) if decoder else nn.Linear(width, width)
            self.output_projections[key] = Projection(layer, input_channels=width, move_output=decoder or key == 'VideoTensor')
        source_tokens = contract.DECODER_SOURCE_TOKENS if decoder else contract.ENCODER_SOURCE_TOKENS
        self.register_buffer('_rope_indices', torch.empty((1, source_tokens), dtype=torch.int64), persistent=False)
        self._runtime_ready = False
        self._target_prefix_reuse = not decoder
        self._target_chunk = None
        self._target_rope = None
        self._target_encoder_calls = 0
        self._prepared_first = None

    def initialize_runtime_buffers(self, device):
        positions = fixed_rope_indices(decoder=self.is_decoder, device='cpu')
        self._rope_indices = positions.to(device)
        self.core.rope_cache_builder.prepare(positions, device)
        self._runtime_ready = True
        prepare_target_tower(self)

    def condition_input(self, projected, key, time, *, index, target_index):
        """Apply timestep conditioning to the noisy target slot."""
        if index == target_index:
            drv = self.t_proj[key](self.t_embedding(time))
            tm, ts = drv[:, None, :].chunk(2, dim=-1)
            projected = modulate(projected, tm[0:1], 1 + ts[0:1])
        return projected

    def target_taps(self, features, target_chunk):
        """Encoder taps for the action expert: padded to the depth-3 layout the dense ActionExpert expects."""
        return pad_target_taps(features, target_chunk)

    def forward(tower, *args, t, x_mod=None, extra_kwargs=None, encoder_sp=False):
        if tower.training or torch.is_grad_enabled():
            raise RuntimeError('Fixed VideoAction requires eval() and no_grad()/inference_mode()')
        if not tower._runtime_ready:
            raise RuntimeError('Initialize Neuron runtime buffers before pruning')
        if extra_kwargs:
            raise ValueError('Target pruning only supports the fixed inference layout')
        if encoder_sp and (tower.is_decoder or not getattr(tower.core, '_encoder_sp_enabled', False)):
            raise ValueError('Encoder SP requires initialized encoder-only state')
        if tower._prepared_first is not None:
            if tower._target_encoder_calls == 0:
                from praxis.aws_trainium.model.neuron.encoder_preparation import resume_first_forward
                return resume_first_forward(tower, args[-1][0], t[0])
            tower._prepared_first[2]['delegated_second'] += 1
        if tower.is_decoder:
            # Decoder geometry has no clean history, so it is the same at every depth;
            # only the target slot's rope rows move. The sampler binds them, so they
            # arrive as a graph input and one decoder graph serves every depth.
            target, (plan, _), rope = None, tower._target_plans[0], tower._target_rope
        else:
            target = tower._target_chunk
            plan, rope = tower._target_plans[target]
        prefix_reuse = not tower.is_decoder and getattr(tower, '_target_prefix_reuse', False)
        reuse_now = prefix_reuse and tower._target_encoder_calls == 1
        prefix_tokens = len(plan.source_indices) - plan.chunk_tokens
        if isinstance(t, torch.Tensor):
            t = [t]
        if len(t) != 1 or len(args) != (1 if tower.is_decoder else 3 + target):
            raise ValueError('Expected one future slot and its retained history')
        slots = list(range(len(args)))
        if reuse_now:
            slots = [len(args) - 1]
        expected = ([contract.DECODER_SHAPE] if tower.is_decoder else
                    [contract.TEXT_SHAPE, contract.ANCHOR_SHAPE] +
                    [contract.FUTURE_SHAPE] * (contract.SOURCE_HISTORY_SLOTS + contract.SOURCE_FUTURE_SLOTS))
        for index in slots:
            slot = args[index]
            if not isinstance(slot, list) or len(slot) != 1 or (not isinstance(slot[0], torch.Tensor)):
                raise ValueError('Each retained input slot must be [tensor]')
            if tuple(slot[0].shape) != expected[index]:
                raise ValueError('Input shapes differ from the fixed action full layout')
        tokens = [] if reuse_now else [tower.registers.expand(1, -1, -1)]
        for index in slots:
            value = args[index][0]
            key = 'TextEncodingTensor' if not tower.is_decoder and index == 0 else 'VideoTensor'
            projected = tower.input_projections[key]([value])[0].flatten(1, -2)
            projected = tower.condition_input(projected, key, t[0], index=index, target_index=slots[-1])
            tokens.append(projected)
        x = torch.cat(tokens, dim=1)
        expected_tokens = plan.chunk_tokens if reuse_now else len(plan.source_indices)
        if x.shape[1] != expected_tokens:
            raise ValueError('Pruned input tokens do not match the source geometry')
        modulation = None
        if tower.is_decoder:
            if x_mod is None or len(x_mod) != 1:
                raise ValueError('Decoder requires one target modulation')
            # The compact conditioning: one row per 2x2 spatial block of the decoder grid (the
            # encoder's projected features at latent resolution), after zero register rows.
            # CompactModulation broadcasts each row over its block.
            value = x_mod[0][0].movedim(1, -1).flatten(1, -2)
            modulation = torch.cat((torch.zeros_like(x[:, :contract.REGISTER_TOKENS]), value), dim=1)
        elif x_mod is not None:
            raise ValueError('Encoder pruning does not accept cross modulation')
        core = tower.core
        cp_decoder = tower.is_decoder and getattr(core, '_context_parallel', False)
        if cp_decoder:
            from praxis.aws_trainium.model.neuron.decoder_cp import LAYOUT
            x = LAYOUT.take(x, tower._cp_rank)
            modulation = LAYOUT.take_compact(modulation, tower._cp_rank)
            rope = LAYOUT.take(rope, tower._cp_rank)
        core.tap_features = []
        if reuse_now:
            if len(tower._prefix_key_values) != len(core.blocks):
                raise RuntimeError('Missing first-step prefix cache')
            core.tap_block0_input = torch.cat((tower._prefix_embedding, x), dim=1)
            reuse_tables = getattr(tower, '_encoder_rope_norm_reuse_tables', None)
            rope = rope[:, prefix_tokens:] if reuse_tables is None else reuse_tables[target]
        else:
            core.tap_block0_input = x
            if prefix_reuse:
                tower._prefix_embedding = x[:, :prefix_tokens].detach().clone()
                tower._prefix_key_values, tower._prefix_taps = ([], {})
        sp_len = x.shape[1] if encoder_sp and prefix_reuse else None
        from praxis.aws_trainium.model.neuron.encoder_preparation import (sp_kwargs, sp_shard_stream, sp_gather_stream,
            sp_attention_input, sp_tap)
        x = sp_shard_stream(core, x, sp_len)
        gathered = None
        for index in range(len(core.blocks)):
            if prefix_reuse:
                block = core.blocks[index]
                attention_input = sp_attention_input(block, x, gathered, sp_len)
                if reuse_now:
                    key, value = tower._prefix_key_values[index]
                    attention = block._prefix_reuse(attention_input, rope, key, value, **sp_kwargs(sp_len))
                else:
                    attention, key, value = block._prefix_collect(attention_input, rope, plan.mask, prefix_tokens, **sp_kwargs(sp_len))
                    tower._prefix_key_values.append((key, value))
                x = x + attention
                x = x + block.ffn_branch(x, sp_len)
            else:
                x = core.block_forward(index, x, rope, modulation, {'block_mask': LAYOUT.mask() if cp_decoder else plan.mask})
            gathered = None
            if index in core.tap_blocks:
                tap = sp_tap(x, sp_len)
                gathered = None if sp_len is None else tap
                if reuse_now:
                    core.tap_features.append(torch.cat((tower._prefix_taps[index], tap), dim=1))
                else:
                    core.tap_features.append(tap)
                    if prefix_reuse:
                        tower._prefix_taps[index] = tap[:, :prefix_tokens].detach().clone()
        if not tower.is_decoder:
            tower._target_taps = (tower.target_taps(core.tap_features, target), core.tap_block0_input.detach())
            tower._target_encoder_calls += 1
            if tower._target_encoder_calls == 2:
                return None
        x = sp_gather_stream(x, sp_len, gathered)
        frames, height, width = (contract.DECODER_SHAPE if tower.is_decoder else contract.FUTURE_SHAPE)[2:]
        if cp_decoder:
            from praxis.aws_trainium.model.neuron.decoder_cp import gather_projected_spatial
            local = tower.output_projections["VideoTensor"].proj(x[:, LAYOUT.globals:])
            projected = gather_projected_spatial(local)
            return [[projected.reshape(1, frames, height, width, contract.DECODER_SHAPE[1]).movedim(-1, 1)]]
        rows = x[:, -plan.chunk_tokens:].reshape(1, frames, height, width, x.shape[-1])
        value = tower.output_projections['VideoTensor']([rows])[0]
        return [[value]]


class UnpatchDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = FixedTower(decoder=True)

    def forward(self, slot, *, t, x_mod, extra_kwargs=None):
        value = slot[0]
        b, channels, frames, height, width = value.shape
        value = value.reshape(b, channels // 4, 2, 2, frames, height, width).permute(0, 1, 4, 5, 2, 6, 3).reshape(b, channels // 4, frames, height * 2, width * 2)
        # The modulation stays at latent resolution: CompactModulation reads one row per 2x2
        # block of the decoder grid.
        value = self.decoder([value], t=t, x_mod=[[x_mod[0][0]]], extra_kwargs=extra_kwargs)[0][0]
        b, channels, frames, height, width = value.shape
        packed = value.reshape(b, channels, frames, height // 2, 2, width // 2, 2).permute(0, 1, 4, 6, 2, 3, 5).reshape(b, channels * 4, frames, height // 2, width // 2)
        return [[packed]]


class Denoiser(nn.Module):

    def __init__(self):
        super().__init__()
        self.encoder = FixedTower()
        self.decoder = UnpatchDecoder()

    def encode(self, *args, t, extra_kwargs=None):
        return self.encoder(*args, t=t, extra_kwargs=extra_kwargs)

    def decode(self, *args, t, cache, extra_kwargs=None):
        return self.decoder(*args[-len(t):], t=t, x_mod=cache, extra_kwargs=extra_kwargs)

    def forward(self, *args, t, extra_kwargs=None):
        cache = self.encode(*args, t=t, extra_kwargs=extra_kwargs)
        return self.decode(*args, t=t, cache=cache, extra_kwargs=extra_kwargs)

class VideoActionModel(nn.Module):

    def __init__(self, *, device='meta', dtype=torch.bfloat16):
        super().__init__()
        if dtype is not torch.bfloat16:
            raise ValueError('This fixed production profile uses BF16 weights')
        with torch.device(device):
            self.denoiser = Denoiser()
            self.action_expert = ActionExpert(
                action_patch_dim=contract.ACTION_PATCH_DIM,
                proprio_patch_dim=contract.ACTION_DIM, trunk_dim=contract.TRUNK_DIM)
        self.to(dtype=dtype)
        for module in self.modules():
            if isinstance(module, NeuronMoE):
                module.expert_bias = module.expert_bias.float()
        for tower in (self.denoiser.encoder, self.denoiser.decoder.decoder):
            for block in tower.core.blocks:
                block.s = block.s.float()
        self.requires_grad_(False)
        self.eval()

    def initialize_runtime_buffers(self, device):
        self.denoiser.encoder.initialize_runtime_buffers(device)
        self.denoiser.decoder.decoder.initialize_runtime_buffers(device)
        self.action_expert.initialize_runtime_buffers(device)

    def euler_step(self, value, velocity, dt):
        """One Euler update of a sampled tensor; compiled with the model graphs."""
        return value + dt * velocity.to(value.dtype)
