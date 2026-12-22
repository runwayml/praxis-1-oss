"""Architecture-only policy adapter retaining main model blocks and compile regions.

The shared FixedTower forward retains the TP/cache/projection machinery.
Its only arithmetic addition is t=0 conditioning of clean video embeddings.
"""
import torch
from torch import nn
from praxis.aws_trainium.model import contract
from praxis.aws_trainium.model.architecture.model import FixedTower, UnpatchDecoder, VideoActionModel
from praxis.aws_trainium.model.architecture.core import modulate
from praxis.aws_trainium.model.neuron.pruning import prepare_target_tower
from praxis.aws_trainium.model.neuron.moe import NeuronMoE
from .geometry import PolicyGeometry
from .checkpoint_contract import SUPPORTED_LAYOUT_STAMP


class ChunkPolicyTower(FixedTower):
    def __init__(self, geometry, *, decoder=False):
        super().__init__(decoder=decoder)
        self.geometry = geometry
        self._chunk_policy_geometry = geometry

    def initialize_runtime_buffers(self, device):
        positions = self.geometry.source_positions(decoder=self.is_decoder)
        self._rope_indices = positions.to(device)
        self.core.rope_cache_builder.prepare(positions, device)
        self._runtime_ready = True
        prepare_target_tower(self)

    def condition_input(self, projected, key, time, *, index, target_index):
        # Clean history uses t=0; registers, text and the anchor stay unconditioned.
        if not self.is_decoder and 2 <= index < target_index:
            zero = torch.zeros_like(time)
            drv = self.t_proj[key](self.t_embedding(zero))
            tm, ts = drv[:, None, :].chunk(2, dim=-1)
            return modulate(projected, tm[0:1], 1 + ts[0:1])
        return super().condition_input(projected, key, time,
                                       index=index, target_index=target_index)

    def target_taps(self, features, target_chunk):
        # Unpadded: the samplers read core.tap_features, so the depth-3 padding would be dead work.
        return list(features)


class ChunkPolicyUnpatchDecoder(UnpatchDecoder):
    def __init__(self, geometry):
        nn.Module.__init__(self)
        self.decoder = ChunkPolicyTower(geometry, decoder=True)


class ChunkPolicyDenoiser(nn.Module):
    # Preserve the original Denoiser call/return contract and unpatch algebra.
    from praxis.aws_trainium.model.architecture.model import Denoiser as _Original
    encode, decode, forward = _Original.encode, _Original.decode, _Original.forward

    def __init__(self, geometry):
        super().__init__()
        self.encoder = ChunkPolicyTower(geometry)
        self.decoder = ChunkPolicyUnpatchDecoder(geometry)


class ChunkPolicyModel(VideoActionModel):
    def __init__(self, geometry, *, device='meta', dtype=torch.bfloat16,
                 head_key='actions', layout_stamp=SUPPORTED_LAYOUT_STAMP):
        nn.Module.__init__(self)
        if not isinstance(geometry, PolicyGeometry) or dtype != torch.bfloat16:
            raise ValueError('Require policy geometry and original main BF16 weights')
        if getattr(contract, '_chunk_policy_geometry', None) != (geometry.height, geometry.width, geometry.text_tokens):
            raise RuntimeError('Configure policy geometry before importing/constructing the model')
        from .action_expert import ChunkPolicyActionExpert
        from .preparation import install_embedding_adapters
        install_embedding_adapters()
        self.geometry = geometry
        with torch.device(device):
            self.denoiser = ChunkPolicyDenoiser(geometry)
            self.action_expert = ChunkPolicyActionExpert(head_key=head_key,
                                                        layout_stamp=layout_stamp)
        self.to(dtype=dtype)
        for module in self.modules():
            if isinstance(module, NeuronMoE):
                module.expert_bias = module.expert_bias.float()
        for tower in (self.denoiser.encoder, self.denoiser.decoder.decoder):
            for block in tower.core.blocks:
                block.s = block.s.float()
        self.eval().requires_grad_(False)

    def initialize_runtime_buffers(self, device):
        self.denoiser.encoder.initialize_runtime_buffers(device)
        self.denoiser.decoder.decoder.initialize_runtime_buffers(device)
        g = self.geometry
        self.action_expert.prepare_layout(g.target_positions(),
            num_global_tokens=g.global_tokens, num_clean_frames=g.clean_frames,
            num_noised_frames=g.noised_frames, tokens_per_frame=g.spatial_tokens,
            chunk_size=6, target_chunk=g.depth, device=device)
        self.action_expert.initialize_runtime_buffers(device)
        from praxis.aws_trainium.model.neuron.encoder_sp import initialize_encoder
        initialize_encoder(self, device)


def compile_regions(model, *, backend='neuron', padded_text=False, native_text_key_pack=False):
    """Compile the trunk and split expert with optional fixed-capacity text masking.

    Geometry.text_tokens sets the capacity. With padded_text enabled, pass the
    owned mask and actual length with every sample/prepare request. Install masks
    before compiling either the early K/V producers or the late query graphs.
    """
    from praxis.aws_trainium.model.neuron.reference import compile_regions as original_compile_regions
    if native_text_key_pack and not padded_text:
        raise ValueError('Native text packing requires padded_text=True')
    if padded_text:
        from .text_padding import install_text_padding
        install_text_padding(model, native_key_pack=native_text_key_pack)
    split = contract.ENABLED_FEATURES['action_split_attention']
    layer_parallel = contract.ENABLED_FEATURES['action_expert_layer_parallel']
    if type(split) is not bool or type(layer_parallel) is not bool:
        raise ValueError('action_split_attention and action_expert_layer_parallel must be bool')
    if not split:
        # The masked velocity graph with the projection cache: no layer-parallel K/V.
        if layer_parallel:
            raise ValueError('action_expert_layer_parallel needs action_split_attention')
        return original_compile_regions(model, backend=backend, action_velocity=True)
    if layer_parallel:
        model.action_expert.enable_layer_parallel_kv(
            contract.ENABLED_FEATURES['action_expert_layer_parallel_degree'])
    return (original_compile_regions(model, backend=backend, action_velocity=False)
            + model.action_expert.compile_split_attention(backend=backend))
