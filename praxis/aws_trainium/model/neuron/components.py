"""Native model loading shared by separate-role and colocated workers.

Runtime initialization and scheduling belong to the factories. Keep model and
SDK imports inside the loaders, after the worker has isolated its Neuron core.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from praxis.aws_trainium.model import contract

if TYPE_CHECKING:
    import torch
    from praxis.aws_trainium.model.architecture.model import VideoActionModel
    from .backend import NeuronBackendConfig
    from .encoder_preparation import EncoderPrefixRunner
    from .frame_upload import RankFrameUploader
    from .history_norm_compile import HistoryNorm
    from .parallel_runtime import ParallelGroup
    from .vae import NeuronCausalVAE


@dataclass(frozen=True)
class PolicyComponents:
    model: VideoActionModel
    text: torch.Tensor
    load_report: dict[str, object]
    encoder_preparation: EncoderPrefixRunner


@dataclass(frozen=True)
class VAEComponents:
    vae: NeuronCausalVAE
    history_norm: HistoryNorm
    frame_uploader: RankFrameUploader


def load_policy_components(config: NeuronBackendConfig, *, rank: int,
                           device: torch.device) -> PolicyComponents:
    """Load one policy TP shard and its compiled encoder preparation path."""
    from praxis.aws_trainium.model.architecture import model as architecture, text
    from .checkpoint import load_checkpoint, routed_format_of
    from .encoder_preparation import EncoderPrefixRunner
    from .ownership_io import read_ownership_document, ownership_document_sha256
    from .reference import configure_neuron_model, compile_regions

    # The checkpoint format determines parameter dtypes and shapes. It must be
    # selected before the meta model is constructed, including for MXFP8.
    configure_neuron_model(tp_rank=rank, routed_format=routed_format_of(config.checkpoint_path))
    model = architecture.VideoActionModel(device='meta')
    ownership = read_ownership_document(config.expert_ownership_plan_path)
    expected = config.expert_ownership_plan_sha256
    if expected is not None and ownership_document_sha256(ownership) != expected:
        raise ValueError('Expert placement changed since benchmark startup')
    report = load_checkpoint(model, config.checkpoint_path,
        tp_rank=rank, device=device, expert_ownership_plan=ownership)
    model.initialize_runtime_buffers(device)
    cached_text = text.load_cached_text(config.text_cache, device=device)
    compile_regions(model, backend='neuron')
    preparation = EncoderPrefixRunner(model, cached_text, compile_backend='neuron')
    return PolicyComponents(model, cached_text, report, preparation)


def load_vae_components(config: NeuronBackendConfig, *, rank: int,
                        group: ParallelGroup, device: torch.device) -> VAEComponents:
    """Load and compile one width-parallel VAE shard and its frame uploader."""
    from .frame_upload import RankFrameUploader
    from .history_norm_compile import install_history_norm_compile
    from .vae import NeuronCausalVAE
    from .vae_parallel import make_native_all_gather, parallelize_encoder_chunk, compile_encoder_chunk

    vae = NeuronCausalVAE.load(config.vae_path, device=device)
    gather = make_native_all_gather(group.device_group, degree=contract.VAE_WORKERS,
                                   compile_backend='neuron')
    vae._chunk = parallelize_encoder_chunk(vae.core, tp_rank=rank,
        tp_degree=contract.VAE_WORKERS, gather_fn=gather, compile_backend='neuron')
    norm = install_history_norm_compile(vae, compile_backend='neuron')
    compile_encoder_chunk(vae, norm, compile_backend='neuron')
    uploader = RankFrameUploader(device=device, pixel_span=vae._chunk.plan.pixel_span)
    return VAEComponents(vae, norm, uploader)
