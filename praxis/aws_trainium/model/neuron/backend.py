from dataclasses import dataclass
from pathlib import Path
import torch
from praxis.aws_trainium.model import contract
from .runtime import configure_native_runtime, fallback_disabled


@dataclass(frozen=True)
class NeuronBackendConfig:
    checkpoint_path: str
    vae_path: str
    text_cache: str
    cache_dir: str
    expert_ownership_plan_path: str
    expert_ownership_plan_sha256: str | None = None


def preflight(config):
    paths = [Path(config.checkpoint_path) / '.metadata', Path(config.vae_path),
             Path(config.text_cache), Path(config.expert_ownership_plan_path)]
    missing = [str(path) for path in paths if not path.is_file()]
    # Core selection is via NEURON_RT_VISIBLE_CORES, not /dev enumeration; ask the
    # runtime how many logical NeuronCores it can see instead of globbing /dev.
    try:
        import torch_neuronx as sdk
        cores = int(sdk.device_count())
    except BaseException:
        cores = 0
    return dict(ready=not missing and cores > 0 and fallback_disabled(),
                missing_files=missing, neuron_cores=cores, fallback_disabled=fallback_disabled())


class NeuronPolicyFactory:
    def __init__(self, config, *, tp_degree=contract.POLICY_WORKERS):
        if tp_degree != contract.POLICY_WORKERS:
            raise ValueError('The benchmark requires TP8/EP8')
        self.config, self.policy = config, None

    def load(self):
        from .aux_bridge import initialize_auxiliary_bridge
        from .components import load_policy_components, load_vae_components
        import torch_neuronx
        if not preflight(self.config)['ready']:
            raise RuntimeError('Missing local assets or native Neuron runtime')
        bridge = self.auxiliary_bridge = initialize_auxiliary_bridge(compile_backend='neuron')
        self.worker_rank = bridge.global_rank
        rank, group = bridge.tp_rank, bridge.tp_group
        device = torch.device('neuron', torch_neuronx.current_device())
        cache = Path(self.config.cache_dir) / f'aux-vae-tp8-rank{self.worker_rank}'
        configure_native_runtime(cache)
        if bridge.role == 'vae':
            components = self.vae_components = load_vae_components(
                self.config, rank=rank, group=group, device=device)
            self.vae = components.vae
            self.history_norm = components.history_norm
            self.frame_uploader = components.frame_uploader
        else:
            components = self.policy_components = load_policy_components(
                self.config, rank=rank, device=device)
            self.model = components.model
            self.text = components.text
            self.load_report = components.load_report
            self.encoder_preparation = components.encoder_preparation

    def __call__(self, *, seed, predict_video):
        from .auxiliary_vae import AuxiliaryPolicy, AuxiliaryVAEPolicy
        from .guard import native_compute_guard
        if predict_video or seed != contract.SEED:
            raise ValueError('The benchmark uses seed1234 and actions-only output')
        if self.auxiliary_bridge.role == 'vae':
            self.policy = AuxiliaryVAEPolicy(self.vae, bridge=self.auxiliary_bridge, seed=seed,
                predict_video=False, compute_guard=native_compute_guard,
                frame_uploader=self.frame_uploader, history_norm_compile=self.history_norm)
        else:
            from praxis.aws_trainium.model.architecture import stream
            self.policy = AuxiliaryPolicy(self.model, self.text, source_stream=stream,
                bridge=self.auxiliary_bridge, seed=seed, predict_video=False,
                compute_guard=native_compute_guard, encoder_preparation=self.encoder_preparation)
        return self.policy

    def close(self):
        if self.policy is not None:
            self.policy.reset()
            self.policy = None
