"""Shared worker startup after rank isolation, with placement-owned capabilities."""
import os

from praxis.aws_trainium.model import contract
from .execution_layout import PROFILING_FLAGS


def validate_instrumentation(layout, *, streaming=False):
    """Reject unsupported hooks before allocating processes or importing Torch."""
    unsupported = tuple(name for name in PROFILING_FLAGS
                        if streaming or name not in layout.supported_profiling_flags)
    if any(os.environ.get(name) for name in unsupported):
        scope = 'Streaming timings' if streaming else f'Execution layout {layout.name}'
        raise ValueError(f'{scope} requires these instrumentation flags to be unset: '
                         + ', '.join(unsupported))


def initialize_worker(layout, rank, rendezvous, config_values):
    """Return a loaded factory and startup evidence for one isolated native rank."""
    validate_instrumentation(layout)
    from . import parallel_runtime
    factory = None
    try:
        evidence = parallel_runtime.initialize_parallel_runtime(rank, rendezvous, layout=layout)
        # Do not move these imports above runtime initialization: every process
        # must select its core before Torch or the Neuron backend is imported.
        import torch
        from .backend import NeuronBackendConfig, NeuronPolicyFactory
        torch._dynamo.config.recompile_limit = 512
        torch._dynamo.config.accumulated_recompile_limit = 4096
        evidence['compile_limits'] = dict(
            recompile_limit=torch._dynamo.config.recompile_limit,
            accumulated_recompile_limit=torch._dynamo.config.accumulated_recompile_limit)
        if 'RUNWAY_RECORD_DIR' in layout.supported_profiling_flags:
            from tools import record_components
            record_components.install(rank=rank)
        if 'RUNWAY_MOE_SCORE_DUMP' in layout.supported_profiling_flags:
            from tools import calibrate_expert_bias
            calibrate_expert_bias.install(rank=rank)
        if layout.shared:
            from .combined import CombinedPolicyFactory
            factory_type = CombinedPolicyFactory
        else:
            factory_type = NeuronPolicyFactory
        factory = factory_type(NeuronBackendConfig(**config_values), tp_degree=contract.POLICY_WORKERS)
        factory.load()
        device = torch.device('neuron', rank)
        residency = {}
        for role in layout.roles_for(rank):
            model = factory.model if role == 'policy' else factory.vae.core
            if {parameter.device for parameter in model.parameters()} != {device}:
                raise RuntimeError(f'{role} model must reside on the worker-owned Neuron device')
            residency[f'{role}_device'] = str(device)
        if layout.shared:
            residency['both_models_loaded'] = True
        evidence['resident_models'] = residency
        if 'RUNWAY_LATENCY_BREAKDOWN' in layout.supported_profiling_flags:
            from tools import latency_breakdown
            latency_breakdown.install(rank=rank, factory=factory)
        if 'RUNWAY_DEVICE_PROFILE_DIR' in layout.supported_profiling_flags:
            from tools import device_profile
            device_profile.install(rank=rank, factory=factory)
        return factory, evidence
    except BaseException as error:
        try:
            shutdown_worker(factory)
        except BaseException as cleanup_error:
            error.add_note(f'Worker initialization cleanup failed: {cleanup_error}')
        raise


def shutdown_worker(factory):
    """Attempt every owned cleanup stage, even if model or bridge cleanup fails."""
    from .parallel_runtime import shutdown_parallel_runtime
    errors = []
    if factory is not None:
        for stage, owner in (('factory', factory), ('bridge', getattr(factory, 'auxiliary_bridge', None))):
            if owner is not None:
                try:
                    owner.close()
                except BaseException as error:
                    errors.append((stage, error))
    try:
        shutdown_parallel_runtime()
    except BaseException as error:
        errors.append(('runtime', error))
    if errors:
        detail = '; '.join(f'{stage}: {type(error).__name__}: {error}' for stage, error in errors)
        raise RuntimeError(f'Worker cleanup failed ({detail})') from errors[0][1]
