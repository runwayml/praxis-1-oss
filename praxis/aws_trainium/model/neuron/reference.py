import torch
from torch import nn
from praxis.aws_trainium.model import contract
from .moe import NeuronMoE


class FixedRoPE(nn.Module):

    def __init__(self, dim, effective_dim=None, base=5000000, efficient_cache_max=1000000):
        super().__init__()
        self.dim = dim
        self.effective_dim = dim if effective_dim is None else effective_dim
        self.base = base
        self.efficient_cache_max = efficient_cache_max
        self.register_buffer('prepared', torch.empty(0), persistent=False)

    def prepare(self, positions, device):
        positions = positions.detach().cpu()
        theta = 1.0 / self.base ** (torch.arange(0, self.effective_dim, 2, dtype=torch.float32) / self.effective_dim)
        theta = torch.cat((theta, torch.zeros((self.dim - self.effective_dim) // 2)))
        high = ((positions // self.efficient_cache_max).float() * self.efficient_cache_max).double()
        low = (positions % self.efficient_cache_max).float().double()
        high_angle, low_angle = (high[..., None] * theta.double(), low[..., None] * theta.double())
        # Match FP32 cached trig values before FP64 angle composition.
        hc, hs = (high_angle.cos().float().double(), high_angle.sin().float().double())
        lc, ls = (low_angle.cos().float().double(), low_angle.sin().float().double())
        result = torch.stack((hc * lc - hs * ls, hs * lc + hc * ls), dim=-1).float()
        if result.ndim == 3:
            result = result.unsqueeze(0)
        self.prepared = result.to(device)


def configure_neuron_model(*, tp_rank, routed_format='bf16'):
    """Bind native attention, RoPE and MoE classes once per fresh policy worker.

    Call before constructing VideoActionModel; substitutions are process-local.
    The attention and dense FFN modules are TP-aware by construction (core.py).
    Every row-parallel exit, the MoE one included, all-reduces on the TP group
    through parallel.row_parallel_finish, so no reduction is passed in.
    ``routed_format`` is the checkpoint format of the routed experts ('bf16' or 'mxfp8',
    checkpoint.routed_format_of).
    """
    from praxis.aws_trainium.model.architecture import core
    from .flash_attention import NativeFlashSDPA
    from .expert_parallel import NeuronExpertParallelMoE
    if type(tp_rank) is not int or tp_rank not in range(contract.POLICY_WORKERS):
        raise ValueError('Require a policy rank')
    class ConfiguredMoE(NeuronExpertParallelMoE):
        def __init__(self):
            super().__init__(tp_rank=tp_rank, routed_format=routed_format)
    class PolicySDPA(NativeFlashSDPA):
        def forward(self, q, k, v, block_mask=None, **kwargs):
            return super().forward(q, k, v, block_mask=block_mask)
    core.FlexSDPA, core.RoPECacheBuilder, core.EPMoE = PolicySDPA, FixedRoPE, ConfiguredMoE

def compile_regions(model, *, backend='neuron', action_velocity=True):
    """Compile one full graph per model: encoder tower, decoder tower, action expert.

    Each graph covers the model's whole forward, its MoE layers included. Dynamo
    specializes the encoder per history depth and sampler step and the action
    expert per sampler step; one decoder graph serves every depth. The action
    expert compiles `velocity`, behind an eager forward that binds per-depth
    inputs (unless ``action_velocity`` is False: the chunk policy compiles its
    split-attention steps instead). The encoder graphs also build the expert's taps (FixedTower.target_taps:
    padded to the depth-3 layout for the dense ActionExpert), and the sampler's
    Euler update is compiled, so no request runs an eager device op. The
    encoder prefix pass is compiled the same way by EncoderPrefixRunner.
    """
    from praxis.aws_trainium.model.architecture import core
    # Build the nkilib projection kernels (gated by contract.ENABLED_FEATURES) before
    # any forward that calls them compiles. Each kernel packs a copy of its module's
    # weights, so this must run after load_checkpoint, which is why it is not in the
    # module constructors (they run on meta). Mirrors the MoE compile_sparse_experts hook.
    from .kernels.gated_oproj_kernel import configure_model, bind_request_guards
    configure_model(model)
    from .kernels.rope_norm_kernel import configure_model as configure_rope_norm, bind_request_guards as bind_rope_guards
    configure_rope_norm(model)
    for submodule in model.modules():
        if isinstance(submodule, (core.MultiheadAttention, core.SwiGLUFFN)):
            submodule.prepare_kernels()
        if isinstance(submodule, NeuronMoE):
            # Identity: the expert stages are traced into the enclosing model graph.
            submodule.compile_sparse_experts(lambda function: function, token_chunk_size=contract.EXPERT_TOKEN_CHUNK_SIZE,
                adaptive_chunks=True, suppress_padding_routes=True, local_accumulation=True)
    bind_request_guards(model)
    bind_rope_guards(model)
    from .decoder_cp import prepare_model
    prepare_model(model)
    from .encoder_sp import bind_encoder_forward
    bind_encoder_forward(model)
    graphs = ((model.denoiser.encoder, 'forward'), (model.denoiser.decoder, 'forward'),
              *(((model.action_expert, 'velocity'),) if action_velocity else ()), (model, 'euler_step'))
    for module, name in graphs:
        setattr(module, name, torch.compile(getattr(module, name), backend=backend, fullgraph=True, dynamic=False))
    return len(graphs)
