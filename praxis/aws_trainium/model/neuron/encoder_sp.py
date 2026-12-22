"""Encoder-only BF16 sequence parallelism of the chunk-policy model, adapted from AWS PR32 (983d7cce).

Residual rows are sharded; attention and routing see only full real rows. The SP
collectives and row-parallel exits are parallel.py's (sp_gather, row_parallel_finish
with sp_len), the stream helpers encoder_preparation.py's. This module only turns
the encoder pass on: contract flag encoder_sequence_parallel, the core's rank
buffer, and the compiled encoder forward that passes encoder_sp=True.
"""
from praxis.aws_trainium.model import contract
from praxis.aws_trainium.model.contract import POLICY_WORKERS
from .parallel import get_sp_padded_len, sp_rank_tensor

def enabled():
    value=contract.ENABLED_FEATURES.get('encoder_sequence_parallel',False)
    if type(value) is not bool:raise ValueError('encoder_sequence_parallel must be bool')
    return value


def initialize_encoder(model,device):
    core=model.denoiser.encoder.core
    core._encoder_sp_enabled=enabled()
    if not core._encoder_sp_enabled:return
    if (not model.denoiser.encoder._target_prefix_reuse or POLICY_WORKERS not in (4,8)
            or contract.ENABLED_FEATURES.get('moe_kernel')!='nkilib_i'):
        raise ValueError('Encoder SP requires the qualified BF16 TP8/EP8 prefix path')
    core.register_buffer('_sp_rank',sp_rank_tensor(device),persistent=False)


def bind_encoder_forward(model):
    core=model.denoiser.encoder.core
    if not enabled():return
    if not core._encoder_sp_enabled or not hasattr(core,'_sp_rank'):
        raise ValueError('Initialize encoder SP before compilation')
    original=model.denoiser.encoder.forward
    def captured(*args,**kwargs):
        return original(*args,encoder_sp=True,**kwargs)
    g=model.geometry
    first=g.global_tokens+(g.depth+1)*g.chunk_tokens
    captured.encoder_sequence_parallel=True
    captured.encoder_sp_layers=len(core.blocks)
    captured.encoder_sp_passes=((first,get_sp_padded_len(first)//POLICY_WORKERS),
                               (g.chunk_tokens,get_sp_padded_len(g.chunk_tokens)//POLICY_WORKERS))
    captured.encoder_sp_prefix_kv_rows=g.global_tokens+g.depth*g.chunk_tokens
    captured.encoder_sp_canonical_tap_rows=first
    model.denoiser.encoder.forward=captured
