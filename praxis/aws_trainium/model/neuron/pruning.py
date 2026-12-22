from dataclasses import dataclass
from types import MethodType
import torch
from praxis.aws_trainium.model import contract
from .attention import AttentionRegion, PolicyMask

@dataclass(frozen=True)
class TargetPlan:
    target_chunk: int
    decoder: bool
    global_tokens: int
    chunk_tokens: int
    source_indices: tuple
    mask: PolicyMask

def target_plan(target_chunk, *, decoder=False):
    if type(target_chunk) is not int or target_chunk not in range(contract.MAX_HISTORY + 1):
        raise ValueError('Expected history depth 0..3')
    globals_, chunk = ((contract.REGISTER_TOKENS, contract.DECODER_CHUNK_TOKENS) if decoder else
                       (contract.ENCODER_GLOBAL_TOKENS, contract.CHUNK_TOKENS))
    clean = 0 if decoder else target_chunk
    prefix = globals_ + clean * chunk
    start = globals_ + ((0 if decoder else contract.SOURCE_HISTORY_SLOTS) + target_chunk) * chunk
    indices = tuple(range(prefix)) + tuple(range(start, start + chunk))
    regions = [AttentionRegion(0, globals_, ((0, globals_),))]
    for index in range(clean + 1):
        first, last = globals_ + index * chunk, globals_ + (index + 1) * chunk
        regions.append(AttentionRegion(first, last, ((0, last),)))
    return TargetPlan(target_chunk, decoder, globals_, chunk, indices,
                      PolicyMask(len(indices), len(indices), tuple(regions)))

def prepare_target_tower(tower):
    from .prefix_cache import collect_prefix, reuse_prefix
    tower._target_plans = {}
    # Gather on host: a device gather is one more compiled program per depth.
    prepared = tower.core.rope_cache_builder.prepared.cpu()
    for target in range(contract.MAX_HISTORY + 1):
        plan = target_plan(target, decoder=tower.is_decoder)
        indices = torch.tensor(plan.source_indices, dtype=torch.int64, device='cpu')
        rope = prepared.index_select(1, indices).to(tower._rope_indices.device)
        tower._target_plans[target] = plan, rope
    if tower.is_decoder and len({(plan.mask, len(plan.source_indices)) for plan, _ in tower._target_plans.values()}) != 1:
        raise ValueError('Decoder target geometry must not depend on history depth')
    if not tower.is_decoder:
        for block in tower.core.blocks:
            block._prefix_collect = MethodType(collect_prefix, block.mha)
            block._prefix_reuse = MethodType(reuse_prefix, block.mha)
