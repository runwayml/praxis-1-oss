import torch.distributed as dist
from torch_neuronx.distributed import mesh_registry
from .parallel_runtime import get_tp_group, get_cfg_group, get_world_group, TP_PARTITIONS, CFG_PARTITIONS, WORLD_SIZE
from praxis.aws_trainium.model.contract import POLICY_WORKERS

class NativeHierarchy16:

    def __init__(self, attention_group):
        self.attention_group = attention_group

def initialize_hierarchy16(*, compile_backend='neuron'):
    if not dist.is_initialized() or dist.get_world_size() != WORLD_SIZE or compile_backend != 'neuron':
        raise ValueError('Require native sixteen-worker world')
    world, attention, cross = (get_world_group(), get_tp_group(), get_cfg_group())
    if (world.world_size, attention.world_size, cross.world_size) != (WORLD_SIZE, POLICY_WORKERS, 2):
        raise ValueError('Require native TP8 and CFG2 groups')
    parts = [list(partition) for partition in TP_PARTITIONS]
    cross_parts = [list(partition) for partition in CFG_PARTITIONS]
    for group, expected in ((attention, parts), (cross, cross_parts)):
        if list(group.ranks) != next((p for p in expected if dist.get_rank() in p)):
            raise ValueError('Group ranks disagree with fixed physical mesh')
        actual = mesh_registry.get_all_replica_groups(group.device_group.group_name)
        if [list(p) for p in actual] != expected:
            raise ValueError('Compiler replica groups disagree with physical mesh')
    return NativeHierarchy16(attention)
