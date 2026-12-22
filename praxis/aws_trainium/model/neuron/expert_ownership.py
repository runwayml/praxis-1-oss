from dataclasses import dataclass

from praxis.aws_trainium.model.contract import POLICY_WORKERS

MOE_TP_DEGREES = (1, 2, 4, 8)


def moe_tp_coordinates(rank, tp_degree):
    """Return (expert group, intermediate shard) of a policy rank for a routed TP degree.

    The 8 ranks form ``8 // tp_degree`` expert groups of ``tp_degree`` consecutive ranks.
    Rank ``r`` is in group ``r // tp_degree`` and holds intermediate shard ``r % tp_degree``.

    Example:

        >>> moe_tp_coordinates(5, 2)
        (2, 1)
    """
    if type(tp_degree) is not int or tp_degree not in MOE_TP_DEGREES:
        raise ValueError(f'Routed TP degree must be one of {MOE_TP_DEGREES}, not {tp_degree!r}')
    if type(rank) is not int or rank not in range(POLICY_WORKERS):
        raise ValueError(f'Policy rank must be 0..POLICY_WORKERS-1, not {rank!r}')
    return rank // tp_degree, rank % tp_degree


def validate_owned_expert_ids(ids, *, num_experts, local_experts):
    if (not isinstance(ids, (list, tuple)) or len(ids) != local_experts
            or any(type(i) is not int or not 0 <= i < num_experts for i in ids)
            or len(set(ids)) != local_experts):
        raise ValueError('Invalid local expert IDs')
    return tuple(ids)


def routed_module_name(name):
    for suffix in ('.routed.gate_up_weight', '.routed.down_weight'):
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return None


def routed_scale_module_name(name):
    """Return the expert layer of an MXFP8 routed weight scale, else None.

    A scale splits like its weight: by expert on dim 0, and by the routed TP degree on the
    intermediate dimension.

    Example:

        >>> routed_scale_module_name('m.routed.down_weight_scale'), routed_scale_module_name('m.routed.down_weight')
        ('m', None)
    """
    for suffix in ('.routed.gate_up_weight_scale', '.routed.down_weight_scale'):
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return None


@dataclass(frozen=True)
class ExpertOwnershipPlan:
    num_experts: int
    layers: dict

    def ids_for(self, name, rank):
        if name in self.layers:
            return self.layers[name][rank]
        width = self.num_experts // POLICY_WORKERS
        return tuple(range(rank * width, (rank + 1) * width))

    def group_ids_for(self, name, rank, tp_degree=1):
        """Return the experts of the expert group of ``rank``, in local row order.

        The group holds the placement rows of its ``tp_degree`` ranks, in rank order. With
        ``tp_degree`` 1 this is ``ids_for(name, rank)``.

        Example:

            >>> ExpertOwnershipPlan(128, {}).group_ids_for('m', 3, 2)[:2]
            (32, 33)
        """
        group, _ = moe_tp_coordinates(rank, tp_degree)
        first = group * tp_degree
        return tuple(expert for member in range(first, first + tp_degree)
                     for expert in self.ids_for(name, member))


def validate_expert_ownership_plan(value, *, expert_parallel_degree,
                                 layer_expert_counts, checkpoint_metadata_sha256):
    if (not isinstance(value, dict) or value.get('schema_version') != 1
            or type(value.get('expert_parallel_degree')) is not int
            or value['expert_parallel_degree'] != expert_parallel_degree
            or expert_parallel_degree != POLICY_WORKERS
            or value.get('checkpoint_metadata_sha256') != checkpoint_metadata_sha256):
        raise ValueError('Expert placement does not match this checkpoint and TP8/EP8')
    experts, layers = value.get('num_experts'), value.get('layers')
    if (type(experts) is not int or experts <= 0 or experts % POLICY_WORKERS
            or not layer_expert_counts or set(layer_expert_counts.values()) != {experts}
            or not isinstance(layers, dict) or not layers
            or not set(layers) <= set(layer_expert_counts)):
        raise ValueError('Expert placement layers/counts differ')
    result = {}
    for name, ranks in layers.items():
        if not isinstance(ranks, (list, tuple)) or len(ranks) != POLICY_WORKERS:
            raise ValueError('Placement must specify all eight ranks')
        ids = tuple(validate_owned_expert_ids(row, num_experts=experts,
                    local_experts=experts // POLICY_WORKERS) for row in ranks)
        if sorted(i for row in ids for i in row) != list(range(experts)):
            raise ValueError('Placement must be a complete expert permutation')
        result[name] = ids
    return ExpertOwnershipPlan(experts, result)
