"""The two supported placements, independent of Torch and native runtime state."""
from copy import deepcopy
from dataclasses import dataclass

from praxis.aws_trainium.model import contract

PROFILING_FLAGS = (
    'RUNWAY_LATENCY_BREAKDOWN', 'RUNWAY_DEVICE_PROFILE_DIR',
    'RUNWAY_RECORD_DIR', 'RUNWAY_MOE_SCORE_DUMP',
)


@dataclass(frozen=True)
class ExecutionLayout:
    name: str
    physical_devices: tuple[int, ...]
    worker_count: int
    policy_ranks: tuple[int, ...]
    vae_ranks: tuple[int, ...]
    tp_partitions: tuple[tuple[int, ...], ...]
    cfg_partitions: tuple[tuple[int, ...], ...]
    supported_profiling_flags: tuple[str, ...]

    @property
    def shared(self):
        return self.policy_ranks == self.vae_ranks

    @property
    def ranks(self):
        return tuple(range(self.worker_count))

    def roles_for(self, rank):
        if type(rank) is not int or rank not in self.ranks:
            raise ValueError('Rank is outside the execution layout')
        return tuple(role for role, ranks in (('policy', self.policy_ranks), ('vae', self.vae_ranks))
                     if rank in ranks)

    def needs_frames(self, rank):
        return 'vae' in self.roles_for(rank)

    def description(self, base_contract):
        """Describe placement without mutating the fixed model specification."""
        description = deepcopy(base_contract)
        description.update(WORLD_SIZE=self.worker_count,
                           PHYSICAL_DEVICES=self.physical_devices,
                           EXECUTION_LAYOUT=self.name)
        if self.shared:
            for feature in ('auxiliary_vae', 'auxiliary_metadata_gather_broadcast',
                            'auxiliary_payload_policy_group'):
                description['ENABLED_FEATURES'][feature] = False
        return description


_POLICY_RANKS = tuple(range(contract.POLICY_WORKERS))
_VAE_RANKS = tuple(range(contract.POLICY_WORKERS, contract.WORLD_SIZE))
SHARED_LAYOUT = ExecutionLayout(
    name='shared_policy_vae_sequential', physical_devices=(0, 1),
    worker_count=contract.POLICY_WORKERS,
    policy_ranks=_POLICY_RANKS, vae_ranks=_POLICY_RANKS,
    tp_partitions=(_POLICY_RANKS,), cfg_partitions=(),
    supported_profiling_flags=('RUNWAY_MOE_SCORE_DUMP',),
)
SEPARATE_LAYOUT = ExecutionLayout(
    name='separate_policy_vae', physical_devices=contract.PHYSICAL_DEVICES,
    worker_count=contract.WORLD_SIZE,
    policy_ranks=_POLICY_RANKS, vae_ranks=_VAE_RANKS,
    tp_partitions=(_POLICY_RANKS, _VAE_RANKS),
    cfg_partitions=tuple((r, r + 12) for r in range(4)) + tuple((r, r + 4) for r in range(4, 8)),
    supported_profiling_flags=PROFILING_FLAGS,
)


def resolve_layout(devices):
    if type(devices) is not int or devices not in (2, 4):
        raise ValueError('Only two shared chips or four separate chips are supported')
    return SHARED_LAYOUT if devices == 2 else SEPARATE_LAYOUT
