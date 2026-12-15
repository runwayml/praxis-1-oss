"""Compatibility entrypoints for the shared TP8 policy/VAE execution layout."""
from dataclasses import dataclass
from .execution_layout import SHARED_LAYOUT
from . import parallel_runtime as runtime

WORKERS = SHARED_LAYOUT.worker_count
RANKS = SHARED_LAYOUT.ranks
TP_PARTITIONS = SHARED_LAYOUT.tp_partitions


@dataclass(frozen=True)
class CombinedHierarchy8:
    world_group: runtime.ParallelGroup
    attention_group: runtime.ParallelGroup


def get_combined_hierarchy():
    """Return validated existing groups; shared workers have no cross-role group."""
    runtime.validate_parallel_runtime(SHARED_LAYOUT)
    return CombinedHierarchy8(runtime.get_world_group(), runtime.get_tp_group())


def initialize_combined_runtime(rank, init_method):
    return runtime.initialize_parallel_runtime(rank, init_method, layout=SHARED_LAYOUT)


def shutdown_combined_runtime():
    runtime.shutdown_parallel_runtime()
