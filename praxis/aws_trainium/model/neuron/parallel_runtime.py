"""Own native process groups and compiler metadata for the selected placement."""
from dataclasses import dataclass
from datetime import timedelta
import os
from praxis.aws_trainium.model.contract import WORLD_SIZE, POLICY_WORKERS, VAE_WORKERS
from .execution_layout import ExecutionLayout, SEPARATE_LAYOUT, SHARED_LAYOUT

# Retained for callers that describe the original sixteen-worker topology.
TP_PARTITIONS = SEPARATE_LAYOUT.tp_partitions
CFG_PARTITIONS = SEPARATE_LAYOUT.cfg_partitions
_GROUPS, _OWNED, _REGISTRY_NAMES = {}, [], set()
_STARTED = False
_READY = False
_LAYOUT = None


@dataclass(frozen=True)
class ParallelGroup:
    rank: int
    local_rank: int
    ranks: tuple
    device_group: object
    cpu_group: object

    @property
    def world_size(self):
        return len(self.ranks)


def get_tp_group():
    return _GROUPS['tp']


def get_cfg_group():
    return _GROUPS['cfg']


def get_world_group():
    return _GROUPS['world']


def get_execution_layout():
    if not _READY:
        raise RuntimeError('Parallel runtime has not completed initialization')
    return _LAYOUT


def mesh_tp_sp_cfg_groups(tp_size=POLICY_WORKERS, sp_size=1, cfg_size=2):
    """Return the legacy separate-role mesh; runtime setup uses its selected layout."""
    if (tp_size, sp_size, cfg_size) != (POLICY_WORKERS, 1, 2):
        raise ValueError('Only TP8/SP1/CFG2 is supported')
    return [list(p) for p in TP_PARTITIONS], [[r] for r in range(WORLD_SIZE)], [list(p) for p in CFG_PARTITIONS]


def _validate_group(group, partitions):
    import torch.distributed as dist
    expected = next(list(p) for p in partitions if group.rank in p)
    if (list(group.ranks) != expected
            or dist.get_process_group_ranks(group.device_group) != expected
            or dist.get_process_group_ranks(group.cpu_group) != expected
            or str(dist.get_backend(group.device_group)) != 'neuron'
            or str(dist.get_backend(group.cpu_group)) != 'gloo'
            or group.rank != dist.get_rank() or group.local_rank != dist.get_rank()
            or dist.get_world_size(group.device_group) != len(expected)
            or dist.get_world_size(group.cpu_group) != len(expected)):
        raise RuntimeError('Live groups differ from the selected execution layout')


def _partitions(layout):
    yield 'tp', layout.tp_partitions
    if layout.cfg_partitions:
        yield 'cfg', layout.cfg_partitions


def register_replica_groups(tp_size=POLICY_WORKERS, cp_size=1):
    """Register only this runtime's live groups, retaining TP8/SP1 constraints."""
    from torch_neuronx.distributed import mesh_registry
    if (tp_size, cp_size) != (POLICY_WORKERS, 1) or _LAYOUT is None:
        raise ValueError('Require an initialized TP8/SP1 layout')
    for name, partitions in _partitions(_LAYOUT):
        group, replicas = _GROUPS[name], [list(p) for p in partitions]
        _validate_group(group, partitions)
        registry_name = group.device_group.group_name
        existing = mesh_registry._MESH_REGISTRY.get(registry_name)
        if existing is not None and existing != replicas:
            raise RuntimeError('Conflicting compiler replica metadata')
        mesh_registry._MESH_REGISTRY[registry_name] = replicas
        _REGISTRY_NAMES.add(registry_name)
        if mesh_registry.get_all_replica_groups(registry_name) != replicas:
            raise RuntimeError('Compiler replica metadata differs from live groups')


def _validate_live_groups(layout):
    import torch.distributed as dist
    from torch_neuronx.distributed import mesh_registry
    if (not dist.is_initialized() or dist.get_world_size() != layout.worker_count
            or set(_GROUPS) != {'world', *(name for name, _ in _partitions(layout))}):
        raise RuntimeError('Native process groups differ from the selected execution layout')
    _validate_group(get_world_group(), (layout.ranks,))
    for name, partitions in _partitions(layout):
        group = _GROUPS[name]
        _validate_group(group, partitions)
        if mesh_registry.get_all_replica_groups(group.device_group.group_name) != [list(p) for p in partitions]:
            raise RuntimeError('Compiler replica metadata differs from live groups')


def validate_parallel_runtime(layout=None):
    """Validate the initialized runtime without exposing mutable ownership state."""
    active = get_execution_layout()
    if layout is not None and layout != active:
        raise RuntimeError('Active runtime differs from the requested execution layout')
    _validate_live_groups(active)


def initialize_parallel_runtime(rank, init_method, *, layout=SEPARATE_LAYOUT, core_offset=0):
    global _STARTED, _READY, _LAYOUT
    if not isinstance(layout, ExecutionLayout) or layout not in (SHARED_LAYOUT, SEPARATE_LAYOUT):
        raise ValueError('Require one of the two supported execution layouts')
    if type(core_offset) is not int or core_offset < 0 or core_offset % 4:
        raise ValueError('core_offset must be a nonnegative integer aligned to four cores')
    if (_STARTED or _GROUPS or _OWNED or _REGISTRY_NAMES
            or type(rank) is not int or rank not in layout.ranks):
        raise RuntimeError('Require one native rank per fresh process')
    if POLICY_WORKERS != VAE_WORKERS or POLICY_WORKERS not in (4, 8):
        raise RuntimeError('Require policy TP8 and VAE width-TP8')
    if os.environ.get('NEURON_LOGICAL_NC_CONFIG') != '2' or os.environ.get('TORCH_NEURONX_SPMD_DISABLE') == '1':
        raise RuntimeError('Require LNC2 and enabled compiler replica metadata')
    # Isolate this process before importing Torch or the SDK. No device enumeration
    # changes the assignment; device evidence below verifies one native core.
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(layout.worker_count),
                      LOCAL_WORLD_SIZE=str(layout.worker_count), NEURON_RT_VISIBLE_CORES=str(core_offset + rank), OMP_NUM_THREADS='1')
    for name in ('NEURON_VISIBLE_DEVICES', 'NEURON_LIBRARY_PATH', 'NEURON_RT_ROOT_COMM_ID'):
        os.environ.pop(name, None)
    import torch
    import torch.distributed as dist
    import torch_neuronx as sdk
    if dist.is_initialized() or sdk.is_neuron_runtime_initialized():
        raise RuntimeError('Native runtime was initialized before rank isolation')
    # Do not reset _STARTED on shutdown: native SDK state cannot be reused safely.
    _STARTED, _READY, _LAYOUT = True, False, layout
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    timeout = timedelta(seconds=1200)
    dist.init_process_group('neuron', init_method=init_method, rank=rank,
                            world_size=layout.worker_count, timeout=timeout)
    if dist.get_world_size() != layout.worker_count or dist.get_rank() != rank:
        raise RuntimeError('Native world rank/size differs from the requested execution layout')
    cpu = dist.new_group(list(layout.ranks), backend='gloo', timeout=timeout)
    _OWNED.append(cpu)
    _GROUPS['world'] = ParallelGroup(rank, rank, layout.ranks, dist.group.WORLD, cpu)
    # Preserve collective creation order across all ranks, including nonmembers.
    # Claim each handle immediately so a later creation failure can release it.
    for name, partitions in _partitions(layout):
        for members in partitions:
            native = dist.new_group(list(members), backend='neuron', timeout=timeout)
            if rank in members:
                _OWNED.append(native)
            cpu = dist.new_group(list(members), backend='gloo', timeout=timeout)
            if rank in members:
                _OWNED.append(cpu)
                _GROUPS[name] = ParallelGroup(rank, rank, members, native, cpu)
    register_replica_groups()
    _validate_live_groups(layout)
    evidence = dict(allocated_vnc_count=sdk._C._vnc_count(), current_device=sdk.current_device(),
                    device_namespace_count=sdk.device_count(), visible_core=os.environ['NEURON_RT_VISIBLE_CORES'],
                    global_worker_count=dist.get_world_size(), global_rank=dist.get_rank())
    if (evidence['allocated_vnc_count'] != 1 or evidence['current_device'] != rank
            or evidence['device_namespace_count'] < layout.worker_count
            or evidence['visible_core'] != str(core_offset + rank)
            or evidence['global_worker_count'] != layout.worker_count or evidence['global_rank'] != rank
            or os.environ['WORLD_SIZE'] != str(layout.worker_count)
            or os.environ['LOCAL_WORLD_SIZE'] != str(layout.worker_count)):
        raise RuntimeError(f'Wrong native device allocation: {evidence}')
    _READY = True
    return dict(rank=rank, world_size=layout.worker_count, physical_device=(core_offset + rank) // 4,
                physical_devices=tuple(device + core_offset // 4 for device in layout.physical_devices),
                core_offset=core_offset, logical_nc_config=2,
                execution_mode=layout.name, tp_partitions=layout.tp_partitions,
                cfg_partitions=layout.cfg_partitions, device_evidence=evidence)


def shutdown_parallel_runtime():
    """Release every owned handle and registry entry, including partial startup."""
    global _READY, _LAYOUT
    if not _STARTED:
        return
    _READY = False
    import torch.distributed as dist
    from torch_neuronx.distributed import mesh_registry
    errors = []
    while _OWNED:
        try:
            dist.destroy_process_group(_OWNED.pop())
        except BaseException as error:
            errors.append(error)
    for name in _REGISTRY_NAMES:
        mesh_registry._MESH_REGISTRY.pop(name, None)
    _REGISTRY_NAMES.clear()
    if dist.is_initialized():
        try:
            dist.destroy_process_group()
        except BaseException as error:
            errors.append(error)
    _GROUPS.clear()
    _LAYOUT = None
    if errors:
        raise RuntimeError(f'Parallel runtime cleanup failed ({len(errors)} errors)') from errors[0]
