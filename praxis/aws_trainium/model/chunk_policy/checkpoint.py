"""Strict loading of externally identified heads into the TP/EP policy model.

The full 738-tensor model inventory is checked. Only the six declared heads for
each of the 17 other embodiments are excluded from the resident 636-tensor model.
MXFP8 routed experts (tools/convert_mxfp8.py) add one E8M0 scale beside each
of the 34 routed weights: 772 and 670 tensors. Optimizer state is outside the
model inventory and is never loaded.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.metadata import TensorStorageMetadata

from praxis.aws_trainium.model.neuron.checkpoint import (
    FP8_DTYPES, _LocalShardPlanner, _MappedShardReader, _routed_i_dim,
    ShardRead, tp_layout, validate_expert_permutation,
)
from praxis.aws_trainium.model.neuron.expert_ownership import (
    routed_module_name, routed_scale_module_name, validate_expert_ownership_plan,
)

from .checkpoint_contract import CheckpointContract

MODEL_TENSORS = 738
SELECTED_TENSORS = 636
MX_SCALE_TENSORS = 34  # MXFP8: the scales of 17 routed layers' gate_up and down weights


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def head_shapes(pair, dimensions):
    """Checkpoint names/shapes of one phase-2 embodiment's six heads."""
    actions, proprio = dimensions
    base = 'model.action_expert.'
    return {
        f'{base}action_encoder.w1.{pair}.weight': (1024, actions),
        f'{base}action_encoder.w1.{pair}.bias': (1024,),
        f'{base}embed_proprio.{pair}.weight': (1024, proprio),
        f'{base}embed_proprio.{pair}.bias': (1024,),
        f'{base}head.{pair}.weight': (actions, 1024),
        f'{base}head.{pair}.bias': (actions,),
    }


def _read_config(path, contract):
    if not isinstance(contract, CheckpointContract):
        raise TypeError('Require an explicitly loaded checkpoint contract')
    if _sha256(path / '.metadata') != contract.metadata_sha256:
        raise ValueError('Checkpoint metadata SHA256 differs from the external contract')
    if _sha256(path / 'metadata.json') != contract.config_sha256:
        raise ValueError('Checkpoint configuration SHA256 differs from the external contract')
    config = json.loads((path / 'metadata.json').read_text())
    contract.validate_config(config)
    return config


def _read_raw_tensors(path, metadata, keys):
    """Independent standard DCP reads, without the native shard planner/reader."""
    values = {key.removeprefix('model.'): torch.empty(
        metadata.state_dict_metadata[key].size,
        dtype=metadata.state_dict_metadata[key].properties.dtype, device='cpu')
        for key in keys}
    dcp.load({'model': values}, storage_reader=dcp.FileSystemReader(str(path)), no_dist=True)
    return {'model.' + key: value for key, value in values.items()}


def _validate_inventory(metadata, layout, contract):
    """Validate all keys, including shapes/dtypes of intentionally unused heads."""
    selected = {'model.' + entry.checkpoint_key for entry in layout.values()}
    scales = sum(routed_scale_module_name(entry.checkpoint_key) is not None for entry in layout.values())
    if scales not in (0, MX_SCALE_TENSORS) or len(selected) != SELECTED_TENSORS + scales:
        raise ValueError(f'policy resident model must expose {SELECTED_TENSORS} tensors, '
                         f'plus {MX_SCALE_TENSORS} scales with MXFP8 experts')
    all_heads = {key: shape for pair, dims in contract.head_dimensions.items()
                 for key, shape in head_shapes(pair, dims).items()}
    excluded = set(all_heads) - set(head_shapes(contract.selected_head, contract.head_dimensions[contract.selected_head]))
    if selected & excluded:
        raise ValueError('policy resident model contains heads for an unselected embodiment')
    expected = selected | excluded
    actual = {key for key in metadata.state_dict_metadata if key.startswith('model.')}
    if len(actual) != MODEL_TENSORS + scales or actual != expected:
        raise ValueError(f'policy checkpoint model inventory differs: {sorted(actual ^ expected)}')
    for key, shape in all_heads.items():
        saved = metadata.state_dict_metadata.get(key)
        if (not isinstance(saved, TensorStorageMetadata) or tuple(saved.size) != shape
                or saved.properties.dtype != torch.bfloat16):
            raise ValueError('policy embodiment head shape/dtype differs: ' + key)
    key = 'model.action_expert.layout_stamp'
    stamp = metadata.state_dict_metadata.get(key)
    if (not isinstance(stamp, TensorStorageMetadata) or tuple(stamp.size) != ()
            or stamp.properties.dtype != torch.int64):
        raise ValueError('policy layout_stamp must be a saved int64 scalar')
    return selected, excluded


def _check_storage(path, metadata, keys):
    covered = set()
    for index, record in metadata.storage_data.items():
        if index.fqn not in keys:
            continue
        filename = (path / record.relative_path).resolve()
        if (not filename.is_relative_to(path) or record.offset < 0 or record.length <= 0
                or record.offset + record.length > filename.stat().st_size):
            raise ValueError('Invalid or truncated checkpoint storage range: ' + index.fqn)
        covered.add(index.fqn)
    if covered != keys:
        raise ValueError('Missing storage records for policy model tensors')


def make_expert_ownership_plan(path):
    """Own contiguous physical expert rows; saved log2phys still routes logical IDs."""
    path = Path(path).resolve()
    metadata = dcp.FileSystemReader(str(path)).read_metadata()
    layers = {}
    for name, saved in metadata.state_dict_metadata.items():
        if not name.startswith('model.'):
            continue
        owner = routed_module_name(name.removeprefix('model.'))
        if owner is None:
            continue
        if not isinstance(saved, TensorStorageMetadata) or saved.size[0] != 128:
            raise ValueError('policy requires 128 physical experts in every routed layer')
        layers[owner] = [list(range(rank * 16, (rank + 1) * 16)) for rank in range(8)]
    if not layers:
        raise ValueError('policy checkpoint has no routed expert tensors')
    return dict(schema_version=1, expert_parallel_degree=8, num_experts=128,
                checkpoint_metadata_sha256=_sha256(path / '.metadata'), layers=layers)


@dataclass
class _Inspection:
    path: Path
    metadata: object
    reads: dict
    names: dict
    layer_counts: dict
    layer_tp: dict
    raw_controls: dict
    report: dict


def _validate_decoder_ownership(model, layout):
    """Fail closed on the decoder-only CP8 checkpoint ownership contract.

    The existing ShardSpec planner already reads replicated tensors in full.
    CP8 therefore needs no alternate checkpoint keys, slicing, or parameter
    synthesis. Validate that only its decoder attention/dense ownership changed
    before the generic shape/dtype checks and any real allocation or DCP read.
    """
    from praxis.aws_trainium.model import contract
    from praxis.aws_trainium.model.architecture import core

    enabled = contract.ENABLED_FEATURES.get('decoder_cp8', False)
    if type(enabled) is not bool:
        raise ValueError('decoder_cp8 must be a bool')
    encoder = model.denoiser.encoder.core
    decoder = model.denoiser.decoder.decoder.core
    if (getattr(encoder, '_context_parallel', False) is not False or
            getattr(decoder, '_context_parallel', False) is not enabled):
        raise ValueError('Decoder CP8 ownership marker differs from its feature flag')
    modules = dict(model.named_modules())
    attention_dims = dict(q_proj_weight=0, k_proj_weight=0, v_proj_weight=0,
                          gate_proj_weight=0, o_proj_weight=1)
    dense_dims = dict(a_weight=0, b_weight=0, down_weight=1)
    expected = {}
    replicated_decoder = []
    attention_count = dense_count = 0
    for owner, module in modules.items():
        if isinstance(module, core.MultiheadAttention):
            dims = attention_dims
            if owner.startswith('denoiser.decoder.decoder.core.blocks.'):
                attention_count += 1
        elif isinstance(module, core.SwiGLUFFN):
            dims = dense_dims
            if owner.startswith('denoiser.decoder.decoder.core.blocks.'):
                dense_count += 1
        else:
            continue
        is_decoder = owner.startswith('denoiser.decoder.decoder.core.blocks.')
        cp = enabled and is_decoder
        if getattr(module, '_context_parallel', False) is not cp:
            raise ValueError('Unexpected context-parallel parameter owner: ' + owner)
        for attr, dim in dims.items():
            name = owner + '.' + attr
            if name not in layout:
                raise ValueError('Missing owned attention/dense tensor: ' + name)
            expected[name] = None if cp else dim
            if cp:
                replicated_decoder.append(name)
    if enabled:
        g = getattr(model, 'geometry', None)
        if (g is None or (g.height, g.width) != (8, 39) or
                g.depth not in range(4) or g.text_tokens < 1 or
                tuple(contract.DECODER_SHAPE) != (1, 48, 6, 16, 78)):
            raise ValueError('Decoder CP8 loader requires supported policy h8/w39 geometry')
        if (attention_count != core.DECODER_LAYERS or
                dense_count != core.DECODER_DENSE_LAYERS):
            raise ValueError('Decoder CP8 block inventory differs from main')
        for index, block in enumerate(decoder.blocks):
            if getattr(block, '_context_parallel', False) is not True:
                raise ValueError('Decoder CP8 block ownership marker is missing')
            if index >= core.DECODER_DENSE_LAYERS and not hasattr(block.ffn, 'routed'):
                raise ValueError('Decoder CP8 must retain original routed MoE modules')
        for block in encoder.blocks:
            if getattr(block, '_context_parallel', False) is not False:
                raise ValueError('Decoder CP8 cannot change encoder ownership')
        for name, entry in layout.items():
            if entry.routed_owner is not None:
                if entry.shard_dim != 0 or entry.routed_tp_degree != 1:
                    raise ValueError('Decoder CP8 must retain original EP8 routing: ' + name)
            elif entry.shard_dim != expected.get(name):
                raise ValueError('Decoder CP8 changed unsupported tensor ownership: ' + name)
        state = model.state_dict()
        if any(state[name].dtype != torch.bfloat16 for name in replicated_decoder):
            raise ValueError('Decoder CP8 replicated attention/dense weights must be BF16')
    elif replicated_decoder:
        raise ValueError('Disabled decoder CP8 cannot replicate decoder TP weights')
    inventory = [{'name': name, 'checkpoint_key': entry.checkpoint_key,
                  'shard_dim': entry.shard_dim, 'routed_owner': entry.routed_owner,
                  'routed_tp_degree': entry.routed_tp_degree}
                 for name, entry in sorted(layout.items())]
    ownership_sha = hashlib.sha256(json.dumps(
        inventory, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(decoder_cp8=enabled,
                decoder_cp8_full_weight_tensors=sorted(replicated_decoder),
                parameter_ownership_sha256=ownership_sha,
                sharded_tensor_count=sum(e.shard_dim is not None for e in layout.values()),
                replicated_tensor_count=sum(e.shard_dim is None for e in layout.values()))


def _inspect(model, path, *, contract, check_storage):
    path = Path(path).resolve()
    _read_config(path, contract)
    if getattr(model.action_expert, 'head_key', None) != contract.selected_head:
        raise ValueError('Resident model head differs from the external checkpoint contract')
    layout, state = tp_layout(model), model.state_dict()
    ownership_report = _validate_decoder_ownership(model, layout)
    metadata = dcp.FileSystemReader(str(path)).read_metadata()
    selected, excluded = _validate_inventory(metadata, layout, contract)
    reads, names, layer_counts, layer_tp = {}, {}, {}, {}
    for model_name, tensor in state.items():
        entry = layout[model_name]
        key = 'model.' + entry.checkpoint_key
        saved = metadata.state_dict_metadata[key]
        if not isinstance(saved, TensorStorageMetadata):
            raise ValueError('policy checkpoint requires tensor metadata: ' + key)
        shape = list(saved.size)
        if entry.shard_dim is not None:
            if shape[entry.shard_dim] % 8:
                raise ValueError('policy checkpoint dimension is not eight-way divisible: ' + key)
            shape[entry.shard_dim] //= 8
        if entry.routed_owner is not None and entry.routed_tp_degree != 1:
            dim = _routed_i_dim(model_name)
            if len(shape) != 3 or shape[dim] % (entry.routed_tp_degree * (2 if dim == 2 else 1)):
                raise ValueError('Invalid routed intermediate sharding: ' + key)
            shape[0] *= entry.routed_tp_degree
            shape[dim] //= entry.routed_tp_degree
        if tuple(shape) != tuple(tensor.shape):
            raise ValueError('policy checkpoint shape mismatch: ' + key)
        # The existing trunk keeps BF16 block scales in FP32 for its multiply.
        # That widening is exact. Other resident dtypes, especially the FP32
        # routing biases, must match the checkpoint instead of silently casting.
        widening_scale = (model_name.startswith('denoiser.') and model_name.endswith('.s')
                          and saved.properties.dtype == torch.bfloat16 and tensor.dtype == torch.float32)
        # MXFP8 routed weights load as their raw FP8 bytes into uint8 buffers, never cast.
        fp8_bytes = (saved.properties.dtype in FP8_DTYPES and tensor.dtype == torch.uint8
                     and routed_module_name(entry.checkpoint_key) is not None)
        if saved.properties.dtype != tensor.dtype and not (widening_scale or fp8_bytes):
            raise ValueError('policy checkpoint dtype mismatch: ' + key)
        reads[entry.checkpoint_key] = ShardRead(
            saved, entry.shard_dim, entry.routed_owner, entry.routed_tp_degree)
        names[entry.checkpoint_key] = model_name
        if entry.routed_owner is not None:
            layer_counts[entry.routed_owner] = saved.size[0]
            layer_tp[entry.routed_owner] = entry.routed_tp_degree
    controls = set(head_shapes(contract.selected_head, contract.head_dimensions[contract.selected_head])) | {'model.action_expert.layout_stamp'}
    controls.update(key for key in selected if key.endswith(('.log2phys', '.phys2log', '.expert_bias')))
    raw = {}
    if check_storage:
        _check_storage(path, metadata, selected | excluded)
        raw = _read_raw_tensors(path, metadata, controls)
        if raw['model.action_expert.layout_stamp'].item() != contract.layout_stamp:
            raise ValueError('policy layout_stamp value differs from the trained RoPE layout')
        for layer in layer_counts:
            logical = raw[f'model.{layer}.log2phys']
            physical = raw[f'model.{layer}.phys2log']
            validate_expert_permutation(layer + '.log2phys', logical)
            validate_expert_permutation(layer + '.phys2log', physical)
            if not torch.equal(physical[logical], torch.arange(logical.numel())):
                raise ValueError('policy expert routing maps are not inverses: ' + layer)
            bias = raw[f'model.{layer}.expert_bias']
            if bias.dtype != torch.float32 or not torch.isfinite(bias).all():
                raise ValueError('policy requires finite original FP32 expert routing bias: ' + layer)
    report = dict(**ownership_report, contract_sha256=contract.sha256,
                  selected_head_sha256=hashlib.sha256(contract.selected_head.encode()).hexdigest(),
                  checkpoint_model_tensors=len(selected | excluded), selected_tensors=len(selected),
                  excluded_head_tensors=len(excluded), excluded_head_count=len(contract.head_dimensions) - 1,
                  checkpoint_metadata_sha256=_sha256(path / '.metadata'),
                  frozen_config_sha256=_sha256(path / 'metadata.json'),
                  storage_ranges_verified=check_storage, layout_stamp_verified=check_storage,
                  physical_routing_verified=check_storage)
    return _Inspection(path, metadata, reads, names, layer_counts, layer_tp, raw, report)


def validate_metadata(model, path, *, contract, check_storage=True):
    """Check the full inventory before allocation; no Neuron computation is used.

    ``check_storage=False`` permits metadata inspection during download. A real
    load always verifies every model storage record and saved routing/stamp data.
    """
    return _inspect(model, path, contract=contract, check_storage=check_storage).report


def _bytes(value):
    return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _verify_controls(state, inspection):
    layout = {entry: name for entry, name in inspection.names.items()}
    hashes = {}
    for key, reference in inspection.raw_controls.items():
        got = state[layout[key.removeprefix('model.')]]
        if got.dtype != reference.dtype or not torch.equal(_bytes(got), _bytes(reference)):
            raise ValueError('Loaded policy control/head differs from independent raw DCP read: ' + key)
        hashes[key] = hashlib.sha256(_bytes(reference).numpy().tobytes()).hexdigest()
    return hashes


def load_checkpoint(model, path, *, contract, tp_rank, device, expert_ownership_plan=None):
    """Load every resident tensor from DCP, then independently verify the selected heads."""
    if type(tp_rank) is not int or tp_rank not in range(8):
        raise ValueError('policy requires a TP8/EP8 rank')
    inspection = _inspect(model, path, contract=contract, check_storage=True)
    plan = make_expert_ownership_plan(path) if expert_ownership_plan is None else expert_ownership_plan
    ownership = validate_expert_ownership_plan(plan, expert_parallel_degree=8,
        layer_expert_counts=inspection.layer_counts,
        checkpoint_metadata_sha256=inspection.report['checkpoint_metadata_sha256'])
    modules = dict(model.named_modules())
    for layer in inspection.layer_counts:
        if not all(callable(getattr(modules[layer], hook, None))
                   for hook in ('configure_expert_ownership', 'configure_expert_placement')):
            raise ValueError('Missing expert placement hook: ' + layer)
    model.to_empty(device=device)
    state = model.state_dict()
    reader = _MappedShardReader(str(inspection.path))
    loaded = set()

    def load_staged(staged):
        dcp.load({'model': staged}, storage_reader=reader, no_dist=True,
                 planner=_LocalShardPlanner(inspection.reads, ownership, tp_rank))
        for key, tensor in staged.items():
            name = inspection.names[key]
            if tensor.dtype in FP8_DTYPES:
                tensor = tensor.view(torch.uint8)  # the FP8 bytes, unchanged
            state[name].copy_(tensor.to(dtype=state[name].dtype).contiguous())
            loaded.add(name)

    staged, size = {}, 0
    with torch.no_grad():
        for key, read in inspection.reads.items():
            shape = state[inspection.names[key]].shape
            dtype = read.saved.properties.dtype
            nbytes = shape.numel() * torch.empty((), dtype=dtype).element_size()
            if staged and size + nbytes > 2 * 1024**3:
                load_staged(staged)
                staged, size = {}, 0
            staged[key] = torch.empty(shape, dtype=dtype, device='cpu')
            size += nbytes
        if staged:
            load_staged(staged)
    if loaded != set(state):
        raise RuntimeError('policy loader did not populate every resident tensor')
    hashes = _verify_controls(state, inspection)
    for layer in inspection.layer_counts:
        modules[layer].configure_expert_ownership(
            ownership.group_ids_for(layer, tp_rank, inspection.layer_tp[layer]))
        # The pre-quantized MXFP8 router computes the gates of every expert group.
        tp = inspection.layer_tp[layer]
        modules[layer].configure_expert_placement(
            [ownership.group_ids_for(layer, group * tp, tp) for group in range(8 // tp)])
    return dict(**inspection.report, loaded_tensors=len(state),
                loaded_local_bytes=sum(t.numel() * t.element_size() for t in state.values()),
                all_selected_tensors_loaded=True, selected_heads_bit_equal_ckpt=True,
                routing_bit_equal_ckpt=True, independently_verified_tensor_key_encoding='sha256',
                independently_verified_tensor_sha256={
                    hashlib.sha256(name.encode()).hexdigest(): value for name, value in hashes.items()},
                expert_ownership_plan=plan)
