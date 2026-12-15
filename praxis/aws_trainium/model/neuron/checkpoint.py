import hashlib
import mmap
from pathlib import Path
import sys
from typing import NamedTuple
import zipfile
import torch
from praxis.aws_trainium.model.contract import POLICY_WORKERS
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from torch.distributed.checkpoint.metadata import ChunkStorageMetadata, TensorStorageMetadata
from torch.distributed.checkpoint.planner import LoadPlan
from torch.distributed.checkpoint.planner_helpers import create_read_items_for_chunk_list
from torch.distributed.checkpoint.utils import _ReaderView
from .expert_ownership import routed_module_name, routed_scale_module_name, validate_expert_ownership_plan
from .parallel import get_shard_spec

FP8_DTYPES = (torch.float8_e4m3fn,)
_GATE_UP_SUFFIXES = ('.routed.gate_up_weight', '.routed.gate_up_weight_scale')


class TPLayoutEntry(NamedTuple):
    """Where one model state_dict entry lives in the checkpoint, and how TP8 splits it."""
    checkpoint_key: str       # the DCP key, unchanged by the TP-aware parameter names
    shard_dim: int | None     # the split dimension: 0 for a routed expert weight, None if replicated
    routed_owner: str | None  # the expert layer that owns a routed expert weight, else None
    routed_tp_degree: int = 1  # the intermediate split of a routed expert weight (moe_tp_degree)


def _routed_i_dim(name):
    """Return the intermediate dimension of a routed expert weight or of its MXFP8 scale.

    gate_up ``[E, C, 2I]`` holds the gate half and then the up half on dim 2, and down
    ``[E, I, C]`` holds the intermediate on dim 1. The scales ``[E, C / 32, 2I]`` and
    ``[E, I / 32, C]`` split the same way.

    Example:

        >>> _routed_i_dim('m.routed.gate_up_weight_scale'), _routed_i_dim('m.routed.down_weight_scale')
        (2, 1)
    """
    return 2 if name.endswith(_GATE_UP_SUFFIXES) else 1


def _routed_boxes(name, saved_size, expert, shard, tp_degree):
    """Return the checkpoint boxes ``(offsets, sizes)`` of one owned expert, in local order.

    With ``tp_degree`` 1 the box is the whole expert. Otherwise down is one box of the
    intermediate shard ``shard``, and gate_up is two boxes: that shard of the gate half,
    then that shard of the up half. The local gate_up row is then the gate shard followed
    by the up shard, the same packing as ``shard_shared_weights``.

    Example:

        >>> _routed_boxes('m.routed.down_weight', (128, 1280, 3072), 5, 1, 2)
        [([5, 640, 0], [1, 640, 3072])]
    """
    sizes = [1, *saved_size[1:]]
    if tp_degree == 1:
        return [([expert] + [0] * (len(sizes) - 1), sizes)]
    dim = _routed_i_dim(name)
    halves = 2 if dim == 2 else 1
    half, width = saved_size[dim] // halves, saved_size[dim] // halves // tp_degree
    boxes = []
    for index in range(halves):
        offsets, box = [expert] + [0] * (len(sizes) - 1), list(sizes)
        offsets[dim], box[dim] = index * half + shard * width, width
        boxes.append((offsets, box))
    return boxes


def _routed_box_view(tensor, name, index, tp_degree):
    """Return the view of the local routed tensor that box ``index`` of ``_routed_boxes`` fills.

    Example:

        >>> _routed_box_view(torch.zeros(32, 3072, 1280), 'm.routed.gate_up_weight', 3, 2).shape
        torch.Size([1, 3072, 640])
    """
    if tp_degree == 1 or _routed_i_dim(name) == 1:
        return tensor[index:index + 1]
    row, half = divmod(index, 2)
    width = tensor.shape[2] // 2
    return tensor[row:row + 1, :, half * width:(half + 1) * width]


def tp_layout(model):
    """Return {state_dict name: TPLayoutEntry} for every model state_dict entry.

    A module maps its renamed parameters to the unchanged checkpoint keys with a
    CHECKPOINT_KEYS dict; every other entry, buffers included, keeps its name. A
    routed expert weight splits along dim 0 by the expert ownership plan, and also
    along its intermediate dimension when the expert layer has a ``moe_tp_degree``
    above 1. A ShardSpec weight splits along its spec dim. Call it on a meta model, because
    Module.to_empty drops the ShardSpec attributes.

    Example:

        >>> tp_layout(model)['denoiser.encoder.core.blocks.0.mha.o_proj_weight']
        TPLayoutEntry(checkpoint_key='denoiser.encoder.core.blocks.0.mha.out_proj.weight', shard_dim=1, routed_owner=None)
    """
    if any(param.device.type != 'meta' for param in model.parameters()):
        raise ValueError('tp_layout requires a meta model; Module.to_empty drops the shard specs')
    modules = dict(model.named_modules(remove_duplicate=False))
    state = model.state_dict(keep_vars=True)
    for owner, module in modules.items():
        for attr in getattr(module, 'CHECKPOINT_KEYS', {}):
            if (owner + '.' if owner else '') + attr not in state:
                raise ValueError('CHECKPOINT_KEYS names a missing entry: ' + owner + '.' + attr)
    layout = {}
    for name, tensor in state.items():
        owner, _, attr = name.rpartition('.')
        mapped = getattr(modules[owner], 'CHECKPOINT_KEYS', {}).get(attr)
        key = name if mapped is None else (owner + '.' if owner else '') + mapped
        routed, spec = routed_module_name(name) or routed_scale_module_name(name), get_shard_spec(tensor)
        if routed is not None and spec is not None:
            raise ValueError('A routed expert weight cannot carry a ShardSpec: ' + name)
        if spec is not None and (spec.num_shards != POLICY_WORKERS or not 0 <= spec.dim < tensor.ndim
                                 or spec.size != tensor.shape[spec.dim]):
            raise ValueError('ShardSpec differs from the rank-local TP8 shape: ' + name)
        dim = 0 if routed is not None else (spec.dim if spec is not None else None)
        routed_tp = getattr(modules[routed], 'moe_tp_degree', 1) if routed is not None else 1
        layout[name] = TPLayoutEntry(key, dim, routed, routed_tp)
    if len({entry.checkpoint_key for entry in layout.values()}) != len(layout):
        raise ValueError('Checkpoint key map is not injective')
    return layout


class ShardRead(NamedTuple):
    """How to read one checkpoint tensor into this rank's local tensor."""
    saved: TensorStorageMetadata  # the full-size tensor's entry in the checkpoint metadata
    shard_dim: int | None         # the TP8 split dimension; None when the tensor is replicated
    routed_owner: str | None      # the expert layer of a routed expert weight, else None
    routed_tp_degree: int = 1     # the intermediate split of a routed expert weight


class _LocalShardPlanner(DefaultLoadPlanner):
    """Plan the reads of this rank's slices out of a full-size DCP checkpoint.

    A routed expert weight reads only the experts that this rank's expert group owns
    (and only this rank's intermediate shard of them, see ``_routed_boxes``), a sharded
    tensor reads its rank-th block along the shard dimension, and a replicated
    tensor reads whole. ``shard_reads`` is keyed by checkpoint key, without the
    ``model.`` prefix that DCP adds.
    """

    def __init__(self, shard_reads, ownership, rank):
        super().__init__(allow_partial_load=True)
        self.shard_reads, self.ownership, self.rank = shard_reads, ownership, rank

    def create_local_plan(self):
        items = []
        for fqn, tensor in self.state_dict.items():
            read = self.shard_reads[fqn.removeprefix('model.')]
            offsets = [0] * tensor.ndim
            if read.routed_owner is not None:
                # The boxes of each owned expert of the saved tensor, in local row order.
                tp = read.routed_tp_degree
                chunks = [ChunkStorageMetadata(torch.Size(box_offsets), torch.Size(box_sizes))
                          for expert in self.ownership.group_ids_for(read.routed_owner, self.rank, tp)
                          for box_offsets, box_sizes in _routed_boxes(
                              fqn, read.saved.size, expert, self.rank % tp, tp)]
            else:
                # The rank-th block along the shard dimension, or the whole tensor.
                if read.shard_dim is not None:
                    offsets[read.shard_dim] = self.rank * tensor.shape[read.shard_dim]
                chunks = [ChunkStorageMetadata(torch.Size(offsets), tensor.shape)]
            reads = create_read_items_for_chunk_list(fqn, read.saved, chunks)
            if sum(item.lengths.numel() for item in reads) != tensor.numel():
                raise ValueError('Checkpoint chunks do not cover the local tensor: ' + fqn)
            items.extend(reads)
        return LoadPlan(items)

    def lookup_tensor(self, index):
        tensor = self.state_dict[index.fqn]
        read = self.shard_reads[index.fqn.removeprefix('model.')]
        if read.routed_owner is not None:
            # index.index is the position in this rank's box list. With one box for each
            # expert, the i-th owned expert lands in row i of the local [experts, ...] tensor.
            return _routed_box_view(tensor, index.fqn, index.index, read.routed_tp_degree)
        return tensor


class _CheckpointSlice(_ReaderView):
    # The pinned DCP view reverses SEEK_END offsets; zipfile needs standard seeks.
    def seek(self, offset, whence=0):
        if whence == 2:
            offset, whence = self.len + offset, 0
        super().seek(offset, whence)
        return self.tell()


class _MappedShardReader(dcp.FileSystemReader):
    """Read selected DCP ranges without materializing entire saved chunks."""

    def _slice_file(self, stream, record):
        return _CheckpointSlice(stream, record.offset, record.length)

    def _mapped_tensor(self, stream, mapping, record, saved, chunk):
        if record.offset < 0 or record.length <= 0 or record.offset + record.length > len(mapping):
            raise ValueError('Invalid checkpoint storage range')
        if getattr(record, 'transform_descriptors', None):
            raise ValueError('Selective loading requires untransformed torch.save storage')
        with zipfile.ZipFile(self._slice_file(stream, record)) as archive:
            orders = [name for name in archive.namelist() if name.endswith('/byteorder')]
            entries = archive.infolist()
            if len(orders) != 1 or any(info.compress_type != zipfile.ZIP_STORED for info in entries):
                raise ValueError('Selective loading requires native-endian uncompressed storage')
            if all(info.CRC == 0 for info in entries):
                # torch.save can explicitly disable CRCs; its reader supports those records.
                byteorder = torch._C.PyTorchFileReader(self._slice_file(stream, record)).get_record('byteorder')
            else:
                byteorder = archive.read(orders[0])
            if byteorder != sys.byteorder.encode():
                raise ValueError('Selective loading requires native-endian uncompressed storage')
        source = torch.load(self._slice_file(stream, record), map_location='meta', weights_only=True)
        if (not isinstance(source, torch.Tensor) or source.layout != torch.strided
                or source.is_conj() or source.is_neg()
                or source.dtype != saved.properties.dtype or source.shape != chunk.sizes):
            raise ValueError('Saved tensor differs from checkpoint metadata')
        storage = source.untyped_storage()
        offset = getattr(storage, '_checkpoint_offset', None)
        nbytes, itemsize = storage.nbytes(), source.element_size()
        last = source.storage_offset() + sum((size - 1) * stride for size, stride in zip(source.shape, source.stride()))
        if (type(offset) is not int or offset < 0 or nbytes % itemsize
                or offset + nbytes > record.length
                or source.storage_offset() < 0 or any(stride < 0 for stride in source.stride())
                or (source.numel() and not 0 <= last < nbytes // itemsize)):
            raise ValueError('Invalid saved tensor storage range or stride')
        if source.numel() == 0:
            return torch.empty(source.shape, dtype=source.dtype)
        return torch.frombuffer(mapping, dtype=source.dtype, count=nbytes // itemsize,
                                offset=record.offset + offset).as_strided(
                                    source.shape, source.stride(), source.storage_offset())

    def read_data(self, plan, planner):
        files = {}
        for item in plan.items:
            record = self.storage_data[item.storage_index]
            files.setdefault(record.relative_path, {}).setdefault(item.storage_index, []).append(item)
        for relative_path, records in files.items():
            with (self.fs.create_stream(self.fs.concat_path(self.path, relative_path), 'rb') as stream,
                  mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY) as mapping):
                for index, items in records.items():
                    saved = planner.metadata.state_dict_metadata[index.fqn]
                    chunk = saved.chunks[index.index]
                    source = self._mapped_tensor(stream, mapping, self.storage_data[index], saved, chunk)
                    selected = None
                    try:
                        for item in items:
                            selected = source
                            for dim, (offset, length) in enumerate(zip(item.storage_offsets, item.lengths)):
                                if offset < 0 or length < 0 or offset + length > source.shape[dim]:
                                    raise ValueError('Read item exceeds its stored tensor')
                                selected = selected.narrow(dim, offset, length)
                            target = planner.resolve_tensor(item).detach()
                            if target.shape != selected.shape or target.dtype != selected.dtype:
                                raise ValueError('Read item differs from its destination')
                            target.copy_(selected)
                            planner.commit_tensor(item, target)
                    finally:
                        del selected, source
        future = torch.futures.Future()
        future.set_result(None)
        return future


def routed_format_of(path):
    """Return 'mxfp8' for a tools/convert_mxfp8.py checkpoint, else 'bf16'.

    ``path`` is the DCP directory (assets/model); the converter writes
    quantization_config.json beside it. load_checkpoint still checks every key and dtype, so
    a wrong answer fails the load instead of misreading the weights.

    Example:

        >>> routed_format_of('assets/model')
        'bf16'
    """
    config = Path(path).resolve().parent / 'quantization_config.json'
    if not config.is_file():
        return 'bf16'
    import json
    value = json.loads(config.read_text())
    if (value.get('quant_method') != 'runway-mxfp8' or value.get('weight_dtype') != 'float8_e4m3fn'
            or value.get('group_size') != 32 or value.get('block_dim') != 1):
        raise ValueError(f'Unsupported quantization config: {config}')
    return 'mxfp8'


def validate_expert_permutation(name, table):
    """Raise unless ``table`` (the log2phys of one routed layer) is a permutation of 0..n-1.

    NeuronMoE maps each selected expert through log2phys, so a repeated value sends the
    tokens of two experts to the same weights. The generate_assets.py of 491f87e and
    earlier wrote all-zero tables, which send every route to expert 0.

    Example:

        >>> validate_expert_permutation('model.moe.log2phys', torch.arange(128))
    """
    values = table.reshape(-1).to(torch.int64)
    if not torch.equal(values.sort().values, torch.arange(values.numel())):
        raise ValueError(f'{name} is not a permutation of 0..{values.numel() - 1} '
                         f'({values.unique().numel()} distinct values). Regenerate the assets '
                         'with the current generate_assets.py.')


def load_checkpoint(model, path, *, tp_rank, device, expert_ownership_plan):
    """Load this rank's TP8/EP8 slices of a full-size DCP checkpoint into ``model``.

    ``model`` must still be on meta. tp_layout maps each model tensor to its
    checkpoint key and says how TP8 splits it. Every shape, dtype, key and storage
    range is checked before any memory is allocated. The reads then go through CPU
    staging tensors, at most 2 GiB for each dcp.load, and copy into the model on
    ``device``. Last, each routed expert layer learns which experts this rank holds.

    Example:

        >>> load_checkpoint(model, 'assets/model', tp_rank=0, device=device,
        ...                 expert_ownership_plan=plan)
        {'loaded_tensors': 636, 'loaded_local_bytes': 8230607440}
    """
    if type(tp_rank) is not int or tp_rank not in range(POLICY_WORKERS):
        raise ValueError('Expected a TP8/EP8 rank')
    path = Path(path).resolve()
    reader = _MappedShardReader(str(path))
    metadata = reader.read_metadata()
    # Read the layout and the meta shapes first: Module.to_empty drops the shard specs.
    layout = tp_layout(model)
    meta_state = model.state_dict()
    if set(layout) != set(meta_state):
        raise ValueError('TP layout differs from the model state')
    # The checkpoint must hold exactly the model's tensors, under their checkpoint keys.
    expected_keys = {'model.' + entry.checkpoint_key for entry in layout.values()}
    checkpoint_keys = {key for key in metadata.state_dict_metadata if key.startswith('model.')}
    if checkpoint_keys != expected_keys:
        raise ValueError(f'Checkpoint keys differ: {checkpoint_keys ^ expected_keys}')

    # Check each tensor against its saved entry, and record how to read it. The DCP
    # planner and reader work in checkpoint keys; the copy into the model uses model names.
    shard_reads = {}          # checkpoint key -> ShardRead
    model_names = {}          # checkpoint key -> model state_dict name
    layer_expert_counts = {}  # routed expert layer name -> expert count in the checkpoint
    layer_tp_degrees = {}     # routed expert layer name -> its routed TP degree
    for model_name, meta_tensor in sorted(meta_state.items(), key=lambda item: layout[item[0]].checkpoint_key):
        checkpoint_key, shard_dim, routed_owner, routed_tp = layout[model_name]
        saved = metadata.state_dict_metadata['model.' + checkpoint_key]
        if not isinstance(saved, TensorStorageMetadata):
            raise ValueError('Checkpoint requires tensor metadata: ' + checkpoint_key)
        # The saved tensor is full size. Its shard dimension divided by 8 gives the
        # rank-local shape; for a routed weight that is the expert dimension (128 -> 16).
        local_shape = list(saved.size)
        if shard_dim is not None:
            if len(local_shape) <= shard_dim or local_shape[shard_dim] % POLICY_WORKERS:
                raise ValueError('Checkpoint dimension is not eight-way divisible: ' + model_name)
            local_shape[shard_dim] //= POLICY_WORKERS
        if routed_owner is not None and routed_tp != 1:
            # An expert group of routed_tp ranks holds routed_tp times the experts of one
            # rank. Each rank holds 1 / routed_tp of the intermediate (of each gate_up half).
            dim = _routed_i_dim(model_name)
            if len(local_shape) != 3 or local_shape[dim] % (routed_tp * (2 if dim == 2 else 1)):
                raise ValueError('Routed intermediate size is not divisible by the routed TP degree: ' + model_name)
            local_shape[0] *= routed_tp
            local_shape[dim] //= routed_tp
        if tuple(local_shape) != tuple(meta_tensor.shape):
            raise ValueError('Checkpoint shape mismatch: ' + model_name)
        # A floating tensor may load into another floating dtype (copy_ casts it); an
        # integer tensor must match exactly. FP8 never casts: it loads only as its raw bytes
        # into a uint8 tensor (the MXFP8 routed experts).
        saved_dtype = saved.properties.dtype
        if saved_dtype in FP8_DTYPES:
            if meta_tensor.dtype != torch.uint8:
                raise ValueError('An FP8 checkpoint tensor needs an MXFP8 model (quantization_config.json): '
                                 + model_name)
        elif saved_dtype.is_floating_point != meta_tensor.dtype.is_floating_point or (
                not saved_dtype.is_floating_point and saved_dtype != meta_tensor.dtype):
            raise ValueError('Checkpoint dtype mismatch: ' + model_name)
        if routed_owner is not None:
            if len(saved.size) != 3:
                raise ValueError('Routed expert weights must be rank three')
            layer_expert_counts[routed_owner] = saved.size[0]
            layer_tp_degrees[routed_owner] = routed_tp
        shard_reads[checkpoint_key] = ShardRead(saved, shard_dim, routed_owner, routed_tp)
        model_names[checkpoint_key] = model_name

    # The expert ownership plan must name every routed layer with its expert count, and
    # it is bound to this exact checkpoint through the hash of its .metadata file.
    ownership = validate_expert_ownership_plan(expert_ownership_plan,
        expert_parallel_degree=POLICY_WORKERS, layer_expert_counts=layer_expert_counts,
        checkpoint_metadata_sha256=hashlib.sha256((path / '.metadata').read_bytes()).hexdigest())
    # Each storage record of a model tensor must lie inside its shard file, under path.
    for storage_index, storage in metadata.storage_data.items():
        if storage_index.fqn in expected_keys:
            shard_file = (path / storage.relative_path).resolve()
            if not shard_file.is_relative_to(path) or storage.offset < 0 or storage.length < 0:
                raise ValueError('Invalid checkpoint storage range')
            if storage.offset + storage.length > shard_file.stat().st_size:
                raise ValueError('Truncated checkpoint shard')
    modules = dict(model.named_modules())
    for layer_name in layer_expert_counts:
        if not callable(getattr(modules[layer_name], 'configure_expert_ownership', None)):
            raise ValueError('Missing expert placement hook: ' + layer_name)

    # Every check passed: allocate the model on the device.
    model.to_empty(device=device)
    device_state = model.state_dict()

    def load_staged(staged):
        # Read this rank's slices into the CPU staging tensors, then copy each into
        # the model, casting to the model dtype.
        dcp.load({'model': staged}, storage_reader=reader, no_dist=True,
                 planner=_LocalShardPlanner(shard_reads, ownership, tp_rank))
        for checkpoint_key, tensor in staged.items():
            if checkpoint_key.endswith('.log2phys'):
                validate_expert_permutation(checkpoint_key, tensor)
            target = device_state[model_names[checkpoint_key]]
            if tensor.dtype in FP8_DTYPES:
                tensor = tensor.view(torch.uint8)  # the FP8 bytes, unchanged
            target.copy_(tensor.to(dtype=target.dtype).contiguous())

    # Stage the local tensors in the checkpoint dtype, at most 2 GiB for each dcp.load.
    staged, staged_bytes = {}, 0
    with torch.no_grad():
        for checkpoint_key, read in shard_reads.items():
            shape = device_state[model_names[checkpoint_key]].shape
            saved_dtype = read.saved.properties.dtype
            nbytes = shape.numel() * torch.empty((), dtype=saved_dtype).element_size()
            if staged and staged_bytes + nbytes > 2 * 1024**3:
                load_staged(staged)
                staged, staged_bytes = {}, 0
            staged[checkpoint_key] = torch.empty(shape, dtype=saved_dtype, device='cpu')
            staged_bytes += nbytes
        if staged:
            load_staged(staged)
    # Tell each routed expert layer which experts this rank now holds.
    for layer_name in layer_expert_counts:
        modules[layer_name].configure_expert_ownership(
            ownership.group_ids_for(layer_name, tp_rank, layer_tp_degrees[layer_name]))
        # The pre-quantized MXFP8 router computes the gates of every expert group.
        if callable(getattr(modules[layer_name], 'configure_expert_placement', None)):
            tp = layer_tp_degrees[layer_name]
            modules[layer_name].configure_expert_placement(
                [ownership.group_ids_for(layer_name, group * tp, tp) for group in range(POLICY_WORKERS // tp)])
    return dict(loaded_tensors=len(device_state),
                loaded_local_bytes=sum(t.numel() * t.element_size() for t in device_state.values()))
