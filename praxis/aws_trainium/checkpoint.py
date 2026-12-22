"""Load a praxis checkpoint (safetensors) into the TP8/EP8 Neuron policy model.

The Neuron model is ``model.chunk_policy.model.ChunkPolicyModel``. Its state names map to the praxis names one to one:

| Neuron model key | praxis key |
|---|---|
| ``denoiser.encoder.*`` | ``backbone.encoder.*`` |
| ``denoiser.decoder.decoder.*`` | ``backbone.decoder.*`` |
| ``action_expert.<x>.<head>.*`` (the head modules) | ``action_expert.<x>.*`` |
| ``action_expert.*`` (the rest) | ``action_expert.*`` |

All 567 tensors of ``praxis-1-yam`` map, with the same shapes. A few Neuron
entries have no praxis tensor and get fixed values:

- ``*.AudioTensor.*``: the unused audio projections of the trunk, zeros.
- ``*.ffn.log2phys``, ``*.ffn.phys2log``: the identity. praxis stores the
  routed experts in router order (``routed_weight_layout: expert_first``).
- ``*.ffn.expert_load_ema``: zeros. Training state; inference does not read it.
- ``action_expert.layout_stamp``: ``action_expert.layout_stamp`` of the config.

The block scales ``*.core.blocks.N.s`` are BF16 in the checkpoint and FP32 in
the Neuron model. The widening is exact. Every other dtype must match.

An MXFP8 checkpoint (:mod:`praxis.aws_trainium.tools.convert_mxfp8`) holds the 34
routed expert weights as ``float8_e4m3fn`` plus their ``*_scale`` tensors. The
Neuron model built with ``routed_format='mxfp8'`` keeps them as ``uint8``
buffers: the FP8 bytes are copied as they are, never cast.

Each rank reads only its slice: a routed expert weight reads the experts
that the rank owns (128 / ``TP_DEGREE``), a ShardSpec weight reads the rank's block along the split
dimension, and a replicated tensor reads whole. These are the boxes of
``model.neuron.checkpoint._LocalShardPlanner``.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch

from praxis.aws_trainium.model import contract as _contract

#: The positional layout of the Neuron policy (``SUPPORTED_LAYOUT_STAMP``).
LAYOUT_STAMP = 20260924
TP_DEGREE = _contract.POLICY_WORKERS  # 8 on trn3, 4 on trn2.3xlarge (neuron.tp_degree)
NUM_EXPERTS = 128
HEAD_MODULES = ("action_encoder.w1", "embed_proprio", "head")

_DTYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "I64": torch.int64,
    "F8_E4M3": torch.float8_e4m3fn,
    "U8": torch.uint8,
}


def praxis_key(neuron_key: str, head_key: str) -> str:
    """Return the praxis checkpoint key of one Neuron checkpoint key."""
    key = neuron_key
    if key.startswith("denoiser.decoder.decoder."):
        return "backbone.decoder." + key.removeprefix("denoiser.decoder.decoder.")
    if key.startswith("denoiser.encoder."):
        return "backbone.encoder." + key.removeprefix("denoiser.encoder.")
    for module in HEAD_MODULES:
        prefix = f"action_expert.{module}.{head_key}."
        if key.startswith(prefix):
            return f"action_expert.{module}." + key.removeprefix(prefix)
    return key


def synthesized(neuron_key: str) -> str | None:
    """Return the kind of a Neuron entry that has no praxis tensor, else None."""
    if ".AudioTensor." in neuron_key:
        return "zeros"
    if neuron_key.endswith((".ffn.log2phys", ".ffn.phys2log")):
        return "identity"
    if neuron_key.endswith(".ffn.expert_load_ema"):
        return "zeros"
    if neuron_key == "action_expert.layout_stamp":
        return "layout_stamp"
    return None


@dataclass(frozen=True)
class PraxisCheckpoint:
    """The config and the tensor index of one praxis checkpoint directory."""

    path: Path
    config: dict
    weight_map: dict[str, str]
    index_sha256: str

    @classmethod
    def open(cls, path: str | Path) -> PraxisCheckpoint:
        path = Path(path).expanduser().resolve()
        config = json.loads((path / "config.json").read_text())
        index_path = path / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        return cls(
            path=path,
            config=config,
            weight_map=dict(index["weight_map"]),
            index_sha256=hashlib.sha256(index_path.read_bytes()).hexdigest(),
        )


def validate_config(config: dict) -> None:
    """Refuse a checkpoint that the Neuron policy does not implement."""
    problems = []
    if config.get("model_type") != "praxis":
        problems.append("model_type is not praxis")
    if config.get("embodiment") != "bimanual":
        problems.append(f"embodiment {config.get('embodiment')!r} is not bimanual")
    ae = config.get("action_expert", {})
    if ae.get("layout_stamp") != LAYOUT_STAMP:
        problems.append(f"action_expert.layout_stamp is not {LAYOUT_STAMP}")
    if (ae.get("action_patch_dim"), ae.get("proprio_patch_dim")) != (80, 20):
        problems.append("action/proprio patch dims are not 80/20")
    video = config.get("video", {})
    if (video.get("height"), video.get("width")) != (256, 1248):
        problems.append("the canvas is not 256x1248")
    backbone = config.get("backbone", {})
    moe = backbone.get("moe", {})
    if (moe.get("num_routed_experts"), moe.get("top_k_routed")) != (NUM_EXPERTS, 8):
        problems.append("the MoE is not 128 routed experts, top 8")
    if moe.get("routed_weight_layout") != "expert_first":
        problems.append("routed_weight_layout is not expert_first")
    if (
        backbone.get("encoder", {}).get("depth"),
        backbone.get("decoder", {}).get("depth"),
    ) != (14, 6):
        problems.append("the trunk is not 14 encoder and 6 decoder blocks")
    if problems:
        raise ValueError(
            "Unsupported checkpoint for the Neuron policy: " + "; ".join(problems)
        )


def contiguous_ownership_plan(layers: list[str], index_sha256: str) -> dict:
    """Return the default expert placement: rank r owns experts 16 r .. 16 r + 15."""
    width = NUM_EXPERTS // TP_DEGREE
    return dict(
        schema_version=1,
        expert_parallel_degree=TP_DEGREE,
        num_experts=NUM_EXPERTS,
        checkpoint_metadata_sha256=index_sha256,
        layers={
            name: [list(range(r * width, (r + 1) * width)) for r in range(TP_DEGREE)]
            for name in layers
        },
    )


def _runs(ids: tuple[int, ...]) -> list[tuple[int, int]]:
    """Split sorted-or-not expert ids into (start, stop) runs of consecutive ids."""
    runs: list[tuple[int, int]] = []
    for i in ids:
        if runs and runs[-1][1] == i:
            runs[-1] = (runs[-1][0], i + 1)
        else:
            runs.append((i, i + 1))
    return runs


class _Reader:
    """Open each safetensors file once and read slices of its tensors."""

    def __init__(self, ckpt: PraxisCheckpoint):
        from safetensors import safe_open

        self._open = safe_open
        self.ckpt = ckpt
        self._files: dict[str, object] = {}

    def _file(self, key: str):
        name = self.ckpt.weight_map[key]
        if name not in self._files:
            self._files[name] = self._open(str(self.ckpt.path / name), framework="pt")
        return self._files[name]

    def meta(self, key: str) -> tuple[list[int], torch.dtype]:
        sl = self._file(key).get_slice(key)
        return list(sl.get_shape()), _DTYPES[sl.get_dtype()]

    def read(
        self,
        key: str,
        shard_dim: int | None,
        rank: int,
        experts: tuple[int, ...] | None,
    ):
        sl = self._file(key).get_slice(key)
        shape = sl.get_shape()
        if experts is not None:
            parts = [sl[a:b] for a, b in _runs(experts)]
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        if shard_dim is None:
            return sl[:] if len(shape) else self._file(key).get_tensor(key)
        size = shape[shard_dim] // TP_DEGREE
        index = [slice(None)] * len(shape)
        index[shard_dim] = slice(rank * size, (rank + 1) * size)
        return sl[tuple(index)]


def plan_reads(model, ckpt: PraxisCheckpoint, meta=None) -> dict:
    """Map every Neuron state entry to its praxis tensor; check shapes and dtypes.

    ``model`` must be on the meta device: ``model.neuron.checkpoint.tp_layout``
    reads the ShardSpec attributes, which ``Module.to_empty`` drops. Returns
    ``{state name: (layout entry, praxis key or None, synthesized kind or None)}``.
    ``meta(key)`` returns the shape and dtype of a praxis tensor (default: read
    from the safetensors headers).
    """
    from praxis.aws_trainium.model.neuron.checkpoint import tp_layout

    validate_config(ckpt.config)
    head_key = model.action_expert.head_key
    layout = tp_layout(model)
    state = model.state_dict()
    meta = meta or _Reader(ckpt).meta
    plan, used, problems = {}, set(), []
    for name, tensor in state.items():
        entry = layout[name]
        kind = synthesized(entry.checkpoint_key)
        if kind is not None:
            plan[name] = (entry, None, kind)
            continue
        key = praxis_key(entry.checkpoint_key, head_key)
        if key not in ckpt.weight_map:
            problems.append(f"missing praxis tensor {key} for {name}")
            continue
        shape, dtype = meta(key)
        local = list(shape)
        if entry.routed_owner is not None:
            if entry.routed_tp_degree != 1 or shape[0] != NUM_EXPERTS:
                problems.append(f"{key}: routed layout differs")
            local[0] = NUM_EXPERTS // TP_DEGREE
        elif entry.shard_dim is not None:
            if shape[entry.shard_dim] % TP_DEGREE:
                problems.append(
                    f"{key}: dim {entry.shard_dim} is not {TP_DEGREE}-way divisible"
                )
            local[entry.shard_dim] //= TP_DEGREE
        if tuple(local) != tuple(tensor.shape):
            problems.append(
                f"{key}: shape {shape} gives {local}, model has {list(tensor.shape)}"
            )
        widening = (
            re.search(r"\.core\.blocks\.\d+\.s$", name) is not None
            and dtype == torch.bfloat16
            and tensor.dtype == torch.float32
        )
        fp8_bytes = (
            dtype == torch.float8_e4m3fn
            and tensor.dtype == torch.uint8
            and entry.routed_owner is not None
        )
        if dtype != tensor.dtype and not (widening or fp8_bytes):
            problems.append(f"{key}: dtype {dtype}, model has {tensor.dtype}")
        plan[name] = (entry, key, None)
        used.add(key)
    unused = sorted(set(ckpt.weight_map) - used)
    if unused:
        problems.append(f"praxis tensors not used by the Neuron model: {unused[:10]}")
    if problems:
        raise ValueError(
            "Checkpoint does not fit the Neuron policy:\n  " + "\n  ".join(problems)
        )
    return plan


def expert_ownership(ckpt: PraxisCheckpoint, layers: list[str]):
    """Return the validated default expert placement of ``layers``."""
    from praxis.aws_trainium.model.neuron.expert_ownership import (
        validate_expert_ownership_plan,
    )

    return validate_expert_ownership_plan(
        contiguous_ownership_plan(layers, ckpt.index_sha256),
        expert_parallel_degree=TP_DEGREE,
        layer_expert_counts={name: NUM_EXPERTS for name in layers},
        checkpoint_metadata_sha256=ckpt.index_sha256,
    )


def configure_ownership(model, ckpt, layers, tp_rank, ownership=None) -> None:
    """Set the owned experts and the expert placement of each MoE layer of ``model``."""
    ownership = ownership or expert_ownership(ckpt, layers)
    modules = dict(model.named_modules())
    for layer in layers:
        modules[layer].configure_expert_ownership(
            ownership.group_ids_for(layer, tp_rank, 1)
        )
        modules[layer].configure_expert_placement(
            [ownership.group_ids_for(layer, group, 1) for group in range(TP_DEGREE)]
        )


def share_state(source, target, device) -> int:
    """Give the meta module ``target`` the state tensors of the loaded ``source``.

    ``target`` must have the module tree and the state names, shapes and
    dtypes of ``source``. Each parameter and persistent buffer of ``target``
    becomes the same tensor object as in ``source``: no copy, no new memory.
    Every other buffer of ``target`` (the non-persistent ones) is allocated
    empty on ``device``, as ``Module.to_empty`` does. Returns the number of
    shared tensors.

    Example:
        >>> from torch import nn
        >>> a = nn.Linear(2, 2)
        >>> b = nn.Linear(2, 2, device="meta")
        >>> share_state(a, b, "cpu"), b.weight is a.weight
        (2, True)
    """
    src_state = source.state_dict(keep_vars=True)
    dst_state = target.state_dict(keep_vars=True)
    if list(src_state) != list(dst_state):
        raise ValueError("The two models have different state names")
    for name, value in dst_state.items():
        if (value.shape, value.dtype) != (src_state[name].shape, src_state[name].dtype):
            raise ValueError(f"{name}: shape or dtype differs between the models")
    src_modules = dict(source.named_modules())
    shared = 0
    for prefix, module in target.named_modules():
        src = src_modules[prefix]
        dot = f"{prefix}." if prefix else ""
        for name, value in list(module._parameters.items()):
            if value is not None:
                module._parameters[name] = src._parameters[name]
                shared += 1
        for name, value in list(module._buffers.items()):
            if value is None:
                continue
            if name not in module._non_persistent_buffers_set:
                if f"{dot}{name}" not in dst_state:
                    raise RuntimeError(
                        f"{dot}{name}: persistent buffer outside the state"
                    )
                module._buffers[name] = src._buffers[name]
                shared += 1
            else:
                module._buffers[name] = torch.empty_like(value, device=device)
    return shared


#: The expert buffers that ``NeuronMoE.compile_sparse_experts`` builds from the
#: loaded weights: the MXFP8 kernel layout, the MXFP8 router and the sharded
#: shared expert. They depend on the weights only, not on the context depth.
PREPARED_EXPERT_BUFFERS = (
    "_mx_gate_up",
    "_mx_gate_up_scale",
    "_mx_down",
    "_mx_down_scale",
    "_mx_router_weights",
    "_mx_router_bias",
    "_shared_hidden_gu",
    "_shared_hidden_down_bf16",
)


def share_prepared_experts(source, target) -> int:
    """Point the prepared expert buffers of ``target`` at the equal ones of ``source``.

    Run after ``compile_regions`` of both models and before their first call
    (``torch.compile`` traces at the first call, so it reads the shared
    buffers). Each pair must be equal, else nothing is shared. The copies of
    ``target`` are freed. Returns the number of shared buffers.
    """
    from praxis.aws_trainium.model.neuron.moe import NeuronMoE

    src_modules = dict(source.named_modules())
    pairs = []
    for prefix, module in target.named_modules():
        if not isinstance(module, NeuronMoE):
            continue
        src = src_modules[prefix]
        for name in PREPARED_EXPERT_BUFFERS:
            mine, theirs = module._buffers.get(name), src._buffers.get(name)
            if mine is None and theirs is None:
                continue
            if mine is None or theirs is None or not torch.equal(mine, theirs):
                raise RuntimeError(f"{prefix}.{name}: the prepared experts differ")
            pairs.append((module, name, theirs))
    for module, name, value in pairs:
        module._buffers[name] = value
    return len(pairs)


def share_praxis_checkpoint(
    source, model, path: str | Path, *, tp_rank: int, device
) -> dict:
    """Give the meta ``model`` the weights of ``source``, a model loaded by :func:`load_praxis_checkpoint`.

    The two models are ``ChunkPolicyModel`` s of one worker that differ only
    in their context depth. ``model`` gets the same tensors (no second copy
    in device memory) and the same expert placement. Returns a report.
    """
    if type(tp_rank) is not int or tp_rank not in range(TP_DEGREE):
        raise ValueError("Require a TP8/EP8 rank")
    ckpt = PraxisCheckpoint.open(path)
    plan = plan_reads(model, ckpt)
    layers = sorted({e.routed_owner for e, _k, _s in plan.values() if e.routed_owner})
    shared = share_state(source, model, device)
    configure_ownership(model, ckpt, layers, tp_rank)
    return dict(
        checkpoint=str(ckpt.path),
        index_sha256=ckpt.index_sha256,
        shared_tensors=shared,
        routed_layers=len(layers),
    )


def load_praxis_checkpoint(model, path: str | Path, *, tp_rank: int, device) -> dict:
    """Read this rank's slices of a praxis checkpoint into ``model`` on ``device``.

    ``model`` must be the meta ``ChunkPolicyModel`` of a worker whose
    ``configure_neuron_model(tp_rank=...)`` already ran. Returns a report.
    """
    if type(tp_rank) is not int or tp_rank not in range(TP_DEGREE):
        raise ValueError("Require a TP8/EP8 rank")
    ckpt = PraxisCheckpoint.open(path)
    plan = plan_reads(model, ckpt)
    layers = sorted({e.routed_owner for e, _k, _s in plan.values() if e.routed_owner})
    ownership = expert_ownership(ckpt, layers)
    model.to_empty(device=device)
    state = model.state_dict()
    reader = _Reader(ckpt)
    loaded_bytes = 0
    with torch.no_grad():
        for name, (entry, key, kind) in plan.items():
            target = state[name]
            if kind == "zeros":
                value = torch.zeros(target.shape, dtype=target.dtype)
            elif kind == "identity":
                value = torch.arange(target.numel(), dtype=target.dtype).reshape(
                    target.shape
                )
            elif kind == "layout_stamp":
                value = torch.tensor(
                    int(ckpt.config["action_expert"]["layout_stamp"]),
                    dtype=target.dtype,
                )
            else:
                experts = (
                    ownership.group_ids_for(entry.routed_owner, tp_rank, 1)
                    if entry.routed_owner is not None
                    else None
                )
                value = reader.read(key, entry.shard_dim, tp_rank, experts)
            if value.dtype == torch.float8_e4m3fn:
                value = value.view(torch.uint8)  # the FP8 bytes, unchanged
            if tuple(value.shape) != tuple(target.shape):
                raise RuntimeError(
                    f"{name}: read {tuple(value.shape)}, expected {tuple(target.shape)}"
                )
            target.copy_(value.to(dtype=target.dtype).contiguous())
            loaded_bytes += target.numel() * target.element_size()
    configure_ownership(model, ckpt, layers, tp_rank, ownership)
    return dict(
        checkpoint=str(ckpt.path),
        routed_format="mxfp8"
        if any(".routed." in n and n.endswith("_scale") for n in plan)
        else "bf16",
        index_sha256=ckpt.index_sha256,
        tensors=len(plan),
        praxis_tensors=sum(1 for _e, k, _s in plan.values() if k is not None),
        synthesized=sum(1 for _e, _k, s in plan.values() if s is not None),
        routed_layers=len(layers),
        local_bytes=loaded_bytes,
    )
