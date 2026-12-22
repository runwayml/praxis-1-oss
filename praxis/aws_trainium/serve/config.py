"""The serve config of the Neuron server: load, override and validate.

It imports neither torch nor the Neuron SDK, so the entry point can set
``neuron.tp_degree`` before the model modules import
(:mod:`praxis.aws_trainium.parallelism`).

Example:

    >>> cfg = load_config("praxis/aws_trainium/configs/serve_yam.yaml",
    ...                   ["neuron.tp_degree=4"])
    >>> neuron_settings(cfg)["tp_degree"]
    4
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import yaml

from praxis.aws_trainium.parallelism import DEFAULT_TP_DEGREE, parse_tp_degree

#: The optimization switches of the ``neuron`` block, with the values of the
#: served path, and the ``contract.ENABLED_FEATURES`` key that each one sets.
#: They exist to measure each optimization: turn one off with
#: ``--set neuron.<name>=off``. Every switch can change the output bits.
FEATURE_SWITCHES: dict[str, tuple[str, object]] = {
    # nkilib fused QKV projection in the encoder and the decoder.
    "qkv_kernel": ("qkv_projection_kernel", True),
    # The BF16 routed-expert kernel: runway, nkilib_b or nkilib_i.
    "moe_kernel": ("moe_kernel", "nkilib_i"),
    # One-compare local expert routes (off: global scatter, then a gather).
    "moe_local_routing": ("moe_local_lookup", True),
    # Decoder context parallelism (CP8), with its modulation and reduce-scatter exit.
    "decoder_cp": ("decoder_cp8", True),
    # Megatron-style encoder sequence parallelism.
    "encoder_sp": ("encoder_sequence_parallel", True),
    # NKI gated attention output + o-proj kernel in the encoder.
    "encoder_gated_oproj_kernel": ("encoder_gated_output_projection_kernel", False),
    # NKI RoPE + QK-norm kernel in the encoder.
    "encoder_rope_norm_kernel": ("encoder_rope_norm_kernel", False),
    # Split-attention action expert (off: the masked velocity graph).
    "action_split_attention": ("action_split_attention", True),
    # Layer-parallel cross K/V of the split-attention action expert.
    "action_layer_parallel_kv": ("action_expert_layer_parallel", True),
    # The plan prefills the action expert's cross K/V (warm_actions).
    "action_kv_prefill": ("action_kv_prefill", True),
}
MOE_KERNELS = ("runway", "nkilib_b", "nkilib_i")

#: The defaults of the ``neuron`` block of a serve config. ``core_offsets`` of
#: None is ``[0, tp_degree]``: the first core of the groups of ``tp_degree`` cores.
NEURON_DEFAULTS: dict = {
    "platform_target": "auto",
    "cache": "outputs/neuron_cache",
    "text_capacity": 64,
    "text_key_pack": True,
    "layout": "shared",
    "tp_degree": DEFAULT_TP_DEGREE,
    "core_offsets": None,
    **{name: default for name, (_, default) in FEATURE_SWITCHES.items()},
}

#: The checks of the code paths, as (switch, needed switch, needed value).
_REQUIREMENTS = (
    ("decoder_cp", "qkv_kernel", True),
    ("decoder_cp", "moe_kernel", "nkilib_i"),
    ("encoder_sp", "moe_kernel", "nkilib_i"),
    ("moe_local_routing", "moe_kernel", "nkilib_i"),
    ("encoder_gated_oproj_kernel", "encoder_sp", True),
    ("encoder_rope_norm_kernel", "encoder_sp", True),
    ("encoder_rope_norm_kernel", "qkv_kernel", True),
    ("action_layer_parallel_kv", "action_split_attention", True),
    ("action_kv_prefill", "action_split_attention", True),
)


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> dict:
    """Read a YAML config and apply ``key.sub=value`` overrides (YAML values)."""
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def neuron_settings(cfg: dict) -> dict:
    """Return the ``neuron`` block with the defaults, checked.

    Raises ``ValueError`` for an unknown key, an unsupported ``tp_degree``, or
    an optimization switch whose code path needs another switch (``_REQUIREMENTS``).
    ``core_offsets`` is resolved: ``[0, tp_degree]`` when the config sets none.
    """
    n = {**NEURON_DEFAULTS, **(cfg.get("neuron") or {})}
    unknown = sorted(set(n) - set(NEURON_DEFAULTS))
    if unknown:
        raise ValueError(
            f"Unknown neuron settings {unknown}; known: {sorted(NEURON_DEFAULTS)}"
        )
    n["tp_degree"] = parse_tp_degree(n["tp_degree"])
    if n["core_offsets"] is None:
        n["core_offsets"] = [0, n["tp_degree"]]
    for name, (_, default) in FEATURE_SWITCHES.items():
        if isinstance(default, bool) and type(n[name]) is not bool:
            raise ValueError(f"neuron.{name} must be on or off, not {n[name]!r}")
    if n["moe_kernel"] not in MOE_KERNELS:
        raise ValueError(
            f"neuron.moe_kernel must be one of {MOE_KERNELS}, not {n['moe_kernel']!r}"
        )
    for name, needed, value in _REQUIREMENTS:
        if n[name] and n[needed] != value:
            shown = {True: "on", False: "off"}.get(value, value)
            raise ValueError(f"neuron.{name} needs neuron.{needed}: {shown}")
    return n


def feature_overrides(n: dict) -> dict:
    """Return the ``contract.ENABLED_FEATURES`` values of a checked ``neuron`` block.

    Example:

        >>> feature_overrides(neuron_settings({}))["decoder_cp8"]
        True
    """
    return {key: n[name] for name, (key, _) in FEATURE_SWITCHES.items()}
