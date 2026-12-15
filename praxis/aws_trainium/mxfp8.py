"""MXFP8 routed experts: the format that the Neuron MX kernels read.

Only the routed expert weights of the 17 MoE layers are quantized:

* Blocks of 32 consecutive elements along the contraction dimension, dim 1 of
  the ``[E, K, N]`` layout of ``x @ W``: K = 3072 for ``gate_up_weight``
  ``[128, 3072, 2560]`` and K = 1280 for ``down_weight`` ``[128, 1280, 3072]``.
  The praxis checkpoint stores the routed weights in this layout
  (``routed_weight_layout: expert_first``).
* Values: ``float8_e4m3fn``, the shape and key of the BF16 weight.
* Scales: ``uint8`` E8M0 (``2 ** (s - 127)``), ``[E, K / 32, N]``, under the
  key ``<weight key>_scale``. ``s`` is the exponent field of the block's
  absolute maximum minus 7 (the nkilib ``quantize_to_mx`` convention).

A checkpoint with these tensors holds ``quantization_config.json`` beside
``config.json`` (:func:`routed_format`). The Neuron MoE layers then run the
nkilib MX kernels (``model.neuron.moe_cte_mx``); trn3 only.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

MX_BLOCK = 32
FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0
FP8_MAX_EXP = 7  # emax of float8_e4m3fn as nkilib quantize_to_mx uses it
SCALE_BIAS = 127  # E8M0 exponent bias
SCALE_SUFFIX = "_scale"
CONTRACTION_DIM = 1  # [E, K, N]: y = x @ W[e], K is the contraction dimension
EXPERT_CHUNK = 8  # experts quantized at a time (bounds the FP32 working set)
QUANT_METHOD = "runway-mxfp8"
CONFIG_NAME = "quantization_config.json"
ROUTED_SUFFIXES = (".ffn.routed.gate_up_weight", ".ffn.routed.down_weight")


def is_routed_key(key: str) -> bool:
    """True for a routed expert weight of a praxis checkpoint."""
    return key.endswith(ROUTED_SUFFIXES)


def quantize_mxfp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[E, K, N]`` to MXFP8 blocks of 32 along K.

    Returns (values float8_e4m3fn ``[E, K, N]``, scales uint8 E8M0 ``[E, K / 32, N]``).

    Example:
        >>> q, s = quantize_mxfp8(torch.full((1, 32, 1), 3.0, dtype=torch.bfloat16))
        >>> int(s), float(q[0, 0, 0]) * 2.0 ** (int(s) - 127)
        (121, 3.0)
    """
    if weight.ndim != 3 or weight.shape[CONTRACTION_DIM] % MX_BLOCK:
        raise ValueError(
            f"Expected [E, K, N] with K divisible by {MX_BLOCK}, got {tuple(weight.shape)}"
        )
    experts, k, n = weight.shape
    values = torch.empty(weight.shape, dtype=FP8_DTYPE)
    scales = torch.empty((experts, k // MX_BLOCK, n), dtype=torch.uint8)
    for start in range(0, experts, EXPERT_CHUNK):
        x = weight[start : start + EXPERT_CHUNK].float()
        if not torch.isfinite(x).all():
            raise ValueError("Cannot quantize non-finite weights")
        blocks = x.reshape(x.shape[0], k // MX_BLOCK, MX_BLOCK, n)
        amax = blocks.abs().amax(dim=2)
        # Biased exponent field of the block maximum (= floor(log2(amax)) + 127 for normals).
        exponent = (amax.view(torch.int32) >> 23) & 0xFF
        scale = (exponent - FP8_MAX_EXP).clamp(0, 255)
        # Divide by the STORED scale, so dequantization (value * 2 ** (scale - 127)) is exact.
        factor = torch.exp2(scale.to(torch.float32) - SCALE_BIAS).unsqueeze(2)
        quantized = (blocks / factor).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
        values[start : start + EXPERT_CHUNK] = quantized.reshape(x.shape)
        scales[start : start + EXPERT_CHUNK] = scale.to(torch.uint8)
    return values, scales


def dequantize_mxfp8(
    values: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Inverse of :func:`quantize_mxfp8`: ``values * 2 ** (scales - 127)`` per 32-block of K."""
    factor = torch.exp2(scales.to(torch.float32) - SCALE_BIAS).repeat_interleave(
        MX_BLOCK, dim=CONTRACTION_DIM
    )
    return (values.to(torch.float32) * factor).to(dtype)


def error_stats(
    reference: torch.Tensor, values: torch.Tensor, scales: torch.Tensor
) -> dict:
    """Relative L2, max errors and cosine of the dequantized weight against the source."""
    ref = reference.float()
    deq = dequantize_mxfp8(values, scales)
    diff = deq - ref
    return dict(
        rel_l2=float(diff.norm() / ref.norm()),
        max_abs_err=float(diff.abs().max()),
        max_abs_ref=float(ref.abs().max()),
        cosine=float((deq.flatten() @ ref.flatten()) / (deq.norm() * ref.norm())),
        scale_min=int(scales.min()),
        scale_max=int(scales.max()),
    )


def quantization_config(targets: list[str], source_index_sha256: str) -> dict:
    """The ``quantization_config.json`` of a converted praxis checkpoint."""
    return dict(
        quant_method=QUANT_METHOD,
        format="mxfp8-quantized",
        group_size=MX_BLOCK,
        block_dim=CONTRACTION_DIM,
        block_dim_meaning="contraction dim K of the [E, K, N] x @ W layout",
        weight_dtype="float8_e4m3fn",
        scale_dtype="uint8",
        scale_encoding="E8M0, value = 2 ** (s - 127)",
        scale_rule="s = exponent_field(block absmax) - 7 (emax 7, nkilib quantize_to_mx convention)",
        scale_key_suffix=SCALE_SUFFIX,
        rounding="round to nearest even, clamped to +-448",
        targets=targets,
        unchanged="every other tensor of the praxis checkpoint, byte for byte",
        source_index_sha256=source_index_sha256,
    )


def routed_format(checkpoint: str | Path) -> str:
    """Return ``mxfp8`` for a converted praxis checkpoint directory, else ``bf16``.

    The checks are those of ``model.neuron.checkpoint.routed_format_of``.
    """
    path = Path(checkpoint).expanduser() / CONFIG_NAME
    if not path.is_file():
        return "bf16"
    value = json.loads(path.read_text())
    if (
        value.get("quant_method") != QUANT_METHOD
        or value.get("weight_dtype") != "float8_e4m3fn"
        or value.get("group_size") != MX_BLOCK
        or value.get("block_dim") != CONTRACTION_DIM
    ):
        raise ValueError(f"Unsupported quantization config: {path}")
    return "mxfp8"
