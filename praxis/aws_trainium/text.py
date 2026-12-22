"""The text encoder on the host CPU, and the padded text of the Neuron policy.

The text encoder does not run on Neuron. The Trainium server encodes each new prompt once on the host CPU with
the praxis text encoder (Qwen3.5-2B, hidden layer -3) and caches it.

:class:`CPUTextEncoder` is :class:`praxis.text_encoder.TextEncoder` without
the pinning of the flash-linear-attention kernels, which needs Triton and a
GPU. Without those kernels transformers runs its PyTorch path; its output
differs in the last bits from the GPU runs of praxis (see "Determinism" in the
praxis README). The praxis CPU reference runs the same PyTorch path.

The Neuron policy compiles one text capacity (``neuron.text_capacity``). Each
prompt is padded to it with zeros and a mask; the masked keys and the routes of
the padding rows are removed (``model.chunk_policy.text_padding``), so the
capacity does not change the actions.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch import Tensor

from praxis.aws_trainium.compat import fix_torchao_metadata

fix_torchao_metadata()  # before praxis.text_encoder imports transformers

from praxis.text_encoder import (  # noqa: E402
    HIDDEN_LAYER,
    MAX_BATCH_SIZE,
    PAD_TO_MULTIPLE_OF,
    TextEncoder,
)

logger = logging.getLogger(__name__)


class CPUTextEncoder(TextEncoder):
    """Qwen3.5-2B on the CPU, in BF16, with the tokenizer settings of praxis."""

    def __init__(
        self,
        path: str | Path,
        hidden_layer: int = HIDDEN_LAYER,
        pad_to_multiple_of: int = PAD_TO_MULTIPLE_OF,
        max_batch_size: int = MAX_BATCH_SIZE,
    ) -> None:
        from transformers import AutoModel, AutoProcessor

        self.device = torch.device("cpu")
        self.hidden_layer = hidden_layer
        self.max_batch_size = max_batch_size
        self.kernel_configs: dict[str, str] = {}
        self.processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)
        self.call_kwargs = {
            "padding": True,
            "truncation": False,
            "add_special_tokens": True,
            "return_attention_mask": True,
            "pad_to_multiple_of": pad_to_multiple_of,
            "return_tensors": "pt",
        }
        self.model = (
            AutoModel.from_pretrained(str(path), local_files_only=True, dtype="auto")
            .eval()
            .requires_grad_(False)
        )


def pad_text(text: Tensor, capacity: int) -> tuple[Tensor, Tensor, int]:
    """Pad ``(1, S, 2048)`` text to ``(1, capacity, 2048)``; return it, its mask and S."""
    if text.ndim != 3 or text.shape[0] != 1 or text.shape[2] != 2048:
        raise ValueError(f"Expected text (1, S, 2048), got {tuple(text.shape)}")
    length = int(text.shape[1])
    if not 1 <= length <= capacity:
        raise ValueError(
            f"The prompt has {length} tokens; the Neuron policy holds at most {capacity}"
            " (neuron.text_capacity)"
        )
    padded = torch.zeros((1, capacity, 2048), dtype=torch.bfloat16)
    padded[:, :length] = text.to(torch.bfloat16)
    mask = torch.arange(capacity)[None] < length
    return padded, mask, length
