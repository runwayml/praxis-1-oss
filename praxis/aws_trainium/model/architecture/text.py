from __future__ import annotations
from collections.abc import Mapping
from pathlib import Path
import torch
from torch import Tensor
from praxis.aws_trainium.model.contract import TEXT_SHAPE

def validate_text_embedding(embedding: Tensor) -> Tensor:
    if not isinstance(embedding, Tensor):
        raise TypeError('Text conditioning must be a torch.Tensor')
    if tuple(embedding.shape) != TEXT_SHAPE:
        raise ValueError(f'Expected text shape {TEXT_SHAPE}, got {tuple(embedding.shape)}')
    if embedding.dtype != torch.bfloat16:
        raise ValueError(f'Expected BF16 text conditioning, got {embedding.dtype}')
    if not bool(torch.isfinite(embedding).all()):
        raise ValueError('Text conditioning contains non-finite values')
    return embedding

def load_cached_text(path: str | Path, *, key: str='text', device: str | torch.device='cpu') -> Tensor:
    payload = torch.load(Path(path), map_location='cpu', weights_only=True)
    if isinstance(payload, Mapping):
        if key not in payload:
            raise KeyError(f'Text cache has no {key!r} entry')
        payload = payload[key]
    return validate_text_embedding(payload).to(device=device)
