"""policy clean conditioning and explicit-anchor inputs for main prefix reuse."""
from contextlib import contextmanager
import torch
from praxis.aws_trainium.model import contract
from praxis.aws_trainium.model.architecture.core import modulate
from praxis.aws_trainium.model.engine import EngineRequestContext
from praxis.aws_trainium.model.neuron import encoder_preparation as original


def clean_embedding(tower, tensor, *, zero=None):
    value = tower.input_projections['VideoTensor']([tensor])[0].flatten(1, -2)
    if zero is None:
        zero = torch.zeros((1,), device=tensor.device, dtype=torch.bfloat16)
    mean, scale = tower.t_proj['VideoTensor'](tower.t_embedding(zero))[:, None].chunk(2, -1)
    return modulate(value, mean, 1 + scale)


def known_embedding(tower, text, references, known_clean_chunks):
    if getattr(tower, '_chunk_policy_geometry', None) is None:
        return _legacy_known(tower, text, references, known_clean_chunks)
    project = tower.input_projections
    values = [tower.registers.expand(1, -1, -1),
              project['TextEncodingTensor']([text])[0].flatten(1, -2),
              project['VideoTensor']([references[0]])[0].flatten(1, -2)]
    values.extend(clean_embedding(tower, tensor)
                  for tensor in references[1:known_clean_chunks + 1])
    return torch.cat(values, dim=1)


def unknown_embedding(tower, references, target_noise, known_clean_chunks, time_value, modulate_fn):
    if getattr(tower, '_chunk_policy_geometry', None) is None:
        return _legacy_unknown(tower, references, target_noise, known_clean_chunks, time_value, modulate_fn)
    zero = torch.zeros_like(time_value)
    values = [clean_embedding(tower, tensor, zero=zero)
              for tensor in references[known_clean_chunks + 1:]]
    future = tower.input_projections['VideoTensor']([target_noise])[0].flatten(1, -2)
    mean, scale = tower.t_proj['VideoTensor'](tower.t_embedding(time_value))[:, None].chunk(2, -1)
    values.append(modulate_fn(future, mean, 1 + scale))
    return torch.cat(values, dim=1)


_legacy_known, _legacy_unknown = original.known_embedding, original.unknown_embedding


def install_embedding_adapters():
    """Original preparation graphs call these architecture-only hooks.

    Preserve the original functions for towers without an policy geometry marker.
    No feature flag, kernel, cache lifetime, or graph boundary is changed.
    """
    if original.known_embedding is known_embedding:
        return
    if original.known_embedding is not _legacy_known or original.unknown_embedding is not _legacy_unknown:
        raise RuntimeError('Encoder embedding functions already have a different adapter')
    original.known_embedding, original.unknown_embedding = known_embedding, unknown_embedding


class ChunkPolicyPrefixRunner(original.EncoderPrefixRunner):
    def prepare(self, *args, **kwargs):
        raise ValueError('Use prepare_references with the exact policy anchor and clean prefix')

    @torch.inference_mode()
    def prepare_references(self, references, *, depth, request_context, readiness_agreement=None):
        self._validate_context(request_context, depth)
        if self._active or self._pending is not None:
            raise RuntimeError('Previous preparation must be consumed or discarded')
        if len(references) != depth:
            raise ValueError('Require explicit anchor and depth-1 clean chunks')
        shapes = (contract.ANCHOR_SHAPE,) + (contract.FUTURE_SHAPE,) * (depth - 1)
        for value, shape in zip(references, shapes, strict=True):
            if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                    or value.dtype != torch.bfloat16 or value.device != self.text.device
                    or value.requires_grad or not value.is_contiguous()):
                raise ValueError('Require frozen BF16 references on model device')
        if readiness_agreement is not None:
            if not callable(readiness_agreement):
                raise TypeError('readiness_agreement must be callable or None')
            ready = readiness_agreement(True)
            if type(ready) is not bool:
                raise TypeError('readiness_agreement must return bool')
            if not ready:
                return None
        plan, rope = self.tower._target_plans[depth]
        cut, mask, _ = original.closed_prefix_masks(plan, depth - 1)
        state = self._prepare_prefix(self.tower, self.text, list(references), depth - 1, rope[:, :cut], mask)
        self._pending = original._BoundPrefix(self, request_context, depth, state)
        return self._pending
