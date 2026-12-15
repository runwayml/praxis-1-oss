"""Request-owned text masks for a fixed-capacity, single-request policy worker.

Call compile_regions(model, padded_text=True) once, then pass text_mask and
text_valid_length with the padded text embeddings to sample/prepare.
The mask stays leased until prepared actions are consumed or discarded.
Only tensor values change with prompt length; graph geometry and RoPE stay fixed.
"""
from dataclasses import dataclass
from threading import Lock
from types import MethodType

import torch


def _encoder_forward(tower, *args, **kwargs):
    from praxis.aws_trainium.model.architecture.model import FixedTower
    text = torch.where(tower._text_mask[:, :, None], args[0][0], 0)
    return FixedTower.forward(tower, [text], *args[1:], **kwargs)


def validate_text(text, text_mask, text_valid_length, *, capacity):
    if (not isinstance(text, torch.Tensor) or text.device.type != 'cpu'
            or text.dtype != torch.bfloat16 or text.shape != (1, capacity, 2048)):
        raise ValueError('Require CPU BF16 text [1,capacity,2048]')
    if (not isinstance(text_mask, torch.Tensor) or text_mask.device.type != 'cpu'
            or text_mask.dtype != torch.bool or text_mask.shape != (1, capacity)):
        raise ValueError('Require CPU bool text_mask [1,capacity]')
    if type(text_valid_length) is not int or not 1 <= text_valid_length <= capacity:
        raise ValueError('Valid text length must be nonempty and fit the capacity')
    if not torch.equal(text_mask, torch.arange(capacity)[None] < text_valid_length):
        raise ValueError('text_mask must be exactly the declared contiguous valid prefix')
    if not bool(torch.isfinite(text[:, :text_valid_length]).all()):
        raise ValueError('Valid text embeddings must be finite')


@torch.inference_mode()
def install_text_padding(model, *, native_key_pack=False):
    """Install on an initialized model before compiling any policy graphs.

    The initial port supports cold and one-history-chunk layouts. Longer prefix
    preparation has additional partial-row layouts and must be qualified separately.
    """
    from praxis.aws_trainium.model.neuron.flash_attention import NativeFlashSDPA
    from praxis.aws_trainium.model.neuron.moe import NeuronMoE
    if getattr(model, '_text_padding_enabled', False):
        raise RuntimeError('Install text padding only once on a fresh model')
    if model.geometry.depth not in (0, 1):
        raise ValueError('Padded text currently supports zero or one history chunk')
    encoder = model.denoiser.encoder
    mask = torch.ones((1, model.geometry.text_tokens), dtype=torch.bool,
                      device=encoder.registers.device)
    attention, owners = [], [encoder, model.action_expert]
    for block in encoder.core.blocks:
        if not isinstance(block.mha.sdpa, NativeFlashSDPA):
            raise ValueError('Padded text requires native row-max attention')
        attention.append(block.mha.sdpa)
        if isinstance(block.ffn, NeuronMoE):
            owners.append(block.ffn)
    for module in attention:
        module.enable_text_padding(native_key_pack=native_key_pack)
        module.text_mask = mask
    for owner in owners:
        owner._text_mask = mask
        if isinstance(owner, NeuronMoE):
            owner._text_padding_chunk_tokens = model.geometry.chunk_tokens
    model._text_mask_owners, model._text_attention_owners = tuple(owners), tuple(attention)
    encoder.forward = MethodType(_encoder_forward, encoder)
    model._text_request_lock = Lock()
    model._text_padding_enabled = True


@dataclass(eq=False)
class TextLease:
    model: object
    text: torch.Tensor
    mask: torch.Tensor
    closed: bool = False

    def close(self):
        if self.closed:
            return
        if getattr(self.model, '_text_lease', None) is not self:
            raise RuntimeError('Text mask is no longer owned by this request')
        self.closed = True
        self.model._text_lease = None
        self.model._text_request_lock.release()


@torch.inference_mode()
def acquire_text(model, text, text_mask, text_valid_length, *, device):
    from .sampler import _LOCK
    enabled = getattr(model, '_text_padding_enabled', False)
    if not enabled:
        if text_mask is not None or text_valid_length is not None:
            raise ValueError('Compile the model with padded_text=True before using a text mask')
        return None
    if model.geometry.depth not in (0, 1):
        raise ValueError('Padded text currently supports zero or one history chunk')
    # A plan close must not let the next request rebind a mask while any native
    # sample/finish is still executing under the existing worker admission lock.
    if not _LOCK.acquire(blocking=False):
        raise RuntimeError('The policy worker is executing another request')
    try:
        if not model._text_request_lock.acquire(blocking=False):
            raise RuntimeError('Another request owns the padded-text model')
        try:
            # Own host inputs before validation or device transfer. Neither caller
            # mutation nor a cache hit can change a pending prepared request's mask.
            owned_text = text.detach().clone() if isinstance(text, torch.Tensor) else text
            owned_mask = text_mask.clone() if isinstance(text_mask, torch.Tensor) else text_mask
            validate_text(owned_text, owned_mask, text_valid_length, capacity=model.geometry.text_tokens)
            owned_text = torch.where(owned_mask[:, :, None], owned_text, 0).contiguous()
            mask = owned_mask.to(device=device, copy=True)
            for owner in model._text_mask_owners:
                owner._text_mask = mask
            for owner in model._text_attention_owners:
                owner.text_mask = mask
            lease = TextLease(model, owned_text, mask)
            model._text_lease = lease
            return lease
        except BaseException:
            model._text_request_lock.release()
            raise
    finally:
        _LOCK.release()
