"""Fixed-capacity text slots with dynamic validity, independent of padding data.

Physical rows remain [4 registers, capacity text slots, anchor, clean, target].
Real text RoPE coordinates are therefore unchanged. Attention moves the text K/V
block to the end of each allowed key region, then uses the nkilib attention kernel's
dynamic valid-key count. Neither a tensor value nor prompt length changes
a Python slice or graph shape.
"""
import torch


def canonical_row_mask(text_mask, rows):
    """Validity of canonical rows, including all nontext tokens."""
    capacity = text_mask.shape[1]
    if text_mask.shape[0] != 1 or text_mask.dtype != torch.bool or rows < 4 + capacity:
        raise ValueError('Require one boolean text mask and the canonical global prefix')
    return torch.cat((torch.ones(1, 4, dtype=torch.bool, device=text_mask.device), text_mask,
                      torch.ones(1, rows - 4 - capacity, dtype=torch.bool, device=text_mask.device)), dim=1)


def routing_row_mask(module, rows):
    text_mask = getattr(module, '_text_mask', None)
    if text_mask is None:
        return None
    # The second encoder pass contains only target rows; its prefix K/V is
    # reused. The first pass always includes at least the complete globals.
    if rows == module._text_padding_chunk_tokens:
        return None
    return canonical_row_mask(text_mask, rows)[0]


def scalar_text_keys(k, v, text_mask, spans):
    """Sanitize/permutate keys and return one dynamic valid-prefix length.

    Host validation guarantees a contiguous valid text prefix. Every query in
    this static policy region then has the same visible keys: all nontext keys
    followed by valid text. The scalar is an int32 tensor with fixed shape(1,),
    never a Python length. Invalid K/V values are zeroed before kernel reads,
    including NaN/Inf padding. Original physical/RoPE token rows are unchanged.
    """
    capacity = text_mask.shape[1]
    first, last = 4, 4 + capacity
    if (k.ndim != 4 or k.shape != v.shape or k.shape[0] != 1
            or text_mask.shape != (1, capacity) or text_mask.dtype != torch.bool):
        raise ValueError('Require canonical single-batch K/V and a boolean text mask')
    if not any(start <= first and stop >= last for start, stop in spans):
        raise ValueError('Every padded-text key region must contain all text slots')
    nontext = []
    for start, stop in spans:
        if start < first:
            nontext.append((start, min(stop, first)))
        if stop > last:
            nontext.append((max(start, last), stop))
    allowed = text_mask[:, None, :, None]
    key_text = torch.where(allowed, k[:, :, first:last], 0)
    value_text = torch.where(allowed, v[:, :, first:last], 0)
    keys = torch.cat([*[k[:, :, a:b] for a, b in nontext], key_text], dim=2)
    values = torch.cat([*[v[:, :, a:b] for a, b in nontext], value_text], dim=2)
    upper = keys.shape[2] - capacity + text_mask.to(torch.int32).sum(dim=1, dtype=torch.int32)
    return keys, values, upper
