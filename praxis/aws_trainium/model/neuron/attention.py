from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class AttentionRegion:
    query_start: int
    query_stop: int
    key_spans: tuple

@dataclass(frozen=True)
class PolicyMask:
    q_length: int
    kv_length: int
    regions: tuple
    mask_mod: object = None

def masked_attention(q, k, v, attn_mask, *, query_block_size=128, key_block_size=512):
    batch, heads, q_len, dim = q.shape
    kv_heads, kv_len, value_dim = k.shape[1], k.shape[2], v.shape[3]
    groups = heads // kv_heads
    scale = dim ** -0.5
    dense = torch.broadcast_to(attn_mask, (batch, heads, q_len, kv_len))
    k, v = k.to(q.dtype), v.to(q.dtype)
    chunks = []
    for q0 in range(0, q_len, query_block_size):
        q1 = min(q0 + query_block_size, q_len)
        query = q[:, :, q0:q1].reshape(batch, kv_heads, groups, q1 - q0, dim).float()
        shape = (batch, kv_heads, groups, q1 - q0, 1)
        minimum = torch.finfo(torch.float32).min
        maximum = torch.full(shape, minimum, dtype=torch.float32, device=q.device)
        denominator = torch.zeros(shape, dtype=torch.float32, device=q.device)
        numerator = torch.zeros((*shape[:-1], value_dim), dtype=torch.float32, device=q.device)
        for k0 in range(0, kv_len, key_block_size):
            k1 = min(k0 + key_block_size, kv_len)
            key = k[:, :, k0:k1].unsqueeze(2).float()
            value = v[:, :, k0:k1].unsqueeze(2).float()
            scores = torch.matmul(query, key.transpose(-1, -2)) * scale
            allowed = dense[:, :, q0:q1, k0:k1].reshape(batch, kv_heads, groups, q1 - q0, k1 - k0)
            scores = torch.where(allowed, scores, minimum)
            next_maximum = torch.maximum(maximum, scores.amax(dim=-1, keepdim=True))
            correction = torch.exp(maximum - next_maximum)
            probabilities = torch.exp(scores - next_maximum)
            probabilities = torch.where(allowed, probabilities, 0.0)
            numerator = numerator * correction + torch.matmul(probabilities, value)
            denominator = denominator * correction + probabilities.sum(dim=-1, keepdim=True)
            maximum = next_maximum
        result = numerator / torch.where(denominator > 0, denominator, 1.0)
        chunks.append(result.reshape(batch, heads, q1 - q0, value_dim).to(q.dtype))
    return torch.cat(chunks, dim=2)

# ----- Split attention: attention over disjoint key sets, merged without concatenating K/V.
# A partial attention returns (numerator [b, kv_heads, groups, q, dv], maximum [b, kv_heads, groups, q, 1],
# denominator [b, kv_heads, groups, q, 1]), all fp32 and unnormalised; merge_partial_attention combines parts.

def partial_dense_attention(q, k, v, key_mask=None):
    """Unnormalised attention over one key set, optionally excluding padded rows.

    Masked K/V are sanitized before either matmul: multiplying a zero probability
    by a poisoned value would still produce NaN. Invalid rows contribute neither
    probability mass nor values to the log-sum-exp merge.
    """
    batch, heads, q_len, dim = q.shape
    kv_heads = k.shape[1]
    groups = heads // kv_heads
    scale = dim ** -0.5
    query = q.reshape(batch, kv_heads, groups, q_len, dim).float()
    if key_mask is not None:
        if key_mask.dtype != torch.bool or key_mask.shape != (batch, k.shape[2]):
            raise ValueError('Require a boolean [batch, key rows] mask')
        allowed = key_mask[:, None, :, None]
        k, v = torch.where(allowed, k, 0), torch.where(allowed, v, 0)
    key = k.unsqueeze(2).float()
    value = v.unsqueeze(2).float()
    scores = torch.matmul(query, key.transpose(-1, -2)) * scale
    if key_mask is not None:
        allowed = key_mask[:, None, None, None, :]
        scores = torch.where(allowed, scores, torch.finfo(torch.float32).min)
    maximum = scores.amax(dim=-1, keepdim=True)
    probabilities = torch.exp(scores - maximum)
    if key_mask is not None:
        probabilities = torch.where(allowed, probabilities, 0.)
    numerator = torch.matmul(probabilities, value)
    return numerator, maximum, probabilities.sum(dim=-1, keepdim=True)

def merge_partial_attention(partials, dtype):
    """Log-sum-exp merge of partial attentions over disjoint key sets, normalised and cast to `dtype`.

    Each part is rescaled by exp(m_i - m) with m the elementwise max of the parts' maxima. With one part the
    factor is exp(0) = 1 exactly, so the result equals the base function's `numerator / denominator` bitwise.
    Returns [b, kv_heads * groups, q, dv].
    """
    maximum = partials[0][1]
    for _, part_maximum, _ in partials[1:]:
        maximum = torch.maximum(maximum, part_maximum)
    numerator, denominator = None, None
    for part_numerator, part_maximum, part_denominator in partials:
        correction = torch.exp(part_maximum - maximum)
        if numerator is None:
            numerator, denominator = part_numerator * correction, part_denominator * correction
        else:
            numerator = numerator + part_numerator * correction
            denominator = denominator + part_denominator * correction
    batch, kv_heads, groups, q_len, value_dim = numerator.shape
    result = numerator / torch.where(denominator > 0, denominator, 1.)
    return result.reshape(batch, kv_heads * groups, q_len, value_dim).to(dtype)

def split_dense_attention(q, kv_parts, key_masks=None):
    """Attention of q over the concatenation of kv_parts (a sequence of (k, v)) without concatenating them:
    one partial_dense_attention per part, then merge. Output [b, heads, q, dv] in q.dtype."""
    if key_masks is None:
        return merge_partial_attention([partial_dense_attention(q, k, v) for k, v in kv_parts], q.dtype)
    return merge_partial_attention([partial_dense_attention(q, k, v, mask)
        for (k, v), mask in zip(kv_parts, key_masks, strict=True)], q.dtype)
