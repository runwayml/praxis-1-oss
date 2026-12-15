import torch

# The encoder blocks never call mha.forward: every encoder attention path goes
# through _project/_attend. Both delegate the projections to the TP-aware attention
# module's project_qkv / attend_and_project (model/architecture/core.py), so the
# QKV and output-projection kernels run here exactly as in the decoder.

def _project(module, x, rope_cache):
    if module.kv_bias is not None:
        raise ValueError('VideoAction prefix reuse requires the trained no-KV-bias attention')
    if getattr(module, '_rope_norm_kernel', None) is not None:
        return module._rope_norm_kernel(module.project_qkv(x, split=False), rope_cache)
    return _normalize_qkv(module, rope_cache, *module.project_qkv(x))

def _normalize_qkv(module, rope_cache, query, key, value):
    batch, tokens, _ = query.shape
    query = query.reshape(batch, tokens, module.num_heads, module.head_size).transpose(1, 2)
    key = key.reshape(batch, tokens, module.kv_num_heads, module.head_size).transpose(1, 2)
    value = value.reshape(batch, tokens, module.kv_num_heads, module.head_size).transpose(1, 2)
    if rope_cache is not None and (not module.rope_after_norm):
        query, key = module.apply_rope(query, key, rope_cache)
    if module.q_norm is not None:
        query = module.q_norm(query)
    if module.k_norm is not None:
        key = module.k_norm(key)
    if rope_cache is not None and module.rope_after_norm:
        query, key = module.apply_rope(query, key, rope_cache)
    return (query, key, value)

def _attend(module, x, query, key, value, mask, sp_len=None):
    return module.attend_and_project(x, query, key, value, sp_len=sp_len, block_mask=mask)

# sp_len (encoder sequence parallelism): x is the whole sequence, with no pad row
# (encoder_preparation.sp_attention_input gathers it), so the queries, keys and values cover
# every row, and the output projection reduce-scatters back to this rank's token shard.

def collect_prefix(module, x, rope_cache, mask, prefix_tokens, sp_len=None):
    if type(prefix_tokens) is not int or not 0 <= prefix_tokens < x.shape[1]:
        raise ValueError('prefix_tokens must leave at least one target token')
    query, key, value = _project(module, x, rope_cache)
    output = _attend(module, x, query, key, value, mask, sp_len)
    return (output, key[:, :, :prefix_tokens].clone(), value[:, :, :prefix_tokens].clone())

def reuse_prefix(module, x, rope_cache, prefix_key, prefix_value, sp_len=None):
    query, key, value = _project(module, x, rope_cache)
    if prefix_key.shape != prefix_value.shape or prefix_key.shape[:2] != key.shape[:2]:
        raise ValueError('Cached prefix K/V geometry differs from target attention')
    if prefix_key.shape[-1] != key.shape[-1] or prefix_key.dtype != key.dtype or prefix_value.dtype != value.dtype or (prefix_key.device != key.device) or (prefix_value.device != value.device):
        raise ValueError('Cached prefix K/V dtype or head dimension differs')
    return _attend(module, x, query, torch.cat((prefix_key, key), dim=2), torch.cat((prefix_value, value), dim=2), None, sp_len)
