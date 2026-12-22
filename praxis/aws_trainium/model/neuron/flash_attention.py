import torch
from torch import nn
from .attention import AttentionRegion, PolicyMask

def make_native_flash_call(*, padded_text=False):
    import nki
    from nkilib.core.attention.attention_cte import attention_cte
    from torch_neuronx import wrap_nki
    kernel = wrap_nki(nki.jit(attention_cte))
    scalar_kernel = None
    if padded_text:
        from .scalar_flash_attention import make_scalar_flash_call
        scalar_kernel = make_scalar_flash_call()

    def call(q, k, v, scale, *, kv_used_len=None):
        if kv_used_len is not None:
            if scalar_kernel is None:
                raise RuntimeError('Enable padded-text attention before compilation')
            return scalar_kernel(q, k, v, scale, kv_used_len)
        return kernel[2](q=q, k=k, v=v, scale=scale, causal_mask=False, tp_q=True, tp_k=True, tp_out=False, cache_softmax=False, sliding_window=0)
    return call

class NativeFlashSDPA(nn.Module):

    def __init__(self, native_call=None):
        super().__init__()
        self._uses_default_native_call = native_call is None
        self.native_call = make_native_flash_call() if native_call is None else native_call
        self.text_mask = None
        self.native_key_pack = None

    def enable_text_padding(self, *, native_key_pack=False):
        if self._uses_default_native_call:
            self.native_call = make_native_flash_call(padded_text=True)
        if native_key_pack:
            from .kernels.text_key_pack import native_pack_call
            self.native_key_pack = native_pack_call()

    def forward(self, q, k, v, *, block_mask=None):
        return torch.cat(self.region_outputs(q, k, v, block_mask=block_mask), dim=2)

    def region_outputs(self, q, k, v, *, block_mask=None):
        """Original row-max attention pieces in exact canonical query order."""
        if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape:
            raise ValueError('Expected [batch, heads, tokens, head_dim] Q/K/V')
        batch, heads, queries, dim = q.shape
        if q.dtype != torch.bfloat16 or k.shape[0] != batch or k.shape[-1] != dim or (not 1 <= dim <= 128) or heads % k.shape[1]:
            raise ValueError('Native flash requires BF16 Q, compatible GQA, and head_dim <=128')
        if block_mask is None:
            regions = (AttentionRegion(0, queries, ((0, k.shape[2]),)),)
        elif isinstance(block_mask, PolicyMask) and block_mask.mask_mod is None and (block_mask.q_length == queries) and (block_mask.kv_length == k.shape[2]):
            regions = block_mask.regions
        else:
            raise ValueError('Native flash supports exact static policy spans or no mask')
        k, v = (k.to(q.dtype), v.to(q.dtype))
        pieces, next_query = ([], 0)
        scale = dim ** (-0.5)
        for region in regions:
            if region.query_start != next_query or not region.query_start < region.query_stop <= queries:
                raise ValueError('Policy regions must partition all query rows in order')
            next_query = region.query_stop
            count = region.query_stop - region.query_start
            if not region.key_spans:
                pieces.append(torch.zeros(batch, heads, count, dim, device=q.device, dtype=q.dtype))
                continue
            if any((not 0 <= start < stop <= k.shape[2] for start, stop in region.key_spans)):
                raise ValueError('Invalid attention key span')
            if any((left[1] > right[0] for left, right in zip(region.key_spans, region.key_spans[1:]))):
                raise ValueError('Key spans must be disjoint and ordered')
            extra = {}
            if self.text_mask is None:
                keys = torch.cat([k[:, :, start:stop] for start, stop in region.key_spans], dim=2)
                values = torch.cat([v[:, :, start:stop] for start, stop in region.key_spans], dim=2)
            else:
                from .text_padding import scalar_text_keys
                if (self.native_key_pack is not None and len(region.key_spans) == 1
                        and region.key_spans[0][0] == 0):
                    stop, capacity = region.key_spans[0][1], self.text_mask.shape[1]
                    if batch != 1 or stop < 4 + capacity:
                        raise ValueError('Native text packing requires the complete global prefix')
                    keys, values = self.native_key_pack[2](
                        k=k.reshape(k.shape[1], k.shape[2], dim),
                        v=v.reshape(v.shape[1], v.shape[2], dim),
                        text_mask=self.text_mask.reshape(capacity).to(torch.uint8), stop=stop)
                    keys, values = keys[None], values[None]
                    used = stop - capacity + self.text_mask.to(torch.int32).sum(dim=1, dtype=torch.int32)
                else:
                    keys, values, used = scalar_text_keys(k, v, self.text_mask, region.key_spans)
                extra = dict(kv_used_len=used)
            query = q[:, :, region.query_start:region.query_stop].contiguous()
            result = self.native_call(query.reshape(batch * heads, count, dim), keys.reshape(batch * k.shape[1], -1, dim), values.reshape(batch * k.shape[1], -1, dim), scale, **extra)
            pieces.append(result.reshape(batch, heads, count, dim))
        if next_query != queries:
            raise ValueError('Policy regions do not cover all query rows')
        return pieces
