"""Copy canonical prefix K/V to the scalar-mask ABI without framework transposes.

This changes data movement only: register and image keys retain their order,
text moves to the end, and invalid text slots become exact zeros. Attention,
RoPE positions, softmax row maxima and all arithmetic remain in their original
kernels. The general disjoint-span fallback remains in text_padding.py.
"""
from functools import cache
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def pack_text_prefix_keys(k, v, text_mask, stop):
    heads, tokens, dim = k.shape
    capacity = text_mask.shape[0]
    first, last = 4, 4 + capacity
    if k.shape != v.shape or not last <= stop <= tokens or not 1 <= dim <= 128:
        raise ValueError('Require head-major K/V and a complete canonical text prefix')
    keys = nl.ndarray((heads, stop, dim), dtype=k.dtype, buffer=nl.shared_hbm)
    values = nl.ndarray((heads, stop, dim), dtype=v.dtype, buffer=nl.shared_hbm)
    # (source start, length, output start, sanitize text)
    spans = [(0, first, 0, False), (last, stop-last, first, False),
             (first, capacity, stop-capacity, True)]
    index = 0
    for head in range(heads):
        for source_start, length, target_start, is_text in spans:
            for offset in range(0, length, 128):
                if index % nl.num_programs(0) == nl.program_id(0):
                    size = min(128, length-offset)
                    if is_text:
                        mask = nl.ndarray((128, 1), dtype=nl.uint8, buffer=nl.sbuf)
                        nisa.dma_copy(dst=mask[:size], src=text_mask.ap(pattern=[[1,size],[0,1]], offset=offset))
                        predicate = mask[:size].broadcast(1,dim)
                    for src, dst in ((k,keys),(v,values)):
                        raw = nl.ndarray((128,dim), dtype=src.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dst=raw[:size], src=src[head,source_start+offset:source_start+offset+size,:])
                        if is_text:
                            clean = nl.ndarray((128,dim), dtype=src.dtype, buffer=nl.sbuf)
                            nisa.memset(dst=clean[:size], value=0.)
                            nisa.tensor_copy_predicated(dst=clean[:size],src=raw[:size],predicate=predicate)
                            nisa.dma_copy(dst=dst[head,target_start+offset:target_start+offset+size,:],src=clean[:size])
                        else:
                            nisa.dma_copy(dst=dst[head,target_start+offset:target_start+offset+size,:],src=raw[:size])
                index += 1
    return keys, values


@cache
def native_pack_call():
    from torch_neuronx import wrap_nki
    return wrap_nki(pack_text_prefix_keys)
