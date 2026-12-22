"""Thin private entrypoint for the scalar active-KV mode of the installed nkilib attention_cte.

No attention math is copied or patched. The public nkilib wrapper omits this
argument; its internal implementation already validates and implements it.
The adapter checks the signature and defaults of ``_attention_cte`` before compilation.
The kernel was tested with the Neuron SDK of the README; check it with
``praxis/aws_trainium/tools/qualify_scalar_attention.py`` on another SDK.
"""
from functools import cache
import importlib
import inspect
from pathlib import Path


_nkilib_attention = None


def scalar_attention_entry(q, k, v, scale, kv_used_len):
    return _nkilib_attention(
        q=q, k=k, v=v, scale=scale, kv_used_len=kv_used_len,
        causal_mask=False, tp_q=True, tp_k=True, tp_out=False,
        cache_softmax=False, sliding_window=0)


def attention_contract():
    module = importlib.import_module('nkilib.core.attention.attention_cte')
    path = Path(module.__file__)
    signature = inspect.signature(module._attention_cte)
    expected = dict(kv_used_len=None, causal_mask=True, tp_q=True, tp_k=False,
                    tp_out=False, cache_softmax=False, sliding_window=None,
                    k_prior=None, v_prior=None, prior_used_len=None,
                    global_cp_deg=None, bound_min=None, bound_max=None,
                    position_bias=None, allow_vector_exp=True)
    if any(name not in signature.parameters or signature.parameters[name].default != default
           for name, default in expected.items()):
        raise RuntimeError('Scalar attention: the nkilib _attention_cte signature/defaults changed')
    return module, dict(path=str(path), signature=str(signature),
        public_signature=str(inspect.signature(module.attention_cte)),
        implementation='_attention_cte', entrypoint='scalar_attention_entry',
        kv_used_len_shape=[1], kv_used_len_dtype='int32', causal_mask=False,
        native_prefix_cache=False, sequence_bounds=False, context_parallel=False,
        sliding_window=0, psum_num_banks=module._psum_num_banks())


@cache
def make_scalar_flash_call():
    global _nkilib_attention
    import nki
    from torch_neuronx import wrap_nki
    module, _ = attention_contract()
    _nkilib_attention = module._attention_cte
    entry = nki.jit(scalar_attention_entry)
    # Match the public entrypoint's options for the same target. In the
    # seven-bank DMA-to-PE mode, transpose scratch needs address rotation.
    if module._psum_num_banks() == 7:
        entry = entry.enable_address_rotation().enable_non_ssa_legalization()
    kernel = wrap_nki(entry)

    def call(q, k, v, scale, kv_used_len):
        return kernel[2](q=q, k=k, v=v, scale=scale, kv_used_len=kv_used_len)
    return call
