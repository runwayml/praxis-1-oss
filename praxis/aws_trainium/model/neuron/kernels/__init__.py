"""The NKI kernels of the Neuron policy: the kernel source written or copied here.

- ``nkilib_conv3d/``: the nkilib conv3d of the VAE encoder, copied with 16-byte
  SBUF heap alignment (an SBUF write race fix).
- ``sparse_moe_ep_accumulate_nki.py``: the expert-parallel MoE dispatch kernel
  of ``moe_kernel='runway'``.
- ``gated_oproj_kernel.py``: the gated attention output projection.
- ``rope_norm_kernel.py``: RoPE with the Q/K RMSNorm of the attention.
- ``text_key_pack.py``: the packing of the valid padded-text keys.

The modules of ``model/neuron/`` that call nkilib library kernels (attention,
MoE, QKV, MLP, output projection) stay beside the model code they serve.
"""
