"""nkilib conv3d with 16-byte SBUF heap alignment, copied here to fix an SBUF write race on trn3.

Stock ``nkilib.experimental.conv.conv3d`` packs its SBUF heap buffers at 4-byte alignment, so two
adjacent buffers can share a 16-byte block. When a DMA prefetch writes into one and a compute engine
into the other with no ordering between them, one of the writes is lost. On trn3 6 of the VAE
encoder's 135 NKI-conv shapes return corrupted outputs on about half of the calls.

The four modules are nki_library 1.0.23266.0a0+b31e467e (the SDK image; public equivalent
aws-neuron/nki-library ad2f1b9, see each file's header for its exact source) with these changes:
- ``allocator``: ``SbufManager`` takes a ``heap_align`` argument (default 4, the stock value), used by
  ``alloc_heap`` when no ``align`` is given.
- ``conv3d_helpers``: ``_HEAP_ALIGN = max(nl.tile_size.sbuf_min_align, 16)``.
- ``conv3d_kernels``: both ``SbufManager`` constructions pass ``heap_align=_HEAP_ALIGN``.
- ``conv3d``: a caller-provided ``sbm`` gets ``heap_align = _HEAP_ALIGN`` for the call, then its own
  value back. It must be this package's ``SbufManager``.
- Imports: ``allocator`` is the package's own copy, everything else comes from the installed
  ``nkilib.core.utils``. Other nkilib kernels keep the stock allocator.

To update: copy ``core/utils/allocator.py`` and ``experimental/conv/conv3d{,_helpers,_kernels}.py`` of
the new nkilib here and redo these changes and the file headers. Delete the package once nkilib aligns
its conv3d heap itself. ``test/neuron/test_vae_conv3d.py`` checks it on every shape of the encoder.
"""
