"""Package-metadata fixes for the Neuron container images.

The torch-neuronx images install ``torchao-neuron``, which provides the
``torchao`` module under another distribution name. transformers finds the
module, then asks for the version of the ``torchao`` distribution and fails
at import (``PackageNotFoundError: torchao``). :func:`fix_torchao_metadata`
answers that one query with the version of ``torchao-neuron``. It changes
nothing when the ``torchao`` distribution exists or no ``torchao`` module is
installed.
"""

from __future__ import annotations

import importlib.metadata as metadata
import importlib.util

_ALIASES = {"torchao": "torchao-neuron"}
_installed = False


def fix_torchao_metadata() -> bool:
    """Make ``importlib.metadata.version('torchao')`` work; return True if patched."""
    global _installed
    if _installed:
        return True
    if importlib.util.find_spec("torchao") is None:
        return False
    try:
        metadata.version("torchao")
        return False
    except metadata.PackageNotFoundError:
        pass
    try:
        metadata.version(_ALIASES["torchao"])
    except metadata.PackageNotFoundError:
        return False
    original = metadata.version

    def version(name: str) -> str:
        try:
            return original(name)
        except metadata.PackageNotFoundError:
            if name in _ALIASES:
                return original(_ALIASES[name])
            raise

    metadata.version = version
    _installed = True
    return True
