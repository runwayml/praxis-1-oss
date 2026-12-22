"""The tensor- and expert-parallel degree of the Neuron policy (``neuron.tp_degree``).

The degree is a constant of the model modules: they read ``POLICY_WORKERS`` of
:mod:`praxis.aws_trainium.model.contract` when they import. So it is set before
the first of them imports, as the compile cache of :mod:`praxis.compile_cache`
is set before ``import torch``. :func:`configure_tp_degree` writes the
environment variable that ``contract`` reads, so the worker processes that the
engine starts inherit it.

* 8: the layout of trn3 (8 LNC2 cores, 2 chips). The default.
* 4: one trn2.3xlarge (4 LNC2 cores).

This module imports neither torch nor the Neuron SDK.

Example:

    >>> configure_tp_degree(8)
    8
"""

from __future__ import annotations

import os
import sys

TP_DEGREE_ENV = "PRAXIS_TRN_TP"
TP_DEGREES: tuple[int, ...] = (4, 8)
DEFAULT_TP_DEGREE = 8
_CONTRACT = "praxis.aws_trainium.model.contract"


def parse_tp_degree(value: object) -> int:
    """Return ``value`` as a supported degree, or raise ``ValueError``.

    Example:

        >>> parse_tp_degree("4")
        4
    """
    try:
        degree = int(str(value))
    except ValueError:
        degree = -1
    if degree not in TP_DEGREES:
        raise ValueError(
            f"neuron.tp_degree must be one of {list(TP_DEGREES)}, got {value!r}"
        )
    return degree


def configure_tp_degree(degree: object) -> int:
    """Set the degree for this process and the workers that it starts. Return it.

    Call it before anything imports the model modules. When
    ``praxis.aws_trainium.model.contract`` is already imported with another
    degree, the call raises ``RuntimeError``: the modules hold the old value.

    Example:

        >>> configure_tp_degree(4)
        4
    """
    n = parse_tp_degree(degree)
    loaded = sys.modules.get(_CONTRACT)
    if loaded is not None and loaded.POLICY_WORKERS != n:
        raise RuntimeError(
            f"neuron.tp_degree={n}, but the model modules are loaded with "
            f"{loaded.POLICY_WORKERS}. Set the degree before the first import of "
            "praxis.aws_trainium.model (the serve entry point does)."
        )
    os.environ[TP_DEGREE_ENV] = str(n)
    return n


def tp_degree_from_env() -> int:
    """Return the degree that the environment sets (the default is 8).

    Example:

        >>> tp_degree_from_env() in TP_DEGREES
        True
    """
    return parse_tp_degree(os.environ.get(TP_DEGREE_ENV, DEFAULT_TP_DEGREE))
