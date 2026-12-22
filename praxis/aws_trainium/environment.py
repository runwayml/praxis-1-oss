"""Process environment of the Neuron workers.

The values must be set before ``import torch`` in each
worker process. Importing this module does not import torch.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

# A CPU fallback of any operation fails the call instead of running slowly.
from praxis.aws_trainium.model.neuron.runtime import REQUIRED_FALLBACK_ENV

PLATFORM_TARGETS = ("trn2", "trn3")


def platform_target_of(instance_type: str) -> str:
    """Map an instance type such as ``trn2.48xlarge`` to ``trn2`` or ``trn3``."""
    family = instance_type.strip().split(".")[0]
    if family.startswith("trn2"):
        return "trn2"
    if family.startswith("trn3"):
        return "trn3"
    raise RuntimeError(
        f"Instance type {instance_type.strip()!r} has no supported platform target. "
        "Set neuron.platform_target to trn2 or trn3."
    )


def detect_instance_type() -> str:
    """Return the instance type that ``neuron-ls`` reports."""
    try:
        listing = subprocess.run(
            ["neuron-ls"], capture_output=True, text=True, timeout=60, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(
            f"Cannot detect the instance type: neuron-ls failed ({error})."
            " Set neuron.platform_target to trn2 or trn3."
        ) from None
    for line in listing.splitlines():
        if line.startswith("instance-type:"):
            return line.split(":", 1)[1].strip()
    raise RuntimeError(
        "Cannot detect the instance type: neuron-ls reports no instance-type."
        " Set neuron.platform_target to trn2 or trn3."
    )


def resolve_platform_target(choice: str) -> str:
    """Return the platform target of ``choice`` (``auto``, ``trn2`` or ``trn3``)."""
    if choice == "auto":
        return platform_target_of(detect_instance_type())
    if choice not in PLATFORM_TARGETS:
        raise ValueError(f"Unsupported platform target {choice!r}")
    return choice


def worker_environment(cache: Path, platform_target: str) -> dict[str, str]:
    """Return the environment of one worker process.

    NKI traces every kernel for ``platform_target``, so it must match the
    hardware. The compiled graphs go to ``cache``; keep it between boots.
    """
    if platform_target not in PLATFORM_TARGETS:
        raise ValueError(f"Unsupported platform target {platform_target!r}")
    cache = Path(cache)
    return {
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        **REQUIRED_FALLBACK_ENV,
        "NEURON_CC_FLAGS": "--auto-cast=none -O1",
        "NEURON_LOGICAL_NC_CONFIG": "2",
        "NEURON_PLATFORM_TARGET_OVERRIDE": platform_target,
        "TORCH_NEURONX_ENABLE_LAZY_ALLOC": "0",
        "NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "GLOO_SOCKET_IFNAME": "lo",
        "TORCH_NEURONX_NEFF_CACHE_DIR": str(cache / "shared-neff"),
        "TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR": str(cache / "shared-local"),
        "TORCH_NEURONX_HLO_CACHE_DIR": str(cache / "shared-hlo"),
        "NKI_ENABLE_TRACE_CACHE": "0",
        "NEURON_RT_STOCHASTIC_ROUNDING_EN": "0",
    }


def apply_worker_environment(cache: Path, platform_target: str) -> dict[str, str]:
    """Set :func:`worker_environment` in this process and return it."""
    values = worker_environment(cache, platform_target)
    os.environ.update(values)
    return values
