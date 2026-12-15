"""The ``shared`` layout: one worker group, one model per depth, one copy of the weights.

CPU only, no weights. The two-depth model check builds the Neuron models on
the meta device in a subprocess, because their geometry is bound once per
process (``configure_geometry``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from praxis.aws_trainium.checkpoint import share_state

ROOT = Path(__file__).resolve().parents[3]


class _Block(nn.Module):
    def __init__(self, device=None):
        super().__init__()
        self.linear = nn.Linear(3, 2, device=device)
        self.register_buffer("stats", torch.ones(2, device=device))
        self.register_buffer("rows", torch.zeros(4, device=device), persistent=False)


class _Model(nn.Module):
    def __init__(self, device=None):
        super().__init__()
        self.blocks = nn.ModuleList([_Block(device), _Block(device)])
        self.scale = nn.Parameter(torch.full((1,), 2.0, device=device))


def test_share_state_shares_the_state_and_allocates_the_rest() -> None:
    source = _Model()
    target = _Model(device="meta")
    assert share_state(source, target, "cpu") == 1 + 2 * 3
    for (name, a), b in zip(
        source.state_dict(keep_vars=True).items(),
        target.state_dict(keep_vars=True).values(),
        strict=True,
    ):
        assert a is b, name
    # The non-persistent buffers belong to each model.
    for i in range(2):
        rows = target.blocks[i].rows
        assert rows.device.type == "cpu" and rows is not source.blocks[i].rows
    with torch.no_grad():
        source.blocks[0].linear.weight.add_(1)
    assert torch.equal(target.blocks[0].linear.weight, source.blocks[0].linear.weight)


def test_share_state_refuses_another_model() -> None:
    other = nn.Linear(3, 3, device="meta")
    with pytest.raises(ValueError, match="state names|shape or dtype"):
        share_state(nn.Linear(3, 2), other, "cpu")


def test_unknown_layout_is_refused() -> None:
    from praxis.aws_trainium.runtime import NeuronEngine

    with pytest.raises(ValueError, match="Unknown layout"):
        NeuronEngine(
            checkpoint="x",
            vae_weights="x",
            cache="x",
            platform_target="trn3",
            text_capacity=64,
            layout="two_chips",
        )


_MODELS = r"""
import json
import torch
from praxis.aws_trainium.model.chunk_policy.geometry import PolicyGeometry, configure_geometry
configure_geometry(PolicyGeometry(height=8, width=39, text_tokens=64, depth=0))
from praxis.aws_trainium.model.neuron.reference import configure_neuron_model
configure_neuron_model(tp_rank=0, routed_format="bf16")
from praxis.aws_trainium.model.chunk_policy.model import ChunkPolicyModel
from praxis.aws_trainium.checkpoint import share_state
states = []
models = []
for depth in (0, 1):
    m = ChunkPolicyModel(PolicyGeometry(height=8, width=39, text_tokens=64, depth=depth),
                         head_key="actions")
    models.append(m)
    states.append({k: (list(v.shape), str(v.dtype)) for k, v in m.state_dict().items()})
print(json.dumps(dict(same=states[0] == states[1], tensors=len(states[0]),
                      shared=share_state(models[0], models[1], "meta"))))
"""


def test_the_depth_models_have_one_state() -> None:
    """The depth-0 and the depth-1 model hold the same tensors, so they can share them."""
    pytest.importorskip("torch_neuronx")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0", PYTHONPATH=str(ROOT))
    out = subprocess.run(
        [sys.executable, "-c", _MODELS],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-4000:]
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["same"] is True
    assert 0 < result["shared"] <= result["tensors"]
