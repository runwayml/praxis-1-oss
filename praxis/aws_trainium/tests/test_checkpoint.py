"""The praxis-to-Neuron checkpoint map (CPU only, no weights).

``data/praxis-1-yam-tensors.json`` holds the names, dtypes and shapes of the
567 tensors of ``praxis-1-yam`` (from its safetensors headers). The Neuron
model is built on the meta device in a subprocess, because its geometry is
bound once per process (``configure_geometry``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from praxis.aws_trainium.checkpoint import praxis_key, synthesized

DATA = Path(__file__).parent / "data"
ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "tests" / "data" / "praxis-1-yam.json"


def test_key_map_examples() -> None:
    assert (
        praxis_key("denoiser.encoder.core.blocks.3.mha.in_proj.q_weight", "actions")
        == "backbone.encoder.core.blocks.3.mha.in_proj.q_weight"
    )
    assert (
        praxis_key("denoiser.decoder.decoder.core.modulators.2.weight", "actions")
        == "backbone.decoder.core.modulators.2.weight"
    )
    assert (
        praxis_key("action_expert.head.actions.weight", "actions")
        == "action_expert.head.weight"
    )
    assert (
        praxis_key("action_expert.action_encoder.w1.actions.bias", "actions")
        == "action_expert.action_encoder.w1.bias"
    )
    assert praxis_key("action_expert.action_encoder.w2.weight", "actions") == (
        "action_expert.action_encoder.w2.weight"
    )
    assert synthesized("denoiser.encoder.core.blocks.4.ffn.log2phys") == "identity"
    assert synthesized("denoiser.encoder.t_proj.AudioTensor.weight") == "zeros"
    assert synthesized("action_expert.layout_stamp") == "layout_stamp"
    assert synthesized("denoiser.encoder.core.blocks.4.ffn.router.weight") is None


_PLAN = r"""
import json, os, sys
from pathlib import Path
import torch
from praxis.aws_trainium.model.chunk_policy.geometry import PolicyGeometry, configure_geometry
g = configure_geometry(PolicyGeometry(height=8, width=39, text_tokens=64, depth=1))
from praxis.aws_trainium.model.neuron.reference import configure_neuron_model
configure_neuron_model(tp_rank=0, routed_format="bf16")
from praxis.aws_trainium.model.chunk_policy.model import ChunkPolicyModel
from praxis.aws_trainium import checkpoint as C
tensors = json.loads(Path(sys.argv[1]).read_text())
config = json.loads(Path(sys.argv[2]).read_text())
ckpt = C.PraxisCheckpoint(Path("."), config, {k: "x" for k in tensors}, "0" * 64)
dt = {"BF16": torch.bfloat16, "F32": torch.float32}
plan = C.plan_reads(ChunkPolicyModel(g, head_key="actions"), ckpt,
                    meta=lambda k: (tensors[k][1], dt[tensors[k][0]]))
kinds = {}
for _e, key, kind in plan.values():
    kinds[kind or "praxis"] = kinds.get(kind or "praxis", 0) + 1
print(json.dumps(kinds))
"""


@pytest.mark.skipif(not CONFIG.exists(), reason="needs tests/data/praxis-1-yam.json")
def test_every_praxis_tensor_maps_with_its_shape() -> None:
    pytest.importorskip("torch_neuronx")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0", PYTHONPATH=str(ROOT))
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            _PLAN,
            str(DATA / "praxis-1-yam-tensors.json"),
            str(CONFIG),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-4000:]
    kinds = json.loads(out.stdout.strip().splitlines()[-1])
    # 567 praxis tensors; 17 unused audio projections, 51 routing buffers
    # (log2phys, phys2log, expert_load_ema of 17 MoE layers) and the stamp.
    assert kinds == {"praxis": 567, "zeros": 17 + 17, "identity": 34, "layout_stamp": 1}


def test_config_checks() -> None:
    from praxis.aws_trainium.checkpoint import validate_config

    config = json.loads(CONFIG.read_text())
    validate_config(config)
    droid = json.loads((ROOT / "tests" / "data" / "praxis-1-droid.json").read_text())
    with pytest.raises(ValueError, match="not bimanual"):
        validate_config(droid)


def test_compare_cpu_reference(tmp_path) -> None:
    """The comparison tool on two saved runs (no device, no weights)."""
    import torch

    from praxis.aws_trainium.tools.compare_cpu_reference import compare

    row = {
        f"robot_command.{s}": {"pose": [0.0, 0.0, 0.0, 1, 0, 0, 0, 1, 0, 0, 0, 1]}
        for s in ("left", "right")
    } | {"target_grip.left": 0.5, "target_grip.right": 0.5}
    inputs = dict(
        anchor=torch.ones(1, 192, 1, 8, 39),
        cleans=[],
        text_embedding=torch.ones(1, 18, 2048),
        proprio_all=torch.zeros(1, 1, 20),
    )
    actions = torch.ones(1, 6, 80)
    for name, scale in (("cpu", 1.0), ("near", 1.05), ("far", 1.5)):
        (tmp_path / name).mkdir()
        torch.save(
            dict(
                depth=0, pred_action_norm=actions * scale, commands=[row], inputs=inputs
            ),
            tmp_path / name / "call00.pt",
        )
    rows, passed = compare(tmp_path / "cpu", tmp_path / "near", bound=0.10)
    assert passed and rows[0]["actions_rel_l2"] == 0.05
    assert rows[0]["commands"] == {"xyz_mm": 0.0, "rot_deg": 0.0, "grip": 0.0}
    _, passed = compare(tmp_path / "cpu", tmp_path / "far", bound=0.10)
    assert not passed
