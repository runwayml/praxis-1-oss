"""MXFP8 routed experts: the quantizer, the converter and the loader map (CPU only)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from praxis.aws_trainium import mxfp8 as M
from praxis.aws_trainium.tools import convert_mxfp8 as C

DATA = Path(__file__).parent / "data"
ROOT = Path(__file__).resolve().parents[3]


def test_quantize_example_and_error() -> None:
    q, s = M.quantize_mxfp8(torch.full((1, 32, 1), 3.0, dtype=torch.bfloat16))
    assert int(s) == 121 and float(q[0, 0, 0]) * 2.0 ** (int(s) - 127) == 3.0
    w = (
        torch.randn(4, 128, 16, generator=torch.Generator().manual_seed(0)) * 0.02
    ).bfloat16()
    q, s = M.quantize_mxfp8(w)
    assert (
        q.dtype == torch.float8_e4m3fn
        and s.shape == (4, 4, 16)
        and s.dtype == torch.uint8
    )
    stats = M.error_stats(w, q, s)
    assert stats["rel_l2"] < 0.05 and stats["cosine"] > 0.998


def _fake_checkpoint(root: Path) -> Path:
    from safetensors.torch import save_file

    root.mkdir()
    gen = torch.Generator().manual_seed(1)
    shards = {
        "model-00001-of-00002.safetensors": {
            "backbone.encoder.core.blocks.2.ffn.routed.gate_up_weight": torch.randn(
                4, 64, 32, generator=gen
            ).bfloat16(),
            "backbone.encoder.core.blocks.2.ffn.router.weight": torch.randn(
                4, 64, generator=gen
            ).bfloat16(),
        },
        "model-00002-of-00002.safetensors": {
            "backbone.encoder.core.blocks.2.ffn.routed.down_weight": torch.randn(
                4, 32, 64, generator=gen
            ).bfloat16(),
            "backbone.encoder.core.blocks.2.ffn.expert_bias": torch.randn(
                4, generator=gen
            ),
        },
    }
    weight_map = {}
    for name, tensors in shards.items():
        save_file(tensors, str(root / name), metadata={"format": "pt"})
        weight_map.update({k: name for k in tensors})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    (root / "config.json").write_text("{}")
    return root


def test_convert_and_verify(tmp_path) -> None:
    from safetensors import safe_open

    src = _fake_checkpoint(tmp_path / "src")
    out = tmp_path / "out"
    report = C.convert(src, out, log=lambda *_: None, routed_count=2)
    assert len(report) == 2
    assert C.verify(src, out, log=lambda *_: None) == []
    assert M.routed_format(out) == "mxfp8" and M.routed_format(src) == "bf16"
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    key = "backbone.encoder.core.blocks.2.ffn.routed.down_weight"
    with safe_open(str(out / index[key + "_scale"]), framework="pt") as f:
        assert f.get_tensor(key + "_scale").shape == (4, 1, 64)
    # A changed byte of an untouched tensor fails the check.
    bias = "backbone.encoder.core.blocks.2.ffn.expert_bias"
    from safetensors.torch import load_file, save_file

    shard = out / index[bias]
    tensors = load_file(str(shard))
    tensors[bias] = tensors[bias] + 1
    save_file(tensors, str(shard), metadata={"format": "pt"})
    assert any("changed" in f for f in C.verify(src, out, log=lambda *_: None))


_PLAN = r"""
import json, sys
from pathlib import Path
import torch
from praxis.aws_trainium.model.chunk_policy.geometry import PolicyGeometry, configure_geometry
g = configure_geometry(PolicyGeometry(height=8, width=39, text_tokens=64, depth=1))
from praxis.aws_trainium.model.neuron.reference import configure_neuron_model
configure_neuron_model(tp_rank=0, routed_format="mxfp8")
from praxis.aws_trainium.model.chunk_policy.model import ChunkPolicyModel
from praxis.aws_trainium import checkpoint as C
tensors = json.loads(Path(sys.argv[1]).read_text())
for key in [k for k in tensors if k.endswith((".ffn.routed.gate_up_weight", ".ffn.routed.down_weight"))]:
    e, k, n = tensors[key][1]
    tensors[key] = ["F8_E4M3", [e, k, n]]
    tensors[key + "_scale"] = ["U8", [e, k // 32, n]]
config = json.loads(Path(sys.argv[2]).read_text())
ckpt = C.PraxisCheckpoint(Path("."), config, {k: "x" for k in tensors}, "0" * 64)
dt = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn, "U8": torch.uint8}
plan = C.plan_reads(ChunkPolicyModel(g, head_key="actions"), ckpt,
                    meta=lambda k: (tensors[k][1], dt[tensors[k][0]]))
print(json.dumps(dict(praxis=sum(1 for _e, k, _s in plan.values() if k),
                      scales=sum(1 for n in plan if ".routed." in n and n.endswith("_scale")))))
"""


def test_mxfp8_tensors_map_into_the_mx_model() -> None:
    pytest.importorskip("torch_neuronx")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0", PYTHONPATH=str(ROOT))
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            _PLAN,
            str(DATA / "praxis-1-yam-tensors.json"),
            str(ROOT / "tests" / "data" / "praxis-1-yam.json"),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-4000:]
    counts = json.loads(out.stdout.strip().splitlines()[-1])
    assert counts == {"praxis": 567 + 34, "scales": 34}
