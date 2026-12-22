"""The ``neuron`` serve config block and the TP/EP degree (``neuron.tp_degree``).

CPU only, no weights, no Neuron SDK. The degree is read when the model modules
import, so the checks that need a degree run in a subprocess.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from praxis.aws_trainium.parallelism import parse_tp_degree
from praxis.aws_trainium.serve.config import load_config, neuron_settings

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "praxis" / "aws_trainium" / "configs"


def _run(code: str, tp: str | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0", PYTHONPATH=str(ROOT))
    env.pop("PRAXIS_TRN_TP", None)
    if tp is not None:
        env["PRAXIS_TRN_TP"] = tp
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=300,
    )


def test_the_shipped_configs_validate() -> None:
    for name, tp, offsets in (
        ("serve_yam.yaml", 8, [0, 8]),
        ("serve_yam_trn2.yaml", 4, [0]),
    ):
        n = neuron_settings(load_config(CONFIGS / name))
        assert (n["tp_degree"], n["core_offsets"]) == (tp, offsets)


def test_the_degree_is_set_like_every_other_setting() -> None:
    cfg = load_config(CONFIGS / "serve_yam.yaml", ["neuron.tp_degree=4"])
    assert neuron_settings(cfg)["tp_degree"] == 4


def test_the_core_offsets_follow_the_degree_unless_set() -> None:
    assert neuron_settings({})["core_offsets"] == [0, 8]
    assert neuron_settings({"neuron": {"tp_degree": 4}})["core_offsets"] == [0, 4]
    cfg = {"neuron": {"tp_degree": 4, "core_offsets": [0]}}
    assert neuron_settings(cfg)["core_offsets"] == [0]


@pytest.mark.parametrize("value", [0, 2, 6, 16, "x", None])
def test_an_unsupported_degree_is_refused(value: object) -> None:
    with pytest.raises(ValueError, match="tp_degree"):
        parse_tp_degree(value)
    with pytest.raises(ValueError, match="tp_degree"):
        neuron_settings({"neuron": {"tp_degree": value}})


def test_an_unknown_neuron_setting_is_refused() -> None:
    with pytest.raises(ValueError, match="Unknown neuron settings"):
        neuron_settings({"neuron": {"tp_degre": 4}})


def test_the_environment_sets_the_degree_of_the_model_modules() -> None:
    code = (
        "from praxis.aws_trainium.model import contract as c;"
        "print(c.POLICY_WORKERS, c.VAE_WORKERS, c.WORLD_SIZE)"
    )
    assert _run(code).stdout.split() == ["8", "8", "16"]
    assert _run(code, tp="4").stdout.split() == ["4", "4", "8"]
    assert _run(code, tp="6").returncode != 0


def test_the_degree_cannot_change_after_the_model_modules_import() -> None:
    code = (
        "from praxis.aws_trainium.parallelism import configure_tp_degree as f;"
        "import praxis.aws_trainium.model.contract;"
        "print(f(8));"
        "f(4)"
    )
    out = _run(code)
    assert out.stdout.split() == ["8"]
    assert out.returncode != 0 and "before the first import" in out.stderr


def test_the_shared_expert_slices_cover_the_hidden_dim_at_each_degree() -> None:
    """The slices of the ranks are disjoint and add up to the whole matrix.

    A literal 8 here left half of the shared expert out at TP4.
    """
    code = """
import torch
from praxis.aws_trainium.model import contract
from praxis.aws_trainium.model.neuron.expert_parallel import shard_shared_weights
hidden, channels = 64, 6
down = torch.arange(hidden * channels, dtype=torch.float32).reshape(hidden, channels).bfloat16()
gate_up = torch.randn(channels, 2 * hidden).bfloat16()
parts = [shard_shared_weights(gate_up, down, r) for r in range(contract.POLICY_WORKERS)]
assert all(p[1].shape == (hidden // contract.POLICY_WORKERS, channels) for p in parts)
assert torch.equal(torch.cat([p[1] for p in parts]), down)
gate = torch.cat([p[0][:, : hidden // contract.POLICY_WORKERS] for p in parts], dim=1)
assert torch.equal(gate, gate_up[:, :hidden])
print("ok", contract.POLICY_WORKERS)
"""
    for tp in ("4", "8"):
        out = _run(code, tp=tp)
        assert out.returncode == 0, out.stderr[-3000:]
        assert out.stdout.split() == ["ok", tp]
