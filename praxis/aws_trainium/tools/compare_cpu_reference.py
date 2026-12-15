"""Compare the Neuron pipeline with the praxis pipeline on the CPU, call by call.

Both pipelines run one session of the ``configs/serve_yam.yaml`` sampler
settings (2 Euler steps, ``t_shift`` 1.0, no text guidance, ``window_joint``,
``max_context_chunks`` 1, the video decoder of the last step skipped) on the
observations ``praxis.bimanual.warmup_obs(0 .. steps - 1)``, with the same
prompt and seed. Each call saves its inputs (anchor, cleans, text, proprio),
its normalized actions ``(1, 6, 80)`` and its commands.

Three steps, each in its own process:

1. ``cpu OUT``: the praxis pipeline (:class:`praxis.pipeline.PraxisPipeline`)
   on the CPU, in BF16. Two parts of it need CUDA, so they run another path
   with the same math: the VAE encode runs the eager ``Encoder`` modules in
   FP32, and the attention runs the eager flex attention. A call takes
   minutes. It imports ``praxis.model`` and so needs ``triton`` installed
   (no GPU).
2. ``neuron OUT``: :class:`praxis.aws_trainium.pipeline.TrainiumPipeline` on
   a trn3 host, with the Neuron workers of ``--layout``.
3. ``compare CPU_DIR NEURON_DIR``: prints the differences of each call and
   fails when the relative L2 error of the actions exceeds ``--bound``, or
   when the text embeddings or the proprio differ (they are the same host
   code).

The two BF16 implementations do not give the same bits: their kernels and
summation orders differ, and the Neuron sampler keeps the video state of
step 1 in BF16. The default bound is 10 % relative L2 error of the actions.

Usage, from the root of the repository::

    TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m praxis.aws_trainium.tools.compare_cpu_reference cpu outputs/cmp/cpu
    python -m praxis.aws_trainium.tools.compare_cpu_reference neuron outputs/cmp/neuron
    python -m praxis.aws_trainium.tools.compare_cpu_reference compare outputs/cmp/cpu outputs/cmp/neuron
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

PROMPT = "Pick up the pen from the center of the table, then place the pen in the bag"
BOUND = 0.10


def _session_args(args) -> dict:
    return dict(
        prompt=args.prompt,
        seed=args.seed,
        max_context_chunks=1,
        control_mode="none",
        exec_horizon=24,
        skip_last_video=True,
    )


def _save(result, step: int, seconds: float, out: Path) -> None:
    import torch

    def own(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()
        if isinstance(value, list):
            return [own(v) for v in value]
        return value

    record = dict(
        step=step,
        depth=result.depth,
        seed=result.seed,
        seconds=seconds,
        pred_action_norm=result.pred_action_norm.detach().cpu().float(),
        commands=result.commands,
        inputs={k: own(v) for k, v in result.inputs.items()},
    )
    torch.save(record, out / f"call{step:02d}.pt")
    print(f"call {step} depth {result.depth} {seconds:.1f} s", flush=True)


def run_cpu(args) -> int:
    from praxis.aws_trainium.compat import fix_torchao_metadata

    fix_torchao_metadata()
    import torch
    from torch.nn.attention.flex_attention import flex_attention

    from praxis import bimanual
    from praxis import layers as L
    from praxis import vae as V
    from praxis.model import SamplerSettings
    from praxis.pipeline import PraxisPipeline

    if args.threads:
        torch.set_num_threads(args.threads)
    # Inductor's CPU flex-attention template does not compile in torch 2.14;
    # the eager flex attention runs the same math.
    L._compiled_flex_attention = flex_attention
    L._compiled_flex_attention_dynamic = flex_attention
    pipe = PraxisPipeline(
        checkpoint=args.checkpoint,
        vae_weights=args.vae_weights,
        text_encoder=args.text_encoder,
        device="cpu",
        decoder_attention_backend="triton",
        encoder_attention_backend="triton",
        sampler=SamplerSettings(
            num_steps=2,
            t_shift=1.0,
            cfg_scale=1.0,
            cfg_video_scale=1.0,
            layout="window_joint",
        ),
    )

    # The praxis VAE encode is the fused CUDA path: run the eager Encoder
    # modules in FP32 (the math of FusedEncoder without its FP16 casts).
    def eager_encode(frames):
        with torch.no_grad():
            x = V.patchify(V.Autoencoder._to_unit(frames.cpu()), 2)
            cuts = [0, 1, *range(5, x.shape[2] + 1, 4)]
            caches = V.Caches(V.count_causal_convs(pipe.vae.encoder))
            outs = []
            for a, b in itertools.pairwise(cuts):
                caches.index = 0
                outs.append(pipe.vae.encoder(x[:, :, a:b].float(), caches))
            mu = pipe.vae.conv1(torch.cat(outs, dim=2))[:, :48]
            mean, inv_std = pipe.vae.scale
            z = (mu - mean.view(1, 48, 1, 1, 1)) * inv_std.view(1, 48, 1, 1, 1)
            return V.to_policy_latent(z).to(torch.bfloat16)

    pipe.vae.float()
    pipe.vae.encode = eager_encode
    args.out.mkdir(parents=True, exist_ok=True)
    session = pipe.session(**_session_args(args))
    for step in range(args.steps):
        t0 = time.monotonic()
        result = session.step(bimanual.warmup_obs(step))
        _save(result, step, time.monotonic() - t0, args.out)
    return 0


def run_neuron(args) -> int:
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    from praxis import bimanual
    from praxis.aws_trainium.environment import resolve_platform_target
    from praxis.aws_trainium.pipeline import SamplerSettings, TrainiumPipeline
    from praxis.aws_trainium.runtime import NeuronEngine
    from praxis.aws_trainium.text import CPUTextEncoder

    text = CPUTextEncoder(args.text_encoder)
    engine = NeuronEngine(
        checkpoint=args.checkpoint,
        vae_weights=args.vae_weights,
        cache=args.cache,
        platform_target=resolve_platform_target(args.platform_target),
        text_capacity=64,
        layout=args.layout,
    )
    try:
        pipe = TrainiumPipeline(
            args.checkpoint, None, engine, sampler=SamplerSettings(), text=text
        )
        args.out.mkdir(parents=True, exist_ok=True)
        session = pipe.session(**_session_args(args))
        for step in range(args.steps):
            t0 = time.monotonic()
            result = session.step(bimanual.warmup_obs(step))
            _save(result, step, time.monotonic() - t0, args.out)
    finally:
        engine.close()
    return 0


def relative_l2(a, b) -> float:
    """Return ``|a - b| / |b|`` of two tensors, in FP32."""
    a, b = a.float().flatten(), b.float().flatten()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def command_difference(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """Return the largest position (mm), rotation (degrees) and grip difference of two command lists.

    Example:
        >>> row = {f"robot_command.{s}": {"pose": [0.0] * 3 + [1, 0, 0, 0, 1, 0, 0, 0, 1]}
        ...        for s in ("left", "right")} | {"target_grip.left": 0.5, "target_grip.right": 0.5}
        >>> command_difference([row], [row])
        {'xyz_mm': 0.0, 'rot_deg': 0.0, 'grip': 0.0}
    """
    import numpy as np

    if len(rows_a) != len(rows_b):
        raise ValueError(f"{len(rows_a)} and {len(rows_b)} command rows")
    dx = dr = dg = 0.0
    for a, b in zip(rows_a, rows_b, strict=True):
        for side in ("left", "right"):
            pa = np.asarray(a[f"robot_command.{side}"]["pose"], np.float64)
            pb = np.asarray(b[f"robot_command.{side}"]["pose"], np.float64)
            dx = max(dx, float(np.abs(pa[:3] - pb[:3]).max()) * 1e3)
            ra, rb = pa[3:].reshape(3, 3), pb[3:].reshape(3, 3)
            c = np.clip((np.trace(ra.T @ rb) - 1) / 2, -1, 1)
            dr = max(dr, float(np.degrees(np.arccos(c))))
            dg = max(
                dg,
                abs(float(a[f"target_grip.{side}"]) - float(b[f"target_grip.{side}"])),
            )
    return dict(xyz_mm=round(dx, 3), rot_deg=round(dr, 3), grip=round(dg, 4))


def compare(cpu_dir: Path, neuron_dir: Path, bound: float) -> tuple[list[dict], bool]:
    """Compare the calls of two runs; return the rows and whether all pass."""
    import torch

    rows, passed = [], True
    paths = sorted(cpu_dir.glob("call*.pt"))
    if not paths:
        raise FileNotFoundError(f"no call*.pt in {cpu_dir}")
    for path in paths:
        ref = torch.load(path, weights_only=False)
        got = torch.load(neuron_dir / path.name, weights_only=False)
        ri, gi = ref["inputs"], got["inputs"]
        row = dict(
            call=path.stem,
            depth=ref["depth"],
            actions_rel_l2=round(
                relative_l2(got["pred_action_norm"], ref["pred_action_norm"]), 4
            ),
            anchor_rel_l2=round(relative_l2(gi["anchor"], ri["anchor"]), 4),
            text_equal=bool(torch.equal(gi["text_embedding"], ri["text_embedding"])),
            proprio_equal=bool(torch.equal(gi["proprio_all"], ri["proprio_all"])),
            commands=command_difference(got["commands"], ref["commands"]),
        )
        if ri["cleans"]:
            row["cleans_rel_l2"] = round(
                relative_l2(torch.cat(gi["cleans"], 2), torch.cat(ri["cleans"], 2)), 4
            )
        row["ok"] = (
            got["depth"] == ref["depth"]
            and row["actions_rel_l2"] <= bound
            and row["text_equal"]
            and row["proprio_equal"]
        )
        passed = passed and row["ok"]
        rows.append(row)
    return rows, passed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("cpu", "neuron"):
        p = sub.add_parser(name)
        p.add_argument("out", type=Path)
        p.add_argument(
            "--checkpoint", type=Path, default=Path("checkpoints/praxis-1-yam")
        )
        p.add_argument(
            "--vae-weights", type=Path, default=Path("weights/Wan2.2_VAE.pth")
        )
        p.add_argument("--text-encoder", type=Path, default=Path("weights/Qwen3.5-2B"))
        p.add_argument("--steps", type=int, default=3)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--prompt", default=PROMPT)
        if name == "cpu":
            p.add_argument(
                "--threads", type=int, default=0, help="CPU threads (0: torch default)"
            )
        else:
            p.add_argument("--cache", type=Path, default=Path("outputs/neuron_cache"))
            p.add_argument("--platform-target", default="auto")
            p.add_argument(
                "--layout", default="shared", choices=("shared", "per_depth")
            )
    p = sub.add_parser("compare")
    p.add_argument("cpu_dir", type=Path)
    p.add_argument("neuron_dir", type=Path)
    p.add_argument("--bound", type=float, default=BOUND)
    args = ap.parse_args(argv)
    if args.step == "cpu":
        return run_cpu(args)
    if args.step == "neuron":
        return run_neuron(args)
    rows, passed = compare(args.cpu_dir, args.neuron_dir, args.bound)
    for row in rows:
        print(json.dumps(row))
    print(json.dumps(dict(passed=passed, bound=args.bound, calls=len(rows))))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
