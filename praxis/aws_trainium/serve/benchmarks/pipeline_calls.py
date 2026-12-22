"""Time the calls of the Trainium pipeline without the server.

The pipeline is built from a serve config, as the server builds it
(:func:`praxis.aws_trainium.serve.server.build_factory`): the ``model``,
``neuron`` and ``sampler`` blocks, with the ``--set key=value`` overrides of
``python -m praxis.aws_trainium.serve``. ``neuron.tp_degree`` is set before the
model modules import, as the server's entry point does. The sessions take
``max_context_chunks``, ``control_mode``, ``exec_horizon`` and
``skip_video_decoder`` from the ``session`` block.

The script opens ``--sessions`` sessions on the observations
``praxis.bimanual.warmup_obs(0 .. calls - 1)`` (depths 0, 1, 1, ... with
``max_context_chunks`` 1) and prints one JSON line per call: the depth, the
wall time of ``session.step`` (``call_ms``) and the engine times of the call
(``sample_ms``, ``encode_ms``; with ``PRAXIS_TRN_PHASE_TIMING=1`` also the
sampler phases). The first session compiles on a cold cache; read the later
sessions.

With ``--save DIR`` each call's normalized actions and commands go to
``DIR/s<session>_call<call>.pt``, so two runs (for example the two layouts)
can be compared bit for bit.

Usage::

    python -m praxis.aws_trainium.serve.benchmarks.pipeline_calls \\
        --config praxis/aws_trainium/configs/serve_yam_mxfp8.yaml
    python -m praxis.aws_trainium.serve.benchmarks.pipeline_calls \\
        --config praxis/aws_trainium/configs/serve_yam_trn2.yaml --set neuron.cache=/data/neuron_cache
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from praxis.aws_trainium.parallelism import configure_tp_degree
from praxis.aws_trainium.serve.config import load_config, neuron_settings

PROMPT = "Pick up the pen from the center of the table, then place the pen in the bag"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--config",
        default="praxis/aws_trainium/configs/serve_yam.yaml",
        help="serve config (YAML)",
    )
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        help="override, e.g. neuron.layout=per_depth",
    )
    ap.add_argument("--sessions", type=int, default=2)
    ap.add_argument("--calls", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument(
        "--save", type=Path, help="save the actions and commands of each call here"
    )
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    # Before the model modules import: they read the degree at import.
    configure_tp_degree(neuron_settings(cfg)["tp_degree"])
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    from praxis import bimanual
    from praxis.aws_trainium.serve.server import build_factory

    t0 = time.monotonic()
    pipe = build_factory(cfg).pipe
    print(json.dumps(dict(engine_ready_s=round(time.monotonic() - t0, 1))), flush=True)
    session_cfg = cfg.get("session") or {}
    if args.save is not None:
        args.save.mkdir(parents=True, exist_ok=True)
    try:
        for s in range(args.sessions):
            session = pipe.session(
                prompt=args.prompt,
                seed=args.seed,
                max_context_chunks=int(session_cfg.get("max_context_chunks", 1)),
                control_mode=session_cfg.get("control_mode", "none"),
                exec_horizon=session_cfg.get("exec_horizon", 24),
                skip_last_video=bool(session_cfg.get("skip_video_decoder", True)),
            )
            for call in range(args.calls):
                obs = bimanual.warmup_obs(call)
                t1 = time.monotonic()
                result = session.step(obs)
                call_ms = (time.monotonic() - t1) * 1e3
                times = {k: round(v, 1) for k, v in pipe.engine.timings.items()}
                print(
                    json.dumps(
                        dict(
                            session=s,
                            call=call,
                            depth=result.depth,
                            call_ms=round(call_ms, 1),
                            **times,
                        )
                    ),
                    flush=True,
                )
                if args.save is not None:
                    torch.save(
                        dict(
                            depth=result.depth,
                            pred_action_norm=result.pred_action_norm.detach().cpu(),
                            commands=result.commands,
                        ),
                        args.save / f"s{s}_call{call:02d}.pt",
                    )
    finally:
        pipe.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
