"""Start the praxis policy server on a Trainium host.

Usage:
    python -m praxis.aws_trainium.serve --config praxis/aws_trainium/configs/serve_yam.yaml \\
        [--host 127.0.0.1] [--port 8000]

The config holds the model paths, the Neuron settings and the default value of
each session parameter. ``--set key=value`` replaces any value, for example
``--set neuron.cache=/data/neuron_cache``. ``--set neuron.tp_degree=4``
(or ``--tp-degree 4``) serves on one trn2.3xlarge (4 LNC2 cores). A Positronic client connects to
``ws://<host>:<port>/api/v1/session``.

The server binds the loopback interface by default and has no authentication
of its own. A robot on another machine reaches it through an SSH tunnel.
"""

from __future__ import annotations

import argparse
import atexit
import logging

from praxis.aws_trainium.parallelism import configure_tp_degree
from praxis.aws_trainium.serve.config import load_config, neuron_settings

# CLI flag -> config key. A flag that is not set keeps the config value.
FLAGS: dict[str, tuple[str, type]] = {
    "checkpoint": ("model.checkpoint", str),
    "exec_horizon": ("session.exec_horizon", int),
    "control_mode": ("session.control_mode", str),
    "context_mode": ("session.context_mode", str),
    "max_context_chunks": ("session.max_context_chunks", int),
    "prompt": ("session.prompt", str),
    "schedule": ("session.schedule", str),
    "neuron_cache": ("neuron.cache", str),
    "platform_target": ("neuron.platform_target", str),
    "tp_degree": ("neuron.tp_degree", int),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="serve config (YAML)")
    ap.add_argument(
        "--set", action="append", default=[], help="override, e.g. session.prompt=..."
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    for name, (key, kind) in FLAGS.items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=kind, help=f"sets {key}")
    args = ap.parse_args()
    # force: an imported package can install a root handler before this line.
    logging.basicConfig(level=logging.INFO, force=True)
    cfg = load_config(args.config, args.set)
    for name, (key, _kind) in FLAGS.items():
        value = getattr(args, name)
        if value is not None:
            section, field = key.split(".")
            cfg.setdefault(section, {})[field] = value
    # Before the server imports the model modules: they read the degree at import.
    configure_tp_degree(neuron_settings(cfg)["tp_degree"])
    from praxis.aws_trainium.serve.server import build_server, serve

    server = build_server(cfg)
    atexit.register(server.close)
    serve(server.app, args.host, args.port)


if __name__ == "__main__":
    main()
