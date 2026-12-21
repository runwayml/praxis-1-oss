"""Draw the timeline of one prediction of a traced ``periodic_chunked`` session.

The input is the ``client.jsonl`` of ``client.py --trace`` against a server
started with ``PRAXIS_TRN_TRACE=1`` (spans of the host and of the worker
operations) or ``PRAXIS_TRN_PHASE_TIMING=1`` (also the phases inside the
worker operations: VAE groups, trunk passes, expert steps). All the times are
``time.monotonic()`` of one host (:mod:`praxis.aws_trainium.trace`).

The chart has one row per lane:

- ``robot``: the execution of the previous chunk, from the answer of the
  previous prediction to the send of the prediction sample (the pose of the
  end of the chunk), the stall until the answer, then the next chunk.
- ``client``: the encode of each request and its round trip.
- ``infer``: the inference thread of the host, as host compute and host wait.
- ``neuron``: the rank 0 worker (the device side), as the passes of ``NEURON``.

The spans of a lane nest (a call holds its prepare, a prepare its waits). The
``infer`` and ``neuron`` rows show, at each instant, the phase of the
innermost span (:func:`flatten`). The ``server`` spans (the event loop, under
1 ms each) are not drawn.

The vertical lines are the samples of the client, one per 15 Hz tick. The
top panel shows the whole chunk cycle, the bottom panel the last ticks
before the prediction and the stall. The time axis is in ms from the send of
the prediction sample.

Usage (matplotlib is not a dependency of praxis)::

    uv run --with matplotlib python -m praxis.aws_trainium.serve.benchmarks.timeline \\
        outputs/bench/trace/client.jsonl --out outputs/bench/trace/timeline.png
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

#: The fill and the legend label of each kind of slice. Slots 1, 2 and 4 of the
#: validated categorical palette for the three models of the Neuron devices.
CATEGORIES = {
    "vae": ("#257de0", "VAE Encoder"),
    "trunk": ("#f47230", "Video Backbone"),
    "expert": ("#8e5bd8", "Action Expert"),
    "wait": ("#e3e3e3", "Host wait"),
    "host": ("#5c5c5c", "Host compute"),
    "exec": ("#2ca25f", "Robot execution"),
    "stall": ("#dc3c3d", "Robot stall"),
}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
LANES = ("robot", "client", "server", "infer", "neuron")
#: The lanes that the chart draws, and their titles.
ROWS = {
    "robot": "Robot",
    "client": "Robot-side client",
    "infer": "Inference server",
    "neuron": "Trainium devices",
}
ROW_H = 0.8

#: The slices of the ``neuron`` row: category, label, short label. The fill
#: tells the model, so the VAE and the rest of an op carry no label.
NEURON: dict[str, tuple[str, str, str]] = {
    "vae": ("vae", "", ""),
    "host": ("host", "", ""),
    "E0": ("trunk", "Enc. (step 0)", "E0"),
    "D0": ("trunk", "Dec. (step 0)", "D0"),
    "E1": ("trunk", "Enc. (step 1)", "E1"),
    "trunk": ("trunk", "", ""),
    "kv": ("expert", "Cross K/V", "K/V"),
    "A0": ("expert", "Step 0", "A0"),
    "A1": ("expert", "Step 1", "A1"),
    "act": ("expert", "", ""),
}


def phase_of(lane: str, chain: list[str]) -> str:
    """Return the slice of an instant from its spans, outermost first.

    The ``neuron`` row keeps the passes of :data:`NEURON`. The host rows keep
    two kinds, ``host`` (compute) and ``wait``, so that the work and the waits
    of the host merge into contiguous slices.
    """
    inner = chain[-1]
    if lane == "neuron":
        op = chain[0]
        if inner in ("E0", "D0", "E1", "A0", "A1"):
            return inner
        if inner in ("receive", "unpack", "noise"):
            return "host"  # the worker's CPU: the request and the seeded noise
        if inner == "expert_kv":
            return "kv"
        if inner in ("expert_steps", "finish"):
            return "act"
        if op == "encode" or op.startswith("stream_") or inner.startswith("vae"):
            return "vae"
        return "trunk"  # the rest of a plan or a sample op
    if lane == "client":
        return "wait" if inner == "round trip" else "host"
    if "window latent" in chain or inner.startswith(("wait ", "call ")):
        return "wait"
    return "host"


def category(name: str, lane: str = "") -> str:
    """Return the category of a span name on its lane."""
    n = name.removeprefix("call ").removeprefix("submit ")
    if name.startswith("wait ") or name in ("queue", "round trip"):
        return "wait"
    if n.startswith(("vae", "encode", "stream_", "anchor encode", "window ")):
        return "vae"
    # A worker ``sample`` runs the trunk and the expert, the trunk first.
    sample_op = n == "sample" and (lane == "neuron" or name != n)
    if n in ("E0", "D0", "E1", "trunk", "plan") or sample_op:
        return "trunk"
    if n in ("expert_kv", "expert_steps", "finish", "A0", "A1"):
        return "expert"
    return "host"


@dataclass
class Span:
    name: str
    lane: str
    t0: float
    t1: float
    level: int = 0


def load(path: Path) -> list[dict]:
    lines = []
    for raw in path.read_text().splitlines():
        raw = raw.strip()
        if raw.startswith("{"):
            line = json.loads(raw)
            if str(line.get("schedule", "")).startswith("periodic_chunked"):
                lines.append(line)
    return lines


def pick(lines: list[dict], session: int | None, sample: int | None):
    """Return the session lines, the prediction line and the previous prediction."""
    sessions = sorted({ln["session"] for ln in lines})
    if not sessions:
        raise SystemExit("no periodic_chunked line in the input")
    s = sessions[-1] if session is None else session
    mine = [ln for ln in lines if ln["session"] == s]
    preds = [ln for ln in mine if ln.get("rows")]
    if sample is None:
        # The second hit of the session: its previous chunk is a whole one.
        hits = [ln for ln in preds if ln.get("rtc_plan") == "hit"]
        target = hits[1] if len(hits) > 1 else (hits or preds)[-1]
    else:
        target = next(ln for ln in preds if ln["sample"] == sample)
    before = [ln for ln in preds if ln["sample"] < target["sample"]]
    return mine, target, (before[-1] if before else None)


def spans_of(lines: list[dict]) -> list[Span]:
    """Return the client spans of each line and the server spans they carry."""
    out = []
    for ln in lines:
        if ln.get("t_serialize") is not None:
            out.append(Span("serialize", "client", ln["t_serialize"], ln["t_send"]))
        out.append(Span("round trip", "client", ln["t_send"], ln["t_recv"]))
        for e in ln.get("events") or []:
            if e["l"] in LANES:
                out.append(Span(e["n"], e["l"], e["t0"], e["t1"]))
    return out


def stack(spans: list[Span]) -> int:
    """Set the level of each span of one lane (nested spans go one level down)."""
    open_: list[Span] = []
    depth = 0
    for sp in sorted(spans, key=lambda x: (x.t0, -x.t1)):
        open_ = [o for o in open_ if o.t1 > sp.t0 + 1e-7]
        sp.level = len(open_)
        open_.append(sp)
        depth = max(depth, sp.level + 1)
    return depth


def flatten(spans: list[Span], lane: str) -> list[Span]:
    """Return one row of phases: at each instant the phase of the innermost span.

    Adjacent pieces of the same phase merge. Instants that no span covers
    stay empty.
    """
    if not spans:
        return []
    stack(spans)
    cuts = sorted({t for sp in spans for t in (sp.t0, sp.t1)})
    out: list[Span] = []
    for a, b in itertools.pairwise(cuts):
        m = (a + b) / 2
        cover = sorted(
            (sp for sp in spans if sp.t0 <= m < sp.t1), key=lambda x: x.level
        )
        if not cover:
            continue
        name = phase_of(lane, [sp.name for sp in cover])
        if out and out[-1].name == name and abs(out[-1].t1 - a) < 1e-7:
            out[-1].t1 = b
        else:
            out.append(Span(name, lane, a, b))
    return out


def _color(sp: Span) -> str:
    if sp.lane == "robot":
        return CATEGORIES["stall" if sp.name == "stall" else "exec"][0]
    if sp.lane == "neuron":
        return CATEGORIES[NEURON[sp.name][0]][0]
    return CATEGORIES[sp.name][0]


def _duration(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds >= 1 else f"{seconds * 1e3:.0f} ms"


def _label(sp: Span, width_px: float) -> str:
    """Return the text of a slice that fits ``width_px``; robot and Neuron slices only."""
    if sp.lane == "robot":
        name = "Stall" if sp.name == "stall" else "Execution"
        texts = [f"{name} ({_duration(sp.t1 - sp.t0)})", name] if sp.level else [name]
    elif sp.lane == "neuron":
        texts = [t for t in NEURON[sp.name][1:] if t]
    else:
        return ""
    for text in texts:
        if len(text) * 5.2 + 6 < width_px:
            return text
    return ""


def _arrow(ax, a: float, b: float, text: str) -> None:
    """Draw a double arrow from ``a`` to ``b`` ms above the robot row, with ``text``."""
    ax.annotate(
        "",
        xy=(b, -0.3),
        xytext=(a, -0.3),
        arrowprops=dict(arrowstyle="<->", color=INK2, lw=1, shrinkA=0, shrinkB=0),
        annotation_clip=False,
    )
    ax.text(
        (a + b) / 2, -0.45, text, ha="center", va="bottom", fontsize=7.5, color=INK2
    )


def draw(lines: list[dict], target: dict, prev: dict | None, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    zero = target["t_send"]
    exec_start = prev["t_recv"] if prev else target["t_send"] - 1.6
    nxt = [ln for ln in lines if ln.get("rows") and ln["sample"] > target["sample"]]
    exec_end = nxt[0]["t_send"] if nxt else None
    spans = [sp for sp in spans_of(lines) if sp.t1 >= exec_start - 0.2]
    # The level of a robot slice is 1 when its duration is known.
    robot = [
        Span("execution", "robot", exec_start, target["t_send"], level=int(bool(prev))),
        Span("stall", "robot", target["t_send"], target["t_recv"], level=1),
        Span(
            "execution",
            "robot",
            target["t_recv"],
            exec_end or target["t_recv"] + 1.6,
            level=int(exec_end is not None),
        ),
    ]
    if prev is not None:
        # The stall of the previous prediction, at the left edge of the chart.
        robot.append(Span("stall", "robot", prev["t_send"], prev["t_recv"], level=1))

    # One row per lane: the robot slices, then the slices of each other lane.
    flat = robot
    for lane in ("client", "infer", "neuron"):
        flat += flatten([sp for sp in spans if sp.lane == lane], lane)
    rows = {lane: i * 1.4 for i, lane in enumerate(ROWS)}
    y = 1.4 * len(ROWS)
    ticks = sorted((ln["t_send"] - zero) * 1e3 for ln in lines)
    last_tick = max((t for t in ticks if t < -1e-3), default=None)

    stall_ms = (target["t_recv"] - zero) * 1e3
    windows = [
        ((exec_start - zero) * 1e3 - 60, stall_ms + 250),
        (-4 * 1e3 / 15, stall_ms + 40),
    ]
    width_in = 16
    fig, axes = plt.subplots(2, 1, figsize=(width_in, 3.4 + 0.45 * y * 2), dpi=150)
    for k, (ax, (x0, x1)) in enumerate(zip(axes, windows, strict=True)):
        span_ms = x1 - x0
        px_per_ms = width_in * 150 * 0.9 / span_ms
        for t in ticks:
            if x0 <= t <= x1:
                ax.axvline(t, color=GRID, lw=0.8, zorder=0)
        for sp in flat:
            a, b = (sp.t0 - zero) * 1e3, (sp.t1 - zero) * 1e3
            if b < x0 or a > x1:
                continue
            yy = rows[sp.lane]
            color = _color(sp)
            ax.broken_barh(
                [(a, max(b - a, span_ms * 0.0008))],
                (yy, ROW_H),
                facecolors=color,
                edgecolors="white",
                linewidth=0.6,
                zorder=2,
            )
            lo, hi = max(a, x0), min(b, x1)
            text = _label(sp, (hi - lo) * px_per_ms)
            if text:
                ax.text(
                    (lo + hi) / 2,
                    yy + ROW_H / 2,
                    text,
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=INK if color == CATEGORIES["wait"][0] else "white",
                    clip_on=True,
                    zorder=3,
                )
        top = -0.4
        if k == 0 and prev is not None:
            # The previous chunk: one action per 15 Hz tick, up to the prediction.
            top = -1.0
            _arrow(
                ax,
                (exec_start - zero) * 1e3,
                0,
                f"{prev['rows']} robot action execution ticks",
            )
        if k == 1 and last_tick is not None and last_tick > x0:
            # The robot runs the last action of the chunk from the last tick
            # to the send of the end-of-execution pose.
            top = -1.0
            _arrow(
                ax, last_tick, 0, f"Execution of the last action ({-last_tick:.0f} ms)"
            )
        ax.set_xlim(x0, x1)
        ax.set_ylim(y, top)
        ax.set_yticks([c + ROW_H / 2 for c in rows.values()], list(ROWS.values()))
        ax.tick_params(axis="y", length=0, labelcolor=INK2)
        ax.tick_params(axis="x", colors=INK2, labelsize=8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_xlabel("ms from the send of the end-of-execution pose", color=INK2)
    axes[1].set_title(
        "Zoom on the last ticks of the previous execution and the stall",
        color=INK2,
        fontsize=9,
    )
    fig.suptitle(
        "Robot streaming pipeline (15 Hz control frequency) on Trainium "
        "(trn3.48xlarge) (model parallelism degree = 8)",
        color=INK,
        fontsize=12,
    )
    handles = [Patch(color=c, label=label) for c, label in CATEGORIES.values()]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("jsonl", type=Path, help="client.jsonl of client.py --trace")
    ap.add_argument(
        "--out", type=Path, default=None, help="PNG (default: next to the input)"
    )
    ap.add_argument("--session", type=int, default=None, help="default: the last one")
    ap.add_argument(
        "--sample", type=int, default=None, help="the prediction (default: the 2nd hit)"
    )
    args = ap.parse_args(argv)
    lines = load(args.jsonl)
    mine, target, prev = pick(lines, args.session, args.sample)
    if not any(ln.get("events") for ln in mine):
        raise SystemExit(
            "the lines hold no events: run the server with PRAXIS_TRN_TRACE=1 "
            "and the client with --trace"
        )
    out = args.out or args.jsonl.with_name(
        f"timeline_s{target['session']}_{target['sample']}.png"
    )
    draw(mine, target, prev, out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
