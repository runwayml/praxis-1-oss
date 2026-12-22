"""Measure the end-to-end latency of a running praxis policy server.

This client times what a robot sees: the request, the network and the
server. To time the model alone on a local GPU, with no server, use
``scripts/benchmark_inference.py``.

Usage:
    python -m praxis.serve.latency --url ws://localhost:8000/api/v1/session
    python -m praxis.serve.latency \\
        --url wss://<workspace>--praxis-serve-policyserver-web.modal.run/api/v1/session \\
        --headers-file ~/.config/praxis/modal_headers.json --out outputs/latency.jsonl

The client serves every rig of the server: the single-arm DROID rig, the
bimanual YAM rig and the so101 rig. It reads the rig from the handshake
(``embodiment``); ``--embodiment`` overrides it. The views of the request are the
image arrays of the rig's synthetic observation.

Two schedules, chosen by the ``schedule`` of the query (``--schedule``):

* ``chunked`` (the default): the calls of a Positronic client on the chunk
  grid, one after the other with no robot time between them. Each session
  sends a first observation with one frame, then observations with the frame
  stack of the handshake (``local_stack``).
* ``rtc`` and ``periodic_chunked``: the periodic flow on protocol v2, paced
  like the robot. The client sends one sample every 1/``sample_fps`` s, each
  with the current frames and state only, and reads the answers in order. Most
  answers are None; every ``rtc_stride`` rows the server predicts. Between the
  predictions the server runs the overlap precompute (the window encode and the
  trunk passes, ``praxis/serve/precompute.py``). ``--precompute off`` turns it
  off, so two runs measure what it saves. ``--calls`` is then the number of
  predictions of a session.

Each view is scaled down to fit the ``restrict_image_size`` of the handshake and
goes as JPEG frames of quality 90. The frames are synthetic (a seeded noise
pattern): a full request of 2 x 25 frames at 416x234 is about 1.2 MB, in the range
of the recorded client requests (see "Request size on Modal" in
``praxis/serve/README.md``).

Each call gives these times, in milliseconds:

* ``encode_ms``: the JPEG encode and the msgpack pack of the request. The
  synthetic frames are made before this timer starts.
* ``round_trip_ms``: from the send of the request to the decoded answer.
* ``deserialize_ms``: the request decode of the server, with
  ``jpeg_decode_ms`` in it (from the ``server_timing`` block of the answer).
* ``policy_ms``: the server time around the policy call: the wait for its
  worker thread, the canvas and the VAE encode, the text encode of a new
  prompt, the sampler and the command decode. It is wall time, not GPU time.
* ``other_ms``: ``round_trip_ms - deserialize_ms - policy_ms``: the network,
  the answer encode and decode, and the work outside the server timers.

A periodic session adds, for each sample (a prediction or a None answer):

* ``queued_ms``: the wait of the call for the inference thread (the ``timing``
  block of protocol v2). The server answers the calls of a session one after
  the other, so a sample sent during a prediction waits for it before its
  request is read: that wait is in ``other_ms`` of the sample, not in
  ``queued_ms``.
* ``late_ms``: how late the client started the sample against its grid.
* ``rtc_plan``: of a prediction, whether the trunk passes ran ahead of the call
  (``hit``), in the call (``late``, ``miss``, ``stale``) or not at all
  (``none``), and ``rtc_plan_gpu_ms``, the device time of a plan made ahead.
  The round trip of a prediction is from the send of its sample to its answer.
  The summary counts the ``rtc_plan`` values.

The connection and the handshake are not timed. A refused session or a
failed call stops the run: the client still writes the records so far to
``--out`` and prints their summary, then exits with the error. The first ``--warmup-calls``
calls of the run are not counted; the default is the first session, so the
compile of each context depth stays out of the numbers. The summary gives the median (p50), the
p90 and the max of each time, for the first call of each session and for
the later calls. With the observed context of the serve config these give
21 and 24 command rows.
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import threading
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from urllib.parse import parse_qsl, urlencode

import numpy as np
from PIL import Image
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect
from websockets.sync.connection import Connection

from praxis.serve import periodic, wire
from praxis.serve.policy import RIG_WIRES, warmup_obs

STAGES: tuple[str, ...] = (
    "encode_ms",
    "round_trip_ms",
    "deserialize_ms",
    "jpeg_decode_ms",
    "policy_ms",
    "other_ms",
    "queued_ms",
    "late_ms",
    "rtc_plan_gpu_ms",
)
PROMPT = "Put the red block in the bowl."
DEFAULT_RIG = "single_arm"
PERIODIC_SCHEDULES: tuple[str, ...] = ("rtc", "periodic_chunked")
SCHEDULES: tuple[str, ...] = ("chunked", *PERIODIC_SCHEDULES)
# The keys of ``server_timing`` that a periodic answer adds to the record.
RTC_KEYS: tuple[str, ...] = (
    "rtc_plan",
    "rtc_plan_gpu_ms",
    "rtc_memo_hits",
    "rtc_delay_ms",
    "rtc_prefix_rows",
)


def summarize(values: Iterable[float]) -> dict[str, float | int]:
    """Return the count, the median, the p90 and the max of ``values``."""
    x = np.asarray(list(values), dtype=np.float64)
    if x.size == 0:
        return {"n": 0}
    return {
        "n": int(x.size),
        "p50": float(np.percentile(x, 50)),
        "p90": float(np.percentile(x, 90)),
        "max": float(x.max()),
    }


def summarize_calls(calls: Sequence[dict]) -> dict[str, dict[str, dict]]:
    """Summarize each stage of the counted calls, per group.

    The groups are the first call of each session (``first``) and the later
    calls (``later``). A periodic session also gives the answers to the samples
    that did not predict (``samples``): a ``call`` record has ``kind`` ``call``
    (or none), a ``sample`` record has ``kind`` ``sample``.
    """
    counted = [c for c in calls if not (c["warmup"] or "error" in c)]
    predictions = [c for c in counted if c.get("kind", "call") == "call"]
    groups = {
        "first": [c for c in predictions if c["call"] == 0],
        "later": [c for c in predictions if c["call"] > 0],
    }
    samples = [c for c in counted if c.get("kind") == "sample"]
    if samples:
        groups["samples"] = samples
    return {
        name: {s: summarize(c[s] for c in group if s in c) for s in STAGES}
        for name, group in groups.items()
    }


def plan_counts(calls: Sequence[dict]) -> dict[str, int]:
    """Count the ``rtc_plan`` value of each counted prediction of a periodic run.

    ``hit`` is a prediction whose trunk passes ran ahead of the call (the
    overlap precompute worked); ``late``, ``miss``, ``stale`` and ``none`` ran
    them in the call.
    """
    return dict(
        Counter(
            c["rtc_plan"]
            for c in calls
            if not (c["warmup"] or "error" in c)
            and c.get("kind", "call") == "call"
            and "rtc_plan" in c
        )
    )


def rig_of(meta: dict, embodiment: str | None = None) -> str:
    """Return the rig of the session: ``embodiment``, else the one of the handshake.

    The handshake holds the wire name of the rig (``franka_ee``, ``yam_ee2``,
    ``so101_joints``). A server that declares none is the single-arm rig.
    """
    if embodiment is not None:
        if embodiment not in RIG_WIRES:
            raise ValueError(f"unknown embodiment {embodiment!r}: {sorted(RIG_WIRES)}")
        return embodiment
    for rig, wire_of_rig in RIG_WIRES.items():
        if wire_of_rig.embodiment == meta.get("embodiment"):
            return rig
    return DEFAULT_RIG


def image_keys(obs: dict) -> list[str]:
    """Return the keys of the views of ``obs``: the uint8 arrays of frames (T, H, W, 3)."""
    return [
        k
        for k, v in obs.items()
        if isinstance(v, np.ndarray) and v.dtype == np.uint8 and v.ndim == 4
    ]


def periodic_fps(meta: dict) -> float:
    """Return the sample rate that the handshake declares (the ``periodic`` entry)."""
    for entry in meta.get("local_stack", {}).get("seq", []):
        if entry.get("name") == "periodic":
            return float(entry["args"]["fps"])
    raise ServerError(
        "the handshake has no periodic recipe: this is not a periodic session "
        f"(schedule {', '.join(PERIODIC_SCHEDULES)})"
    )


def stack_layout(meta: dict) -> tuple[int, int, int]:
    """Return the frames of a full stack and the image width and height of the handshake."""
    frames, width, height = 1, 0, 0
    for entry in meta["local_stack"]["seq"]:
        args = entry.get("args", {})
        if entry["name"] == "temporal_stack":
            frames = len(args["offsets_sec"])
        elif entry["name"] == "restrict_image_size":
            width, height = int(args["width"]), int(args["height"])
    return frames, width, height


def _jpeg(
    frames: np.ndarray, width: int, height: int, quality: int, ndim: int = 4
) -> dict:
    bufs = []
    for frame in frames:
        im = Image.fromarray(frame)
        # restrict_image_size bounds the view: scale down, keep the aspect.
        scale = min(1.0, width / im.width, height / im.height) if width else 1.0
        if scale < 1.0:
            size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
            im = im.resize(size, Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        bufs.append(buf.getvalue())
    return {b"__jpeg__": True, b"frames": bufs, b"ndim": ndim}


def raw_observation(
    step: int, frames: int, prompt: str | None = None, embodiment: str = DEFAULT_RIG
) -> dict:
    """Return the synthetic observation of call ``step``: ``frames`` frames per view.

    The observation is the one of the rig ``embodiment`` (its views and state
    keys). The task is ``prompt`` (the prompt of the session), else :data:`PROMPT`.
    """
    obs = warmup_obs(step, stack=frames, embodiment=embodiment)
    rng = np.random.default_rng(step)
    for key in image_keys(obs):
        noisy = obs[key] + rng.normal(0.0, 12.0, obs[key].shape)
        obs[key] = np.clip(noisy, 0, 255).astype(np.uint8)
    obs["task"] = prompt or PROMPT
    return obs


def encode_images(
    obs: dict, width: int, height: int, quality: int = 90, ndim: int = 4
) -> dict:
    """Return ``obs`` with each view as JPEG frames within ``width`` x ``height``.

    ``ndim`` 3 is one frame per view (a periodic sample), 4 a stack.
    """
    views = set(image_keys(obs))
    return {
        k: _jpeg(v, width, height, quality, ndim) if k in views else v
        for k, v in obs.items()
    }


def sample_observation(
    index: int, prompt: str | None = None, embodiment: str = DEFAULT_RIG
) -> dict:
    """Return the synthetic observation of periodic sample ``index``: the current frame only.

    The views keep a leading frame axis of 1 (:func:`encode_images` with ``ndim``
    3 sends them as one frame); the state keys are the current values.
    """
    obs = raw_observation(index, 1, prompt, embodiment)
    views = set(image_keys(obs))
    return {
        k: v[-1] if isinstance(v, np.ndarray) and k not in views else v
        for k, v in obs.items()
    }


class ServerError(RuntimeError):
    """The server refused the session or answered a call with an error."""


def _recv(ws: Connection, timeout: float) -> dict:
    return wire.deserialise(ws.recv(timeout=timeout))


def timing_record(round_trip_ms: float, timing: dict | None) -> dict[str, float]:
    """Return the server times of one answer and the rest of its round trip.

    Other servers can send a part of the ``server_timing`` block (for example
    no ``jpeg_decode_ms``). The missing keys stay out of the record, and the
    summary skips them.
    """
    rec = {
        key: float(timing[key])
        for key in ("deserialize_ms", "jpeg_decode_ms", "policy_ms")
        if timing and timing.get(key) is not None
    }
    if "deserialize_ms" in rec and "policy_ms" in rec:
        rec["other_ms"] = round_trip_ms - rec["deserialize_ms"] - rec["policy_ms"]
    return rec


def run_session(
    url: str,
    headers: dict[str, str],
    calls: int,
    timeout: float = 300.0,
    embodiment: str | None = None,
) -> tuple[dict, list[dict]]:
    """Run one session of ``calls`` calls. Return the handshake meta and the call records.

    A refused session, a failed call or a lost connection ends the session.
    Its record holds the call index and the ``error``, and the records before
    it are kept. Other errors (a bug of the client) propagate.
    """
    meta: dict = {}
    records: list[dict] = []
    k = 0
    try:
        with connect(
            url,
            additional_headers=headers,
            open_timeout=timeout,
            max_size=None,
            compression=None,
        ) as ws:
            while True:
                status = _recv(ws, timeout)
                if status.get("status") == "error":
                    raise ServerError(f"the server refused the session: {status}")
                if status.get("status") == "ready":
                    meta = status["meta"]
                    break
            stack, width, height = stack_layout(meta)
            rig = rig_of(meta, embodiment)
            for k in range(calls):
                obs = raw_observation(
                    k, 1 if k == 0 else stack, meta.get("prompt"), rig
                )
                t0 = time.monotonic()
                data = wire.serialise(encode_images(obs, width, height))
                t1 = time.monotonic()
                ws.send(data)
                answer = _recv(ws, timeout)
                t2 = time.monotonic()
                if "result" not in answer:
                    raise ServerError(f"call {k} failed: {answer}")
                rec: dict = {
                    "kind": "call",
                    "call": k,
                    "rows": len(answer["result"]),
                    "request_bytes": len(data),
                    "effective_prompt": answer.get("effective_prompt"),
                    "encode_ms": (t1 - t0) * 1e3,
                    "round_trip_ms": (t2 - t1) * 1e3,
                }
                timing = answer.get("server_timing")
                rec.update(timing_record(rec["round_trip_ms"], timing))
                records.append(rec)
    except (ServerError, WebSocketException, OSError) as exc:
        records.append({"call": k, "error": f"{type(exc).__name__}: {exc}"})
    return meta, records


def _handshake(ws: Connection, timeout: float) -> dict:
    """Read the messages of the server until its ready message. Return it."""
    while True:
        status = _recv(ws, timeout)
        if status.get("status") == "error":
            raise ServerError(f"the server refused the session: {status}")
        if status.get("status") == "ready":
            return status


def run_periodic_session(
    url: str,
    headers: dict[str, str],
    predictions: int,
    timeout: float = 300.0,
    embodiment: str | None = None,
) -> tuple[dict, list[dict]]:
    """Run one periodic session until ``predictions`` predictions are answered.

    The client paces its samples as the robot does, one every 1/``sample_fps``
    s of the handshake, with at most ``max_in_flight`` calls in flight. A tick
    that finds no free slot is skipped, as a robot client skips it. The answers
    come in the order of the requests. Each call reports the round trip of the
    earlier ones (``call_timings``), as Positronic's client does.

    Return the handshake meta and one record per answer: a ``call`` record for a
    prediction (``call`` is its index in the session), a ``sample`` record for
    the None answers. A refused session, a failed call or a lost connection ends
    the session; its record holds the ``error``.
    """
    meta: dict = {}
    records: list[dict] = []
    k = 0
    stop = threading.Event()
    sender: threading.Thread | None = None
    try:
        with connect(
            url,
            additional_headers=headers,
            open_timeout=timeout,
            max_size=None,
            compression=None,
        ) as ws:
            ready = _handshake(ws, timeout)
            meta = ready["meta"]
            session_id = ready.get("session_id")
            if ready.get("protocol_version") != 2 or session_id is None:
                raise ServerError(
                    "the server speaks protocol v1: ask for a periodic schedule "
                    f"({', '.join(PERIODIC_SCHEDULES)}) in the query"
                )
            sample_fps = periodic_fps(meta)
            slots = threading.Semaphore(int(ready.get("max_in_flight", 16)))
            _, width, height = stack_layout(meta)
            rig = rig_of(meta, embodiment)
            lock = threading.Lock()
            sent: collections.deque[dict] = collections.deque()
            reports: list[dict] = []
            skipped = [0]

            def send_samples() -> None:
                t0 = time.monotonic()
                i = 0
                while not stop.is_set():
                    due = t0 + i / sample_fps
                    if stop.wait(max(0.0, due - time.monotonic())):
                        return
                    if not slots.acquire(blocking=False):
                        skipped[0] += 1
                        i += 1
                        continue
                    te = time.monotonic()
                    obs = encode_images(
                        sample_observation(i, meta.get("prompt"), rig),
                        width,
                        height,
                        ndim=3,
                    )
                    with lock:
                        obs.update(
                            {
                                periodic.SAMPLE_INDEX: i,
                                periodic.OBS_TIME_NS: round(i / sample_fps * 1e9),
                                periodic.CALL_ID: i,
                                periodic.CALL_TIMINGS: list(reports),
                            }
                        )
                        reports.clear()
                    data = wire.serialise(
                        {"session_id": session_id, "observation": obs}
                    )
                    now = time.monotonic()
                    with lock:
                        sent.append(
                            {
                                "sample": i,
                                "t_send": now,
                                "encode_ms": (now - te) * 1e3,
                                "late_ms": (te - due) * 1e3,
                                "in_flight": len(sent),
                                "request_bytes": len(data),
                            }
                        )
                    ws.send(data)
                    i += 1

            sender = threading.Thread(target=send_samples, daemon=True)
            sender.start()
            answered = 0
            while answered < predictions:
                answer = _recv(ws, timeout)
                t_recv = time.monotonic()
                if "result" not in answer:
                    raise ServerError(f"call {k} failed: {answer}")
                with lock:
                    call = sent.popleft()
                round_trip_ms = (t_recv - call["t_send"]) * 1e3
                with lock:
                    reports.append(
                        {
                            periodic.CALL_ID: call["sample"],
                            periodic.ELAPSED_SEC: round_trip_ms / 1e3,
                        }
                    )
                slots.release()
                rows = answer["result"]
                rec: dict = {
                    "kind": "call" if rows is not None else "sample",
                    "call": answered if rows is not None else None,
                    "sample": call["sample"],
                    "rows": 0 if rows is None else len(rows),
                    "request_bytes": call["request_bytes"],
                    "encode_ms": call["encode_ms"],
                    "late_ms": call["late_ms"],
                    "in_flight": call["in_flight"],
                    "round_trip_ms": round_trip_ms,
                }
                timing = answer.get("server_timing")
                rec.update(timing_record(round_trip_ms, timing))
                rec.update(
                    {key: timing[key] for key in RTC_KEYS if timing and key in timing}
                )
                block = answer.get("timing")
                if block and block.get("queued_ms") is not None:
                    rec["queued_ms"] = float(block["queued_ms"])
                records.append(rec)
                if rows is not None:
                    answered += 1
                    k = answered
            stop.set()
            sender.join(timeout=5)
            # Closing the session lets the server drop its precompute.
            with lock:
                outstanding = len(sent)
            ws.send(wire.serialise({"session_id": session_id, "end_session": True}))
            for _ in range(outstanding + 1):
                if _recv(ws, timeout).get("end_session"):
                    break
            if skipped[0]:
                records.append({"kind": "skipped", "call": None, "skipped": skipped[0]})
    except (ServerError, WebSocketException, OSError) as exc:
        records.append({"call": k, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        stop.set()
    return meta, records


def run(
    url: str,
    headers: dict[str, str],
    sessions: int,
    calls: int,
    warmup_calls: int,
    timeout: float = 300.0,
    embodiment: str | None = None,
    periodic_schedule: bool = False,
) -> tuple[dict, list[dict]]:
    """Run ``sessions`` sessions. Return the first handshake meta and all call records.

    ``calls`` is the calls of a chunked session, or the predictions of a
    periodic one (``periodic_schedule``). The first ``warmup_calls`` calls
    (predictions) of the run are marked ``warmup``; the samples between them
    too. The run stops at the first failed call (a record with an ``error``)
    and returns the records up to it.
    """
    meta: dict = {}
    records: list[dict] = []
    done = 0  # the calls (predictions) of the run so far
    for s in range(sessions):
        if periodic_schedule:
            m, recs = run_periodic_session(url, headers, calls, timeout, embodiment)
        else:
            m, recs = run_session(url, headers, calls, timeout, embodiment)
        meta = meta or m
        for rec in recs:
            rec["session"] = s
            rec["warmup"] = done < warmup_calls
            done += rec.get("kind", "call") == "call" and "error" not in rec
            records.append(rec)
        if records and "error" in records[-1]:
            break
    return meta, records


def format_summary(summary: dict[str, dict[str, dict]]) -> str:
    """Return the summary as a text table, in milliseconds."""
    lines = [f"{'calls':<8}{'stage':<16}{'n':>5}{'p50':>9}{'p90':>9}{'max':>9}"]
    for group, stages in summary.items():
        for stage, s in stages.items():
            if not s.get("n"):
                continue
            lines.append(
                f"{group:<8}{stage:<16}{s['n']:>5}"
                f"{s['p50']:>9.1f}{s['p90']:>9.1f}{s['max']:>9.1f}"
            )
    return "\n".join(lines)


def schedule_of(query: str) -> str:
    """Return the ``schedule`` of a session query (``chunked`` when it sets none)."""
    return dict(parse_qsl(query)).get("schedule", "chunked")


def build_query(query: str, schedule: str | None, precompute: str | None) -> str:
    """Return ``query`` with the ``schedule`` and the ``precompute`` that the flags set."""
    params = dict(parse_qsl(query))
    if schedule is not None:
        params["schedule"] = schedule
    if precompute is not None:
        params["precompute"] = precompute
    return urlencode(params)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--url", required=True, help="ws:// or wss:// session URL")
    ap.add_argument(
        "--query",
        default="sample_seed=0&schedule=chunked",
        help="session parameters, for example 'sample_seed=0&cfg_video_scale=1.0'",
    )
    ap.add_argument(
        "--schedule",
        choices=SCHEDULES,
        help="the schedule of the session: sets schedule= in the query. "
        "rtc and periodic_chunked run the periodic flow",
    )
    ap.add_argument(
        "--precompute",
        choices=("on", "off"),
        help="sets precompute= in the query (periodic sessions only)",
    )
    ap.add_argument(
        "--embodiment",
        choices=sorted(RIG_WIRES),
        help="the rig of the observations (default: the rig of the handshake)",
    )
    ap.add_argument(
        "--headers-file",
        type=Path,
        help="JSON file with the headers, for example the Modal-Key and Modal-Secret",
    )
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument(
        "--calls",
        type=int,
        default=8,
        help="calls per session (predictions, for a periodic schedule)",
    )
    ap.add_argument(
        "--warmup-calls",
        type=int,
        default=None,
        help="first calls that are not counted (default: one session)",
    )
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds per wait")
    ap.add_argument("--out", type=Path, help="write one JSON line per answer")
    args = ap.parse_args(argv)
    headers = json.loads(args.headers_file.read_text()) if args.headers_file else {}
    query = build_query(args.query, args.schedule, args.precompute)
    url = args.url + (("&" if "?" in args.url else "?") + query if query else "")
    periodic_run = schedule_of(query) in PERIODIC_SCHEDULES
    # One session warms each context depth of the server, as in
    # scripts/benchmark_inference.py (a server can skip its startup warm-up).
    warmup = args.calls if args.warmup_calls is None else args.warmup_calls
    if warmup >= args.sessions * args.calls:
        ap.error("--warmup-calls leaves no counted call")
    meta, records = run(
        url,
        headers,
        args.sessions,
        args.calls,
        warmup,
        args.timeout,
        args.embodiment,
        periodic_run,
    )
    settings = ("checkpoint", "code_version", "num_steps", "cfg_scale")
    settings += ("cfg_video_scale", "t_shift", "max_context_chunks", "exec_horizon")
    print("server:", {k: meta.get(k) for k in settings})
    print(
        "rig:",
        rig_of(meta, args.embodiment),
        "schedule:",
        schedule_of(query),
        "precompute:",
        args.precompute or "server default",
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(r) + "\n" for r in records))
    print(format_summary(summarize_calls(records)))
    if periodic_run:
        print("rtc_plan of the predictions:", plan_counts(records) or "none reported")
        skipped = sum(r.get("skipped", 0) for r in records)
        if skipped:
            print(f"samples skipped by the client (no free slot): {skipped}")
    failed = [r for r in records if "error" in r]
    if failed:
        r = failed[0]
        raise SystemExit(
            f"stopped at session {r['session']} call {r['call']}: {r['error']}"
        )


if __name__ == "__main__":
    main()
