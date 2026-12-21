"""Drive a running Trainium server like a robot client and print the time of each call.

The client first runs ``chunked`` sessions: each call sends the full frame
stack of ``praxis.bimanual.warmup_obs(call)``. Then it runs
``periodic_chunked`` sessions: it sends one sample per tick, the newest
row of the same stacks, and reports the duration of each prediction call
back to the server, as Positronic's periodic sampler does. With
``--paced`` the samples go out on the 15 Hz grid, like a robot; without it
they go out back to back.

Each answered call prints one JSON line:

- ``chunked``: ``round_trip_ms`` (client side), ``policy_ms`` (the server's
  time in the policy) and ``request_mb``.
- both: ``result_sha``, the sha256 of the answer's command rows (msgpack of
  ``praxis.serve.wire``), to check that a change keeps the output bits.
- ``periodic_chunked``: ``round_trip_ms``, ``timing`` (the server's
  ``served_ms`` from the receipt of the prediction sample to the answer, and
  its parts), ``rtc_plan`` (``hit``, ``late``, ``miss``, ``stale`` or
  ``none``) and ``plan_ms`` (the worker time of the plan of a hit).

Every line also holds ``t_send`` and ``t_recv``, the send of the request
and the receipt of the answer on ``time.monotonic()``, the clock of the
server's spans on the same host. With ``--trace`` (a server started with
``PRAXIS_TRN_TRACE=1``), the ``periodic_chunked`` sessions print one line for
every sample, also the samples that do not predict (``rows`` 0). Each line
then holds ``t_serialize`` (the start of the request encode), ``recv_t``
(the server's receive time) and ``events``, the server's spans since its
previous answer (:mod:`praxis.aws_trainium.trace`).
:mod:`praxis.aws_trainium.serve.benchmarks.timeline` draws them.

Usage::

    python -m praxis.aws_trainium.serve.benchmarks.client --paced --sessions 3 --calls 3 --samples 150
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

from websockets.sync.client import connect

from praxis import bimanual, robot_io
from praxis.serve import periodic, wire

PROMPT = "Pick up the pen from the center of the table, then place the pen in the bag"
SAMPLE_FPS = 15.0


def result_sha(rows) -> str | None:
    """Return the sha256 of the command rows of an answer (None without rows)."""
    if rows is None:
        return None
    return hashlib.sha256(wire.serialise({"rows": rows})).hexdigest()[:16]


def _recv(ws) -> dict:
    return wire.deserialise_request(ws.recv())[0]


def _handshake(ws) -> dict:
    if _recv(ws).get("status") != "loading":
        raise RuntimeError("the server did not start the handshake")
    ready = _recv(ws)
    if ready.get("status") != "ready":
        raise RuntimeError(ready)
    return ready


def chunked(url: str, sessions: int, calls: int, prompt: str) -> None:
    """Run ``sessions`` chunked sessions of ``calls`` calls each."""
    for s in range(sessions):
        with connect(
            url + f"?schedule=chunked&sample_seed={s}", max_size=2**25, compression=None
        ) as ws:
            _handshake(ws)
            for step in range(calls):
                obs = bimanual.warmup_obs(step)
                obs["task"] = prompt
                data = wire.serialise(obs)
                t0 = time.monotonic()
                ws.send(data)
                answer = _recv(ws)
                t1 = time.monotonic()
                dt = (t1 - t0) * 1e3
                if "error" in answer:
                    raise RuntimeError(answer)
                st = answer.get("server_timing", {})
                print(
                    json.dumps(
                        dict(
                            schedule="chunked",
                            session=s,
                            call=step,
                            rows=len(answer["result"]),
                            round_trip_ms=round(dt, 1),
                            policy_ms=st.get("policy_ms"),
                            request_mb=round(len(data) / 2**20, 2),
                            result_sha=result_sha(answer["result"]),
                            t_send=round(t0, 6),
                            t_recv=round(t1, 6),
                        )
                    ),
                    flush=True,
                )


def periodic_chunked(
    url: str,
    sessions: int,
    samples: int,
    prompt: str,
    *,
    paced: bool,
    query: str = "",
    trace: bool = False,
) -> None:
    """Run ``sessions`` periodic_chunked sessions of ``samples`` samples each."""
    for s in range(sessions):
        with connect(
            url + f"?sample_seed={s}{query}", max_size=2**25, compression=None
        ) as ws:
            sid = _handshake(ws)["session_id"]
            last: tuple[int, float] | None = None
            start = time.monotonic()
            for i in range(samples):
                if paced:
                    delay = start + i / SAMPLE_FPS - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                stack = bimanual.warmup_obs(i // robot_io.ACTION_CHUNK)
                obs = {k: v[-1] for k, v in stack.items()}
                obs["task"] = prompt
                obs.update(
                    {
                        periodic.SAMPLE_INDEX: i,
                        periodic.OBS_TIME_NS: round(i / SAMPLE_FPS * 1e9),
                        periodic.CALL_ID: i,
                        periodic.CALL_TIMINGS: []
                        if last is None
                        else [
                            {periodic.CALL_ID: last[0], periodic.ELAPSED_SEC: last[1]}
                        ],
                    }
                )
                t_ser = time.monotonic()
                data = wire.serialise({"session_id": sid, "observation": obs})
                t0 = time.monotonic()
                ws.send(data)
                answer = _recv(ws)
                t1 = time.monotonic()
                dt = (t1 - t0) * 1e3
                if answer.get("status") == "error":
                    raise RuntimeError(answer)
                predicted = answer["result"] is not None
                if not predicted and not trace:
                    continue
                if predicted:
                    last = (i, dt / 1e3)
                st = answer.get("server_timing", {})
                line = dict(
                    schedule="periodic_chunked" + query,
                    session=s,
                    sample=i,
                    rows=len(answer["result"]) if predicted else 0,
                    round_trip_ms=round(dt, 1),
                    timing=answer.get("timing"),
                    rtc_plan=st.get("rtc_plan"),
                    plan_ms=st.get("rtc_plan_gpu_ms"),
                    result_sha=result_sha(answer["result"]),
                    t_send=round(t0, 6),
                    t_recv=round(t1, 6),
                )
                if trace:
                    line.update(
                        t_serialize=round(t_ser, 6),
                        recv_t=st.get("recv_t"),
                        events=st.get("events", []),
                    )
                print(json.dumps(line), flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="ws://127.0.0.1:8000/api/v1/session")
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument(
        "--calls", type=int, default=3, help="calls of each chunked session"
    )
    ap.add_argument(
        "--samples", type=int, default=150, help="samples of each periodic session"
    )
    ap.add_argument(
        "--paced", action="store_true", help="send the samples on the 15 Hz grid"
    )
    ap.add_argument("--skip-chunked", action="store_true")
    ap.add_argument(
        "--trace",
        action="store_true",
        help="print every periodic sample with the server's spans (PRAXIS_TRN_TRACE=1)",
    )
    ap.add_argument("--prompt", default=PROMPT)
    args = ap.parse_args(argv)
    if not args.skip_chunked:
        chunked(args.url, args.sessions, args.calls, args.prompt)
    periodic_chunked(
        args.url,
        args.sessions,
        args.samples,
        args.prompt,
        paced=args.paced,
        trace=args.trace,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
