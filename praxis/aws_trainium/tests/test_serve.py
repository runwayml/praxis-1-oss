"""Tests of the Trainium server around a stand-in engine (CPU only).

The protocol tests run the real server app under uvicorn on a free loopback
port; a test client speaks the Positronic protocol over a real WebSocket
connection.

The precompute tests (the cases of ``tests/serve/test_serve_precompute.py``)
call the sessions directly. They run the parts of ``serve/precompute.py`` and
``pipeline.py`` that differ from praxis: the buffered window encode, the plan
that the workers hold (``plan``, ``finish``, ``drop``) and its checks. Each
session runs next to a session without the precompute on the same samples;
every answer must have the same bits, and each prediction reports how its
trunk passes ran (``rtc_plan``).
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

pytest.importorskip("scipy")  # praxis.serve.rtc
pytest.importorskip("fastapi")
pytest.importorskip("msgpack")
pytest.importorskip("uvicorn")
pytest.importorskip("websockets")

import uvicorn
from websockets.sync.client import connect

from praxis import bimanual, robot_io
from praxis.aws_trainium.pipeline import SamplerSettings, TrainiumPipeline
from praxis.aws_trainium.serve.policy import PolicyFactory, ServedPolicy
from praxis.aws_trainium.serve.server import InferenceServer
from praxis.aws_trainium.tests.fakes import (
    FakeEngine,
    FakeText,
    yam_checkpoint,
)
from praxis.serve import periodic, rtc, wire

SESSION = {
    "exec_horizon": 24,
    "control_mode": "none",
    "context_mode": "observed",
    "max_context_chunks": 1,
    "skip_video_decoder": True,
    "schedule": "periodic_chunked",
    "precompute": True,
}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    ckpt = yam_checkpoint(tmp_path_factory.mktemp("ckpt"))
    engine = FakeEngine()
    pipe = TrainiumPipeline(
        ckpt, None, engine, sampler=SamplerSettings(), text=FakeText()
    )
    factory = PolicyFactory(pipe, dict(SESSION), str(ckpt))
    app = InferenceServer({"default": factory}, ThreadPoolExecutor(max_workers=1))
    port = _free_port()
    config = uvicorn.Config(
        app.app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        ws_max_size=256 * 1024 * 1024,
    )
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"ws://127.0.0.1:{port}/api/v1/session", engine
    srv.should_exit = True
    thread.join(timeout=10)


def _recv(ws) -> dict:
    return wire.deserialise_request(ws.recv())[0]


def _handshake(ws) -> dict:
    assert _recv(ws)["status"] == "loading"
    ready = _recv(ws)
    assert ready["status"] == "ready", ready
    return ready


def test_chunked_session(server) -> None:
    url, _engine = server
    with connect(url + "?schedule=chunked&sample_seed=0") as ws:
        ready = _handshake(ws)
        meta = ready["meta"]
        assert meta["embodiment"] == "yam_ee2"
        assert meta["action_fps"] == 15.0
        assert meta["num_steps"] == 2 and meta["t_shift"] == 1.0
        assert "protocol_version" not in ready
        for step, rows in ((0, 21), (1, 24), (2, 24)):
            ws.send(wire.serialise(bimanual.warmup_obs(step)))
            answer = _recv(ws)
            assert "error" not in answer, answer
            assert len(answer["result"]) == rows
            row = answer["result"][0]
            assert set(row) >= {
                "robot_command.left",
                "robot_command.right",
                "target_grip.left",
                "target_grip.right",
            }
            assert np.asarray(row["robot_command.left"]["pose"]).shape == (12,)


def _periodic(url: str, query: str, samples: int = 60) -> list:
    """Drive a periodic session; return (sample, rows, rtc_plan) of each prediction.

    Each sample reports the duration of the last prediction call, as
    Positronic's periodic sampler does; the server's grid places the next
    prediction from it.
    """
    out, last = [], None
    with connect(url + query) as ws:
        ready = _handshake(ws)
        sid = ready["session_id"]
        for i in range(samples):
            stack = bimanual.warmup_obs(i // robot_io.ACTION_CHUNK)
            obs = {k: v[-1] for k, v in stack.items()}
            timings = (
                []
                if last is None
                else [{periodic.CALL_ID: last, periodic.ELAPSED_SEC: 0.2}]
            )
            obs.update(
                {
                    periodic.SAMPLE_INDEX: i,
                    periodic.OBS_TIME_NS: round(i / 15 * 1e9),
                    periodic.CALL_ID: i,
                    periodic.CALL_TIMINGS: timings,
                }
            )
            ws.send(wire.serialise({"session_id": sid, "observation": obs}))
            answer = _recv(ws)
            assert answer.get("status") != "error", answer
            if answer["result"] is not None:
                last = i
                out.append(
                    (i, answer["result"], answer["server_timing"].get("rtc_plan"))
                )
    return out


def test_precompute_keeps_the_answers(server) -> None:
    url, engine = server
    before = engine.finishes
    on = _periodic(url, "?sample_seed=4", 90)
    off = _periodic(url, "?sample_seed=4&precompute=off", 90)
    assert [i for i, _r, _p in on] == [i for i, _r, _p in off]
    for (_i, rows_on, _p), (_j, rows_off, _q) in zip(on, off, strict=True):
        for a, b in zip(rows_on, rows_off, strict=True):
            assert (
                np.asarray(a["robot_command.left"]["pose"])
                == np.asarray(b["robot_command.left"]["pose"])
            ).all()
            assert a["target_grip.right"] == b["target_grip.right"]
    assert "hit" in [p for _i, _r, p in on]
    assert engine.finishes > before


def test_periodic_chunked_session(server) -> None:
    url, _engine = server
    with connect(url + "?sample_seed=0") as ws:
        ready = _handshake(ws)
        assert ready["protocol_version"] == 2
        assert ready["meta"]["schedule"] == "periodic_chunked"
        assert ready["meta"]["precompute"] is True
        sid = ready["session_id"]
        answers = []
        for i in range(60):
            stack = bimanual.warmup_obs(i // robot_io.ACTION_CHUNK)
            obs = {k: v[-1] for k, v in stack.items()}
            obs.update(
                {
                    periodic.SAMPLE_INDEX: i,
                    periodic.OBS_TIME_NS: round(i / 15 * 1e9),
                    periodic.CALL_ID: i,
                    periodic.CALL_TIMINGS: [],
                }
            )
            ws.send(wire.serialise({"session_id": sid, "observation": obs}))
            answer = _recv(ws)
            assert answer.get("status") != "error", answer
            if answer["result"] is not None:
                answers.append((i, len(answer["result"])))
        assert answers and answers[0] == (0, 21)


@pytest.mark.parametrize(
    ("query", "match"),
    [
        ("?num_steps=4", "grid"),
        ("?cfg_video_scale=4.0", "guidance"),
        ("?max_context_chunks=3", "max_context_chunks"),
        ("?skip_video_decoder=off", "skip_last_video"),
    ],
)
def test_unsupported_sessions_are_refused(server, query, match) -> None:
    url, _engine = server
    with connect(url + query) as ws:
        assert _recv(ws)["status"] == "loading"
        answer = _recv(ws)
        assert answer["status"] == "error" and match in answer["error"], answer


# The precompute of the periodic sessions.

#: The duration of each prediction call, as the client reports it.
DELAYS = [0.30, 0.27, 0.41, 0.33, 0.29, 0.31, 0.36, 0.30]
PROMPT = "pick up the pen"


class _Engine(FakeEngine):
    """The stand-in engine; it records the sample of each encode and stream
    operation, and the plan held at each sample."""

    def __init__(self) -> None:
        super().__init__()
        self.sample_index = -1
        self.encoded_at: list[tuple[int, int]] = []
        self.streamed_at: list[tuple[int, str, int, int]] = []
        self.held_at_sample: list[bool] = []

    def encode(self, frames):
        self.encoded_at.append((self.sample_index, int(frames.shape[0])))
        return super().encode(frames)

    def stream_ingest(self, key, total, frames, *, first):
        self.streamed_at.append(
            (self.sample_index, "ingest", key, int(frames.shape[0]))
        )
        return super().stream_ingest(key, total, frames, first=first)

    def stream_complete(self, key, total, frame):
        self.streamed_at.append(
            (self.sample_index, "complete", key, int(frame.shape[0]))
        )
        return super().stream_complete(key, total, frame)

    def sample(self, depth: int, **request):
        self.held_at_sample.append(bool(self.held))
        return super().sample(depth, **request)


class _LossyEngine(_Engine):
    """An engine whose workers end every stream at its 5th row, as an evicted stream."""

    def stream_ingest(self, key, total, frames, *, first):
        if len(self.streams.get(key, [])) == 4 and not first:
            self.streams.pop(key)
        return super().stream_ingest(key, total, frames, first=first)


def _factory(
    tmp_path, engine_cls: type[_Engine] = _Engine
) -> tuple[PolicyFactory, _Engine]:
    engine = engine_cls()
    tmp_path.mkdir(parents=True, exist_ok=True)
    pipe = TrainiumPipeline(
        yam_checkpoint(tmp_path),
        None,
        engine,
        sampler=SamplerSettings(),
        text=FakeText(),
    )
    return PolicyFactory(pipe, dict(SESSION), "/ckpt/praxis-1-yam"), engine


def _pair(tmp_path, engine_cls: type[_Engine] = _Engine, **query: object):
    """A session without and one with the precompute, on two factories."""
    base = {"sample_seed": 0, **query}
    fa, ea = _factory(tmp_path / "a")
    fb, eb = _factory(tmp_path / "b", engine_cls)
    return fa({**base, "precompute": "off"}), fb({**base, "precompute": "on"}), ea, eb


def _stack(indices: list[int]) -> dict:
    """The observation with one row per sample index (15 Hz rows), the last one current."""
    base = bimanual.warmup_obs(0, stack=1)
    out: dict = {}
    for i, view in enumerate(bimanual.VIEWS):
        frame = base[bimanual.VIEW_KEY_CANDIDATES[view][0]][0]
        rows = []
        for n in indices:
            x = frame.copy()
            x[..., 2] = (n * 37 + i * 61) % 255
            rows.append(x)
        out[bimanual.VIEW_KEY_CANDIDATES[view][0]] = np.stack(rows)
    for j, side in enumerate(bimanual.SIDES):
        pose = base[bimanual.pose_keys(side)[0]][0]
        rows = []
        for n in indices:
            p = pose.copy()
            p[0] = 0.4 + 0.0005 * n
            rows.append(p)
        out[bimanual.pose_keys(side)[0]] = np.stack(rows)
        out[bimanual.grip_keys(side)[0]] = np.full(len(indices), 0.1 * j, np.float32)
    return out


def _current(n: int) -> dict:
    return {k: v[-1] for k, v in _stack([n]).items()}


def _drive(
    policy: ServedPolicy,
    seconds: float,
    *,
    engine: _Engine | None = None,
    skipped: set[int] = frozenset(),
    sample: Callable[[int], dict] = _current,
    extra: Callable[[int], dict] | None = None,
):
    """Drive a periodic session at 15 Hz, one call in flight.

    Returns the answered rows, their sample indices and the ``rtc_plan`` of each.
    """
    answers, at, plans = [], [], []
    unreported: list[dict] = []
    k = 0
    for n in range(round(seconds * 15)):
        if k >= len(DELAYS):
            break
        if n in skipped:
            continue
        if engine is not None:
            engine.sample_index = n
        obs = sample(n)
        obs["task"] = obs.get("task", PROMPT)
        obs.update(
            {
                periodic.SAMPLE_INDEX: n,
                periodic.OBS_TIME_NS: round(n / 15 * 1e9),
                periodic.CALL_ID: n,
                periodic.CALL_TIMINGS: unreported,
                **(extra(n) if extra else {}),
            }
        )
        rows = policy.select_action(obs)
        elapsed = 0.004 if rows is None else DELAYS[k]
        unreported = [{periodic.CALL_ID: n, periodic.ELAPSED_SEC: elapsed}]
        if rows is None:
            continue
        answers.append(rows)
        at.append(n)
        plans.append(policy.timing.get("rtc_plan"))
        k += 1
    return answers, at, plans


def _same_rows(x, y) -> None:
    assert len(x) == len(y)
    chans = rtc.channels(bimanual.SIDES)
    for a, b in zip(x, y, strict=True):
        np.testing.assert_array_equal(
            rtc.rows_to_array(a, chans), rtc.rows_to_array(b, chans)
        )


def test_the_precompute_serves_the_same_rows(tmp_path) -> None:
    """From the third prediction on (the first with a context chunk) the
    workers hold a plan when the prediction arrives; it runs the expert steps
    only (``finish``). The rows keep their bits."""
    a, b, _ea, eb = _pair(tmp_path)
    want, at_a, plans_a = _drive(a, 16.0)
    got, at_b, plans_b = _drive(b, 16.0, engine=eb)
    assert at_a == at_b and len(got) == len(DELAYS)
    _same_rows(want, got)
    assert set(plans_a) == {None}
    assert plans_b == ["none", "none", *["hit"] * (len(DELAYS) - 2)]
    assert eb.finishes == len(DELAYS) - 2 and not eb.held
    assert not b.session.has_plan


def test_the_window_is_streamed_on_the_samples_before_the_prediction(tmp_path) -> None:
    """Each window row goes to the workers on its own sample, before the
    prediction. The last row completes the window one row before the
    prediction, with no encode of the whole window. The prediction encodes
    nothing: the window and its anchor come from the precompute, and a call
    with a window does not read its current frame."""
    _a, b, _ea, eb = _pair(tmp_path)
    _got, at, plans = _drive(b, 16.0, engine=eb)
    warm = [n for n, p in zip(at, plans, strict=True) if p == "hit"]
    assert warm
    for n in warm:
        (key,) = [
            k for m, op, k, _ in eb.streamed_at if op == "complete" and m == n - 1
        ]
        ingests = [
            (m, rows)
            for m, op, k, rows in eb.streamed_at
            if op == "ingest" and k == key
        ]
        samples = [m for m, _ in ingests]
        assert len(ingests) == 20 and {rows for _, rows in ingests} == {1}, n
        assert samples == sorted(set(samples)) and samples[-1] < n - 1, n
        assert not [t for m, t in eb.encoded_at if m == n - 1 and t > 1], n
        assert not [t for m, t in eb.encoded_at if m == n], n
    assert not eb.streams


def test_a_lost_stream_encodes_the_window_at_once(tmp_path) -> None:
    """When the workers no longer hold a stream, the last row encodes the
    kept rows of the whole window in one call. The plans still hit, and the
    rows keep their bits."""
    a, b, _ea, eb = _pair(tmp_path, _LossyEngine)
    want, at_a, _ = _drive(a, 16.0)
    got, at_b, plans = _drive(b, 16.0, engine=eb)
    assert at_a == at_b
    _same_rows(want, got)
    assert plans == ["none", "none", *["hit"] * (len(DELAYS) - 2)]
    for n in at_b[2:]:
        assert [t for m, t in eb.encoded_at if m == n - 1 and t > 1] == [21], n


def test_the_streamed_encode_keeps_the_bits_of_the_encode(tmp_path) -> None:
    """The latent of a streamed window equals the encode of the whole clip.
    Closing an unfinished stream ends it in the workers."""
    engine = FakeEngine()
    vae = TrainiumPipeline(
        yam_checkpoint(tmp_path),
        None,
        engine,
        sampler=SamplerSettings(),
        text=FakeText(),
    ).vae
    clip = torch.rand(1, 3, 21, 256, 1248) * 255
    stream = vae.stream(21)
    for k in range(21):
        assert not stream.done
        stream.add(clip[:, :, k : k + 1])
    assert stream.done
    assert torch.equal(stream.latent(), vae.encode(clip))
    assert vae.stream(1) is None
    unfinished = vae.stream(21)
    unfinished.add(clip[:, :, :1])
    unfinished.close()
    assert not engine.streams and engine.stream_ops[-1][0] == "drop"


def test_a_prompt_change_at_the_prediction_misses_and_falls_back(tmp_path) -> None:
    """The plan ran with the prompt of the samples before the prediction. A
    prediction that brings another prompt samples without it."""
    _x, ref, _e, _f = _pair(tmp_path / "ref")
    _, at, _ = _drive(ref, 16.0)
    change = at[3]

    def sample(n: int) -> dict:
        obs = _current(n)
        obs["task"] = "fold the towel" if n >= change else PROMPT
        return obs

    a, b, _ea, eb = _pair(tmp_path)
    want, at_a, _ = _drive(a, 16.0, sample=sample)
    got, at_b, plans = _drive(b, 16.0, engine=eb, sample=sample)
    assert at_a == at_b == at
    _same_rows(want, got)
    assert plans[:6] == ["none", "none", "hit", "miss", "hit", "hit"]


def test_a_miss_frees_the_plan_before_the_fallback(tmp_path) -> None:
    """On a miss the full call replaces the plan on the workers: the
    ``sample`` op drops the plan of its depth before it runs, and no plan is
    left after it."""
    _x, ref, _e, _f = _pair(tmp_path / "ref")
    _, at, _ = _drive(ref, 16.0)
    change = at[3]

    def sample(n: int) -> dict:
        obs = _current(n)
        obs["task"] = "fold the towel" if n >= change else PROMPT
        return obs

    _a, b, _ea, eb = _pair(tmp_path)
    _got, _at, plans = _drive(b, 16.0, engine=eb, sample=sample)
    assert plans[3] == "miss"
    # The full call ran on the two cold starts and on the miss. Only the
    # miss had a plan on the workers, and its sample replaced it.
    assert eb.held_at_sample == [False, False, True]
    assert not b.session.has_plan and not eb.held


def test_a_changed_window_misses_and_falls_back(tmp_path) -> None:
    """Window frames that differ from the call's (here: the precompute reads
    other canvas bits) give no stored latent and no plan hit."""
    a, b, _ea, _eb = _pair(tmp_path)
    state = b.session.state
    real = state.frame_clip
    setattr(state, "frame_clip", lambda row: real(row) + 1.0)  # noqa: B010
    want, _, _ = _drive(a, 16.0)
    got, _, plans = _drive(b, 16.0)
    _same_rows(want, got)
    assert plans[2:] == ["miss"] * (len(DELAYS) - 2)
    assert b.session.memo_hits == 0


def test_a_skipped_prediction_sample_drops_the_stale_plan(tmp_path) -> None:
    """The client skipped the sample of the planned prediction: the next
    sample predicts on a window one row later, so the plan is dropped."""
    _x, ref, _e, _f = _pair(tmp_path / "ref")
    _, at, _ = _drive(ref, 16.0)
    skip = at[3]
    a, b, _ea, eb = _pair(tmp_path)
    want, at_a, _ = _drive(a, 16.0, skipped={skip})
    got, at_b, plans = _drive(b, 16.0, engine=eb, skipped={skip})
    assert at_a == at_b and skip + 1 in at_b
    _same_rows(want, got)
    assert plans[at_b.index(skip + 1)] == "stale"
    assert plans.count("hit") >= 2


def test_a_skipped_last_row_plans_in_the_prediction(tmp_path) -> None:
    """The client skipped the sample of the last window row: the window takes
    the sample before it, and the prediction runs the trunk passes itself."""
    _x, ref, _e, _f = _pair(tmp_path / "ref")
    _, at, _ = _drive(ref, 16.0)
    skip = at[3] - 1
    a, b, _ea, _eb = _pair(tmp_path)
    want, at_a, _ = _drive(a, 16.0, skipped={skip})
    got, at_b, plans = _drive(b, 16.0, skipped={skip})
    assert at_a == at_b
    _same_rows(want, got)
    assert plans[3] == "late"


def test_a_reset_drops_the_work(tmp_path) -> None:
    """A reset restarts the context: the plan on the workers is dropped, and
    the rows equal those of a session without the precompute."""
    _x, ref, _e, _f = _pair(tmp_path / "ref")
    _, at, _ = _drive(ref, 16.0)
    reset = at[4]

    def extra(n: int) -> dict:
        return {"reset_context": True} if n == reset else {}

    a, b, _ea, eb = _pair(tmp_path)
    want, at_a, _ = _drive(a, 16.0, extra=extra)
    got, at_b, plans = _drive(b, 16.0, engine=eb, extra=extra)
    assert at_a == at_b and reset in at_b
    _same_rows(want, got)
    assert plans[at_b.index(reset)] in ("stale", "none")
    assert eb.drops >= 1
    b.close()
    assert not b.session.has_plan and not eb.held


def test_periodic_chunked_equals_the_chunked_client(tmp_path) -> None:
    """A periodic_chunked session (plans on) against a chunked session fed the
    25-row stack a temporal_stack client sends at the same sample: every
    prediction is bit-identical."""
    _a, b, _ea, _eb = _pair(tmp_path)
    got, at, plans = _drive(b, 16.0)
    assert "hit" in plans
    fc, _ec = _factory(tmp_path / "chunked")
    chunked = fc({"schedule": "chunked", "sample_seed": 0})
    want = []
    for n in at:
        obs = _stack([m for m in range(n - 24, n + 1) if m >= 0])
        obs["task"] = PROMPT
        want.append(chunked.select_action(obs))
    _same_rows(want, got)


def test_the_traced_client_lines_hold_the_spans(server, monkeypatch, capsys) -> None:
    """client.py --trace against a traced server: one line per sample, with spans."""
    import json

    from praxis.aws_trainium import trace
    from praxis.aws_trainium.serve.benchmarks import client, timeline

    url, _engine = server
    monkeypatch.setattr(trace.RECORDER, "on", True)
    trace.RECORDER.drain()
    client.periodic_chunked(url, 1, 90, client.PROMPT, paced=False, trace=True)
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert [ln["sample"] for ln in lines] == list(range(90))
    for ln in lines:
        assert ln["t_serialize"] <= ln["t_send"] <= ln["recv_t"] <= ln["t_recv"]
    events = [e for ln in lines for e in ln["events"]]
    assert all(e["t0"] <= e["t1"] for e in events)
    names = {e["n"] for e in events}
    host = {"deserialize", "queue", "policy", "reply", "restack", "step"}
    precompute = {"canvas", "anchor encode", "window row", "window latent", "plan"}
    assert names >= host | precompute | {"prepare", "sample", "decode"}
    assert {e["l"] for e in events} <= {"server", "infer", "neuron"}
    # The chart picks a hit and its previous prediction in the session.
    mine, target, prev = timeline.pick(lines, None, None)
    assert target["rtc_plan"] == "hit" and prev is not None
    assert prev["sample"] < target["sample"]
    spans = timeline.spans_of(mine)
    assert {sp.lane for sp in spans} >= {"client", "server", "infer"}
    monkeypatch.setattr(trace.RECORDER, "on", False)
    trace.RECORDER.drain()
