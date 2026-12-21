"""Tests of the spans of the Trainium server and of the timeline chart (CPU only)."""

from __future__ import annotations

import json

import pytest

from praxis.aws_trainium import trace
from praxis.aws_trainium.serve.benchmarks import timeline


def test_a_recorder_that_is_off_keeps_nothing() -> None:
    rec = trace.Recorder(on=False)
    with rec.span("x"):
        pass
    rec.add("y", "infer", 0.0, 1.0)
    rec.extend([trace.span_dict("z", "neuron", 0.0, 1.0)])
    assert rec.drain() == []


def test_a_recorder_keeps_the_spans_until_the_drain() -> None:
    rec = trace.Recorder(on=True)
    with rec.span("x", "server", s=3):
        pass
    rec.extend([trace.span_dict("vae 1-4", "neuron", 1.0, 1.5, frames=4)])
    events = rec.drain()
    assert [e["n"] for e in events] == ["x", "vae 1-4"]
    assert events[0]["l"] == "server" and events[0]["s"] == 3
    assert events[0]["t0"] <= events[0]["t1"]
    assert events[1] == {
        "n": "vae 1-4",
        "l": "neuron",
        "t0": 1.0,
        "t1": 1.5,
        "frames": 4,
    }
    assert rec.drain() == []


def test_a_recorder_keeps_the_newest_spans() -> None:
    rec = trace.Recorder(on=True)
    for i in range(trace.MAX_EVENTS + 10):
        rec.add(str(i), "infer", 0.0, 0.0)
    events = rec.drain()
    assert len(events) == trace.MAX_EVENTS and events[-1]["n"] == str(
        trace.MAX_EVENTS + 9
    )


def test_the_span_categories() -> None:
    cases = {
        ("vae 0", "neuron"): "vae",
        ("call stream_ingest", "infer"): "vae",
        ("window latent", "infer"): "vae",
        ("E1", "neuron"): "trunk",
        ("plan", "neuron"): "trunk",
        ("sample", "neuron"): "trunk",
        ("call sample", "infer"): "trunk",
        ("sample", "infer"): "host",
        ("A0", "neuron"): "expert",
        ("call finish", "infer"): "expert",
        ("wait plan", "infer"): "wait",
        ("queue", "server"): "wait",
        ("restack", "infer"): "host",
    }
    for (name, lane), want in cases.items():
        assert timeline.category(name, lane) == want, name


def test_nested_spans_go_one_level_down() -> None:
    spans = [
        timeline.Span("policy", "infer", 0.0, 1.0),
        timeline.Span("step", "infer", 0.1, 0.9),
        timeline.Span("prepare", "infer", 0.1, 0.3),
        timeline.Span("sample", "infer", 0.3, 0.8),
        timeline.Span("canvas", "infer", 1.2, 1.3),
    ]
    assert timeline.stack(spans) == 3
    assert [sp.level for sp in spans] == [0, 1, 2, 2, 0]


def _line(sample: int, t: float, rows: int = 0, plan: str | None = None) -> dict:
    return {
        "schedule": "periodic_chunked",
        "session": 0,
        "sample": sample,
        "rows": rows,
        "rtc_plan": plan,
        "t_serialize": t,
        "t_send": t + 0.001,
        "t_recv": t + (0.2 if rows else 0.004),
        "events": [trace.span_dict("restack", "infer", t + 0.002, t + 0.003)],
    }


def test_the_chart_of_a_hit(tmp_path) -> None:
    lines = [
        _line(0, 0.0, 21, "none"),
        *[_line(i, i / 15) for i in range(1, 25)],
        _line(25, 25 / 15, 24, "hit"),
        *[_line(i, i / 15) for i in range(26, 52)],
        _line(52, 52 / 15, 24, "hit"),
    ]
    path = tmp_path / "client.jsonl"
    path.write_text("\n".join(json.dumps(ln) for ln in lines) + "\n")
    _mine, target, prev = timeline.pick(timeline.load(path), None, None)
    assert (target["sample"], prev["sample"]) == (52, 25)
    pytest.importorskip("matplotlib")
    out = tmp_path / "chart.png"
    assert timeline.main([str(path), "--out", str(out)]) == 0
    assert out.stat().st_size > 0
