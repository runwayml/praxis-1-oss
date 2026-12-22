"""Tests of the latency client (CPU only, no weights).

The end-to-end test runs the client against the server of the protocol tests:
the real server app with a stand-in for the networks.
"""

from __future__ import annotations

import json

import pytest

# The latency client needs the [serve] extra.
pytest.importorskip("msgpack")
pytest.importorskip("websockets")

from test_serve_protocol import server  # noqa: F401  (the fixture)

from praxis.serve import latency, params, wire
from praxis.serve.server import InferenceServer


def test_summarize() -> None:
    s = latency.summarize([5.0, 1.0, 3.0, 2.0, 4.0])
    assert s == {"n": 5, "p50": 3.0, "p90": pytest.approx(4.6), "max": 5.0}
    assert latency.summarize([]) == {"n": 0}


def test_summary_skips_the_warmup_and_splits_first_calls() -> None:
    calls = [
        {"call": 0, "warmup": True, "round_trip_ms": 9000.0},
        {"call": 1, "warmup": False, "round_trip_ms": 10.0, "policy_ms": 8.0},
        {"call": 2, "warmup": False, "round_trip_ms": 30.0, "policy_ms": 20.0},
        {"call": 0, "warmup": False, "round_trip_ms": 7.0},
    ]
    out = latency.summarize_calls(calls)
    assert out["first"]["round_trip_ms"] == {"n": 1, "p50": 7.0, "p90": 7.0, "max": 7.0}
    assert out["later"]["round_trip_ms"]["n"] == 2
    assert out["later"]["round_trip_ms"]["max"] == 30.0
    assert out["later"]["policy_ms"]["p50"] == 14.0
    assert out["first"]["policy_ms"] == {"n": 0}
    text = latency.format_summary(out)
    assert "9000" not in text and "policy_ms" in text


def test_partial_server_timing_is_kept() -> None:
    """A server may send only a part of the server_timing block."""
    rec = latency.timing_record(100.0, {"deserialize_ms": 3.0, "policy_ms": 80.0})
    assert rec == {"deserialize_ms": 3.0, "policy_ms": 80.0, "other_ms": 17.0}
    assert latency.timing_record(100.0, {"policy_ms": 80.0}) == {"policy_ms": 80.0}
    assert latency.timing_record(100.0, None) == {}


def test_stack_layout_reads_the_handshake() -> None:
    stack = params.local_stack(("image.wrist",), 24, 15.0, 416, 234, True, True)
    assert latency.stack_layout({"local_stack": stack}) == (25, 416, 234)
    stateless = params.local_stack(("image.wrist",), 0, 15.0, 1024, 288, False)
    assert latency.stack_layout({"local_stack": stateless}) == (1, 1024, 288)


def test_observation_is_a_jpeg_request_within_the_handshake_size() -> None:
    obs = latency.encode_images(latency.raw_observation(1, 25), 416, 234)
    data = wire.serialise(obs)
    decoded, stats = wire.deserialise_request(data)
    assert decoded["image.exterior"].shape == (25, 234, 416, 3)
    assert decoded["robot_state.ee_pose"].shape == (25, 7)
    assert decoded["task"] == latency.PROMPT
    assert stats.codecs == {"jpeg"} and stats.jpeg_quality == 90
    again = latency.encode_images(latency.raw_observation(1, 25), 416, 234)
    assert data == wire.serialise(again)
    # A bound larger than the frame keeps its size: no upscale.
    big = wire.deserialise(
        wire.serialise(latency.encode_images(latency.raw_observation(0, 1), 1024, 288))
    )
    assert big["image.wrist"].shape == (1, 288, 512, 3)
    assert latency.raw_observation(0, 1, "Pick up the cube.")["task"] == (
        "Pick up the cube."
    )


def test_run_against_a_local_server(
    server: tuple[str, InferenceServer],  # noqa: F811
) -> None:
    addr, _ = server
    url = f"ws://{addr}/api/v1/session?sample_seed=0"
    meta, records = latency.run(url, {}, sessions=2, calls=3, warmup_calls=1)
    assert meta["checkpoint"] == "/ckpt/droid"
    assert [(r["session"], r["call"], r["warmup"]) for r in records] == [
        (0, 0, True),
        (0, 1, False),
        (0, 2, False),
        (1, 0, False),
        (1, 1, False),
        (1, 2, False),
    ]
    assert [r["rows"] for r in records] == [21, 24, 24, 21, 24, 24]
    assert {r["effective_prompt"] for r in records} == {latency.PROMPT}
    for r in records:
        assert r["round_trip_ms"] >= r["policy_ms"] >= 0.0
        assert r["other_ms"] == pytest.approx(
            r["round_trip_ms"] - r["deserialize_ms"] - r["policy_ms"]
        )
    summary = latency.summarize_calls(records)
    assert summary["first"]["round_trip_ms"]["n"] == 1
    assert summary["later"]["policy_ms"]["n"] == 4


def test_a_failed_call_keeps_the_records_before_it(
    server: tuple[str, InferenceServer],  # noqa: F811
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    addr, _ = server
    url = f"ws://{addr}/api/v1/session"
    query = "sample_seed=0&max_chunks_per_episode=2"
    meta, records = latency.run(
        f"{url}?{query}", {}, sessions=2, calls=4, warmup_calls=1
    )
    assert meta["checkpoint"] == "/ckpt/droid"
    assert [(r["session"], r["call"], "error" in r) for r in records] == [
        (0, 0, False),
        (0, 1, False),
        (0, 2, True),
    ]
    assert latency.summarize_calls(records)["later"]["round_trip_ms"]["n"] == 1

    out = tmp_path / "latency.jsonl"
    argv = ["--url", url, "--query", query, "--sessions", "2", "--calls", "4"]
    argv += ["--warmup-calls", "1", "--out", str(out)]
    with pytest.raises(SystemExit, match="stopped at session 0 call 2"):
        latency.main(argv)
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["call"] for r in lines] == [0, 1, 2] and "error" in lines[-1]
    assert "round_trip_ms" in capsys.readouterr().out  # the summary is printed


def test_a_refused_session_writes_out_and_exits(
    server: tuple[str, InferenceServer],  # noqa: F811
    tmp_path,
) -> None:
    addr, _ = server
    out = tmp_path / "latency.jsonl"
    argv = ["--url", f"ws://{addr}/api/v1/session/nope", "--out", str(out)]
    with pytest.raises(SystemExit, match="refused the session"):
        latency.main(argv)
    (rec,) = [json.loads(line) for line in out.read_text().splitlines()]
    assert rec["session"] == 0 and rec["call"] == 0
    assert "refused the session" in rec["error"]


def test_a_client_bug_is_not_recorded_as_a_failed_call(
    server: tuple[str, InferenceServer],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    addr, _ = server

    def broken(*args: object) -> dict:
        raise AssertionError("client bug")

    monkeypatch.setattr(latency, "raw_observation", broken)
    url = f"ws://{addr}/api/v1/session?sample_seed=0"
    with pytest.raises(AssertionError, match="client bug"):
        latency.run(url, {}, sessions=1, calls=2, warmup_calls=0)


def test_an_unreachable_server_is_recorded() -> None:
    meta, records = latency.run(
        "ws://127.0.0.1:9/api/v1/session", {}, 1, 2, 0, timeout=5.0
    )
    assert meta == {}
    (rec,) = records
    assert rec["call"] == 0 and rec["session"] == 0 and rec["error"]


def test_the_default_query_asks_for_the_chunked_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This client runs the chunked schedule, also against a deploy whose config sets
    real-time chunking."""
    seen: list[str] = []

    def fake_run(url: str, *args: object, **kwargs: object) -> tuple[dict, list]:
        seen.append(url)
        raise SystemExit(0)

    monkeypatch.setattr(latency, "run", fake_run)
    with pytest.raises(SystemExit):
        latency.main(["--url", "ws://h:8000/api/v1/session"])
    assert seen == ["ws://h:8000/api/v1/session?sample_seed=0&schedule=chunked"]


@pytest.mark.parametrize(
    ("rig", "views", "state_key"),
    [
        ("single_arm", {"image.exterior", "image.wrist"}, "robot_state.ee_pose"),
        ("bimanual", None, None),
    ],
)
def test_the_observation_follows_the_rig(
    rig: str, views: set[str] | None, state_key: str | None
) -> None:
    """Each rig sends its own views and state keys, and every view is a JPEG."""
    from praxis.serve.policy import warmup_obs

    raw = latency.raw_observation(1, 4, embodiment=rig)
    expected = {k for k, v in warmup_obs(1, 4, rig).items() if v.ndim == 4}
    assert set(latency.image_keys(raw)) == (views or expected)
    assert len(expected) >= 2
    decoded, stats = wire.deserialise_request(
        wire.serialise(latency.encode_images(raw, 416, 234))
    )
    assert stats.codecs == {"jpeg"}
    for key in expected:
        assert decoded[key].shape[0] == 4 and decoded[key].shape[-1] == 3
    if state_key:
        assert decoded[state_key].shape == (4, 7)


def test_the_rig_comes_from_the_handshake() -> None:
    assert latency.rig_of({"embodiment": "yam_ee2"}) == "bimanual"
    assert latency.rig_of({"embodiment": "franka_ee"}) == "single_arm"
    assert latency.rig_of({"embodiment": "so101_joints"}) == "so101"
    assert latency.rig_of({}) == "single_arm"
    assert latency.rig_of({"embodiment": "yam_ee2"}, "single_arm") == "single_arm"
    with pytest.raises(ValueError, match="unknown embodiment"):
        latency.rig_of({}, "humanoid")


def test_a_periodic_sample_is_the_current_frame_only() -> None:
    sample = latency.sample_observation(3, embodiment="bimanual")
    views = latency.image_keys(sample)
    assert views and all(sample[k].shape[0] == 1 for k in views)
    decoded, _ = wire.deserialise_request(
        wire.serialise(latency.encode_images(sample, 416, 234, ndim=3))
    )
    for key in views:
        assert decoded[key].ndim == 3 and decoded[key].shape[-1] == 3
    stack = latency.raw_observation(3, 1, embodiment="bimanual")
    states = [k for k in sample if k not in views and hasattr(stack[k], "ndim")]
    assert states and all(sample[k].ndim == stack[k].ndim - 1 for k in states)


def test_the_flags_set_the_query() -> None:
    q = latency.build_query("sample_seed=0&schedule=chunked", "rtc", "off")
    assert dict(item.split("=") for item in q.split("&")) == {
        "sample_seed": "0",
        "schedule": "rtc",
        "precompute": "off",
    }
    assert latency.build_query("sample_seed=0", None, None) == "sample_seed=0"
    assert latency.schedule_of("sample_seed=0") == "chunked"
    assert latency.schedule_of(q) == "rtc"


def test_the_summary_splits_predictions_and_samples() -> None:
    records = [
        {"kind": "call", "call": 0, "warmup": True, "round_trip_ms": 9000.0},
        {"kind": "sample", "call": None, "warmup": True, "round_trip_ms": 8000.0},
        {"kind": "call", "call": 0, "warmup": False, "round_trip_ms": 700.0},
        {"kind": "call", "call": 1, "warmup": False, "round_trip_ms": 500.0},
        {"kind": "sample", "call": None, "warmup": False, "round_trip_ms": 20.0},
        {"kind": "skipped", "call": None, "warmup": False, "skipped": 2},
    ]
    records[3]["rtc_plan"] = "hit"
    records[2]["rtc_plan"] = "none"
    out = latency.summarize_calls(records)
    assert out["first"]["round_trip_ms"]["p50"] == 700.0
    assert out["later"]["round_trip_ms"]["p50"] == 500.0
    assert out["samples"]["round_trip_ms"] == {
        "n": 1,
        "p50": 20.0,
        "p90": 20.0,
        "max": 20.0,
    }
    assert latency.plan_counts(records) == {"none": 1, "hit": 1}


def test_a_chunked_session_is_refused_by_the_periodic_client(
    server: tuple[str, InferenceServer],  # noqa: F811
) -> None:
    addr, _ = server
    url = f"ws://{addr}/api/v1/session?schedule=chunked"
    _, records = latency.run(
        url, {}, sessions=1, calls=2, warmup_calls=0, periodic_schedule=True
    )
    assert "protocol v1" in records[-1]["error"]


def test_a_periodic_run_against_a_local_server(
    server: tuple[str, InferenceServer],  # noqa: F811
) -> None:
    """Predictions and None answers come back in order, with the plan state."""
    addr, _ = server
    url = f"ws://{addr}/api/v1/session?schedule=rtc&precompute=off&sample_seed=0"
    meta, records = latency.run(
        url, {}, sessions=1, calls=2, warmup_calls=1, periodic_schedule=True
    )
    assert "error" not in records[-1], records[-1]
    calls = [r for r in records if r["kind"] == "call"]
    samples = [r for r in records if r["kind"] == "sample"]
    assert [r["call"] for r in calls] == [0, 1]
    assert [r["warmup"] for r in calls] == [True, False]
    assert all(r["rows"] > 0 for r in calls) and samples
    assert all(r["rows"] == 0 for r in samples)
    sent = [r["sample"] for r in records if "sample" in r]
    assert sent == sorted(sent)
    for r in calls:
        assert r["round_trip_ms"] >= r["policy_ms"] >= 0.0
        assert "rtc_plan" not in r  # precompute=off: the server reports no plan
        assert "queued_ms" in r and "late_ms" in r
    assert meta["embodiment"] == "franka_ee"
    summary = latency.summarize_calls(records)
    assert summary["later"]["round_trip_ms"]["n"] == 1
    assert summary["samples"]["round_trip_ms"]["n"] > 0
