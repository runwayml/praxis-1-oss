"""The Trainium pipeline around a stand-in engine (CPU only, no weights)."""

from __future__ import annotations

import pytest
import torch

from praxis import bimanual
from praxis.aws_trainium.pipeline import (
    SamplerSettings,
    TrainiumPipeline,
    canvas_frames,
    check_neuron_sampler,
)
from praxis.aws_trainium.request import request_noise
from praxis.aws_trainium.tests.fakes import FakeEngine, FakeText, yam_checkpoint
from praxis.aws_trainium.text import pad_text
from praxis.sampler import ACTION_SALT, VIDEO_SALT, seeded_normal


@pytest.fixture
def pipe(tmp_path):
    return TrainiumPipeline(
        yam_checkpoint(tmp_path), None, FakeEngine(), text=FakeText()
    )


def test_session_follows_the_context(pipe) -> None:
    session = pipe.session(
        prompt="put the pen in the bag", seed=7, skip_last_video=True
    )
    depths, rows = [], []
    for step in range(3):
        result = session.step(bimanual.warmup_obs(step))
        depths.append(result.depth)
        rows.append(len(result.commands))
        assert result.pred_action_norm.shape == (1, 6, 80)
        assert result.seed == 7 + step
    assert depths == [0, 1, 1]
    assert rows == [21, 24, 24]
    # Depth 0 encodes the current frame, the anchor of a call without a window.
    # Depth 1 encodes the 21-frame window and the window's anchor frame; no
    # input reads its current frame, so it is not encoded (BimanualServeSession).
    assert pipe.engine.encodes == [1, 21, 1, 21, 1]


def test_sampler_inputs_are_the_praxis_noise_and_padded_text(pipe) -> None:
    session = pipe.session(
        prompt="put the pen in the bag", seed=3, skip_last_video=True
    )
    session.step(bimanual.warmup_obs(0))
    session.step(bimanual.warmup_obs(1))
    first, second = pipe.engine.samples
    for request, depth, seed in ((first, 0, 3), (second, 1, 4)):
        kk = depth + 1
        noise_v = seeded_normal((1, 192, 6 * kk, 8, 39), seed, VIDEO_SALT)
        noise_a = seeded_normal((6 * kk, 80), seed, ACTION_SALT)
        # The workers draw the noise from the request's seed (no noise is sent).
        assert "video_noise" not in request and "action_noise" not in request
        video, action = request_noise(request)
        assert torch.equal(video, noise_v[:, :, -6:])
        assert torch.equal(action, noise_a[-6:][None])
        assert request["text"].shape == (1, 64, 2048)
        assert request["text_valid_length"] == 6
        assert request["text_mask"].sum() == 6
        assert request["proprio"].shape == (kk, 20)
        assert request["ref0"].shape == (1, 192, 1, 8, 39)
        assert request["ref0"].dtype == torch.float32
    assert second["ref1"].shape == (1, 192, 6, 8, 39)


def test_same_seed_same_answer(pipe) -> None:
    out = []
    for _ in range(2):
        session = pipe.session(prompt="a b", seed=11, skip_last_video=True)
        out.append([session.step(bimanual.warmup_obs(s)).commands for s in range(2)])
    a, b = out
    for rows_a, rows_b in zip(a, b, strict=True):
        for ra, rb in zip(rows_a, rows_b, strict=True):
            for key in ra:
                if hasattr(ra[key], "get"):
                    assert (ra[key]["pose"] == rb[key]["pose"]).all()
                else:
                    assert ra[key] == rb[key]


@pytest.mark.parametrize(
    ("settings", "depth", "match"),
    [
        (SamplerSettings(num_steps=4), 1, "grid"),
        (SamplerSettings(t_shift=12.5), 1, "grid"),
        (SamplerSettings(cfg_video_scale=4.0), 1, "guidance"),
        (SamplerSettings(), 2, "max_context_chunks"),
    ],
)
def test_unsupported_sampler_settings_are_refused(settings, depth, match) -> None:
    with pytest.raises(ValueError, match=match):
        check_neuron_sampler(settings, depth)


def test_session_refusals(pipe) -> None:
    with pytest.raises(ValueError, match="skip_last_video"):
        pipe.session(skip_last_video=False)
    with pytest.raises(ValueError, match="max_context_chunks"):
        pipe.session(skip_last_video=True, max_context_chunks=3)


def test_plan_hit_gives_the_answer_of_the_call(pipe) -> None:
    plain = pipe.session(prompt="a b", seed=2, skip_last_video=True)
    ahead = pipe.session(prompt="a b", seed=2, skip_last_video=True, precompute=True)
    want = [plain.step(bimanual.warmup_obs(s)).pred_action_norm for s in range(2)]
    first = ahead.step(bimanual.warmup_obs(0)).pred_action_norm
    # Plan the depth-1 call on the latents that the call will encode.
    obs = bimanual.warmup_obs(1)
    stacks = bimanual.view_stacks(obs)
    window = ahead.state._clip({v: s[-22:-1] for v, s in stacks.items()})
    latent = ahead.memo.store(window)
    ahead.memo.store(window[:, :, :1])
    ahead.plan(ahead.memo(window[:, :, :1]), [latent[:, :, :6]], "a b")
    assert ahead.has_plan
    second = ahead.step(obs)
    assert ahead.plan_result == "hit" and pipe.engine.finishes == 1
    assert torch.equal(first, want[0]) and torch.equal(second.pred_action_norm, want[1])
    # A plan on other inputs misses: the call samples, and the plan is dropped.
    ahead.plan(latent[:, :, :1], [latent[:, :, :6] + 1], "a b")
    third = ahead.step(bimanual.warmup_obs(2))
    assert ahead.plan_result == "miss" and not ahead.has_plan
    assert torch.equal(
        third.pred_action_norm, plain.step(bimanual.warmup_obs(2)).pred_action_norm
    )


def test_canvas_frames_is_exact() -> None:
    clip = torch.randint(0, 256, (1, 3, 5, 256, 1248)).float()
    frames = canvas_frames(clip)
    assert frames.dtype == torch.uint8 and frames.shape == (5, 3, 256, 1248)
    assert torch.equal(frames.float(), clip[0].permute(1, 0, 2, 3))


def test_pad_text() -> None:
    text = torch.randn(1, 13, 2048).bfloat16()
    padded, mask, length = pad_text(text, 64)
    assert length == 13 and padded.shape == (1, 64, 2048)
    assert torch.equal(padded[:, :13], text) and not padded[:, 13:].any()
    assert mask.tolist() == [[i < 13 for i in range(64)]]
    with pytest.raises(ValueError, match="text_capacity"):
        pad_text(torch.zeros(1, 65, 2048), 64)
