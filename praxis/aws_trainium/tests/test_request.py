"""The request of a Neuron worker: staged tensors, the noise drawn from the seed, the digest."""

from __future__ import annotations

import pytest
import torch

from praxis.aws_trainium.request import (
    ALIGN,
    request_digest,
    request_noise,
    stage,
    unstage,
    with_noise,
)
from praxis.sampler import ACTION_SALT, VIDEO_SALT, seeded_normal


def _request(seed: int = 3, depth: int = 1, lat: int = 6) -> dict:
    g = torch.Generator().manual_seed(seed)
    refs = {
        f"ref{i}": torch.randn((1, 192, lat if i else 1, 8, 39), generator=g)
        for i in range(depth + 1)
    }
    return dict(
        text=torch.randn((1, 64, 2048), generator=g).to(torch.bfloat16),
        text_mask=torch.ones((1, 64), dtype=torch.bool),
        text_valid_length=6,
        lat=lat,
        a_dim=80,
        session="praxis-trainium",
        call=7,
        seed=seed,
        **refs,
    )


def test_noise_is_the_praxis_draw_of_the_seed() -> None:
    request = _request(seed=5, depth=2)
    video, action = request_noise(request)
    noise_v = seeded_normal((1, 192, 6 * 3, 8, 39), 5, VIDEO_SALT)
    noise_a = seeded_normal((6 * 3, 80), 5, ACTION_SALT)
    assert torch.equal(video, noise_v[:, :, -6:])
    assert torch.equal(action, noise_a[-6:][None])
    assert video.dtype == torch.float32 and video.is_contiguous()


def test_with_noise_keeps_sent_noise_and_fills_the_rest() -> None:
    request = _request()
    filled = with_noise(request)
    assert "video_noise" in filled and filled is not request
    assert "video_noise" not in request
    sent = torch.zeros(1, 192, 6, 8, 39)
    assert (
        with_noise(dict(request, video_noise=sent, action_noise=sent))["video_noise"]
        is sent
    )


def test_stage_unstage_round_trip_is_exact() -> None:
    buffer = torch.zeros(1 << 20, dtype=torch.uint8)
    tensors = {
        "text": torch.randn(1, 64, 2048).to(torch.bfloat16),
        "mask": torch.ones(1, 64, dtype=torch.bool),
        "ref0": torch.randn(1, 192, 1, 8, 39),
        "empty": torch.zeros(0, 4),
        "proprio": torch.arange(20, dtype=torch.float32).reshape(1, 20),
    }
    layout = stage(buffer, tensors)
    assert layout is not None
    for offset in (entry[3] for entry in layout):
        assert offset % ALIGN == 0
    out = unstage(buffer, layout)
    for name, tensor in tensors.items():
        assert out[name].dtype == tensor.dtype and out[name].shape == tensor.shape
        assert torch.equal(out[name], tensor)
    # The result is a copy: a later write to the buffer does not change it.
    buffer.zero_()
    assert torch.equal(out["ref0"], tensors["ref0"])


def test_stage_refuses_a_request_that_does_not_fit() -> None:
    buffer = torch.zeros(1000, dtype=torch.uint8)
    assert stage(buffer, {"big": torch.zeros(1000, dtype=torch.float32)}) is None


def test_digest_binds_the_call_and_the_prompt_not_the_latents() -> None:
    base = _request()
    digest = request_digest(base)
    assert digest == request_digest(
        dict(base, ref1=base["ref1"] + 1)
    )  # latents are not hashed
    assert digest != request_digest(dict(base, call=8))
    assert digest != request_digest(dict(base, seed=4))
    assert digest != request_digest(dict(base, session="other"))
    other_text = dict(base, text=base["text"] + 1)
    assert digest != request_digest(other_text)


def test_window_refs_are_the_host_cleans_of_the_kept_latent() -> None:
    from praxis.aws_trainium.request import with_window

    latent = torch.randn(1, 192, 13, 8, 39).to(torch.bfloat16)
    cleans = [latent.narrow(-3, k * 6, 6).contiguous() for k in range(2)]
    request = dict(
        _request(depth=2, lat=6),
        latent_key=9,
        latent_total=45,
        latent_lat=6,
        depth=2,
    )
    for name in ("ref1", "ref2", "ref3"):
        request.pop(name, None)
    kept = {9: latent}
    out = with_window(request, kept)
    assert 9 not in kept  # taken once
    for k in range(2):
        assert out[f"ref{k + 1}"].dtype == torch.float32
        assert torch.equal(out[f"ref{k + 1}"], cleans[k].float())
    assert "latent_key" not in out
    with pytest.raises(RuntimeError, match="no longer hold"):
        with_window(request, {})
