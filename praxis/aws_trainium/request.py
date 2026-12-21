"""The requests of the Neuron workers: the noise drawn in the worker, the tensors staged in shared memory.

A plan or a sample used to pickle its tensors (text, the anchor and clean
latents, the video and action noise, the proprio) to each of the 8 workers of
a group. Now the host copies the tensors once into a shared buffer of the
group (:func:`stage`), and each worker reads them from it (:func:`unstage`).
The noise is not sent: each worker draws it from the seed and the shapes with
the CPU generator of the host (:func:`request_noise`), so the draw has the same
bits.

The digest of a plan (:func:`request_digest`) binds it with the call's
identifiers (session, call, seed) and the prompt (the text tensor), not with
the latents: the host's ``TrunkPlan.matches`` compares the latents before a
plan is used.
"""

from __future__ import annotations

import hashlib

import torch
from torch import Tensor

from praxis.sampler import ACTION_SALT, VIDEO_SALT, seeded_normal

# Each tensor starts on a multiple of this many bytes in the staging buffer.
ALIGN = 64


def request_noise(request: dict) -> tuple[Tensor, Tensor]:
    """Return ``(video_noise, action_noise)`` of a request, drawn from its seed.

    The shapes come from the request: ``ref0`` (the anchor, ``(1, c, T, h, w)``),
    the count of ``ref`` tensors (``d + 1`` chunks), and the ints ``lat`` (the
    latents of a chunk) and ``a_dim`` (the action patch dim). These are the
    draws of :meth:`praxis.pipeline.NeuronPolicy._request` before the change:
    the full noise, then its last ``lat`` latents.
    """
    anchor = request["ref0"]
    kk = sum(1 for key in request if key.startswith("ref") and key[3:].isdigit())
    lat = int(request["lat"])
    a_dim = int(request["a_dim"])
    c, h, w = anchor.shape[1], anchor.shape[3], anchor.shape[4]
    seed = int(request["seed"])
    noise_v = seeded_normal((1, c, kk * lat, h, w), seed, VIDEO_SALT)
    noise_a = seeded_normal((kk * lat, a_dim), seed, ACTION_SALT)
    return (
        noise_v[:, :, -lat:].contiguous(),
        noise_a[-lat:][None].contiguous(),
    )


def with_noise(request: dict) -> dict:
    """Return the request with ``video_noise`` and ``action_noise`` (drawn here if absent)."""
    if "video_noise" in request:
        return request
    video, action = request_noise(request)
    return dict(request, video_noise=video, action_noise=action)


def request_digest(request: dict) -> str:
    """Return the SHA256 that binds a prepared plan to the call that it serves.

    It hashes the text tensor (the prompt), the lengths and the call's
    identifiers: session, call, seed. The latents are not hashed: they are
    large, and the plan is used only when the host's ``TrunkPlan.matches``
    finds its inputs equal.
    """
    h = hashlib.sha256()
    text = request.get("text")
    if isinstance(text, Tensor):
        h.update(
            text.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        )
    refs = sorted(key for key in request if key.startswith("ref") and key[3:].isdigit())
    h.update(
        repr(
            (
                request.get("session"),
                request.get("call"),
                request.get("seed"),
                request.get("lat"),
                request.get("a_dim"),
                request.get("text_valid_length"),
                request.get("latent_key"),
                request.get("latent_total"),
                request.get("latent_lat"),
                [tuple(request[key].shape) for key in refs],
            )
        ).encode()
    )
    return h.hexdigest()


def with_window(request: dict, kept: dict) -> dict:
    """Return the request with its clean latents cut from the kept window latents.

    A plan that refers to a window (``latent_key``, ``latent_total``,
    ``latent_lat``) gets ``ref1`` .. ``ref<depth>``: the window latent cut into
    chunks of ``latent_lat`` latents, in fp32 (the host's cast). The window is
    taken out of ``kept``, the worker's table of window latents. A request
    without a window is returned as it is.
    """
    if "latent_key" not in request:
        return request
    key = int(request["latent_key"])
    if key not in kept:
        raise RuntimeError(f"the workers no longer hold the window latents {key}")
    latent = kept.pop(key)
    lat = int(request["latent_lat"])
    depth = int(request["depth"])
    refs = {
        f"ref{k + 1}": latent.narrow(-3, k * lat, lat).contiguous().float()
        for k in range(depth)
    }
    base = {
        k: v
        for k, v in request.items()
        if k not in ("latent_key", "latent_total", "latent_lat")
    }
    return dict(base, **refs)


def stage(view: Tensor, tensors: dict[str, Tensor]) -> list | None:
    """Copy ``tensors`` into the uint8 buffer ``view``; return their layout.

    The layout is a list of ``(name, dtype, shape, offset, nbytes)``. Returns
    None when they do not fit: the caller then sends them pickled.
    """
    layout: list = []
    offset = 0
    for name, tensor in tensors.items():
        flat = tensor.detach().contiguous().reshape(-1)
        nbytes = flat.numel() * flat.element_size()
        if offset + nbytes > view.numel():
            return None
        if nbytes:
            view[offset : offset + nbytes].copy_(flat.view(torch.uint8))
        layout.append((name, str(tensor.dtype), tuple(tensor.shape), offset, nbytes))
        offset = -(-(offset + nbytes) // ALIGN) * ALIGN
    return layout


def unstage(view: Tensor, layout: list) -> dict[str, Tensor]:
    """Return the tensors of a staged ``layout``, copied out of ``view``."""
    out: dict[str, Tensor] = {}
    for name, dtype_name, shape, offset, nbytes in layout:
        dtype = getattr(torch, dtype_name.removeprefix("torch."))
        if nbytes:
            raw = view[offset : offset + nbytes]
            out[name] = raw.view(dtype).reshape(shape).clone()
        else:
            out[name] = torch.empty(shape, dtype=dtype)
    return out
