"""Stand-ins for the Neuron engine and the text encoder (CPU only, no weights)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from praxis.aws_trainium.request import with_noise, with_window

ROOT = Path(__file__).resolve().parents[3]
YAM_CONFIG = ROOT / "tests" / "data" / "praxis-1-yam.json"


class FakeEngine:
    """The interface of :class:`praxis.aws_trainium.runtime.NeuronEngine`, on the CPU.

    ``encode`` pools the canvas to the latent grid. ``sample`` returns actions
    that depend on every input of the call, so a test sees a changed input.
    """

    def __init__(
        self, text_capacity: int = 64, depths: tuple[int, ...] = (0, 1)
    ) -> None:
        self.text_capacity = text_capacity
        self.depths = depths
        self.encodes: list[int] = []
        self.samples: list[dict] = []
        self.timings: dict[str, float] = {}
        self.closed = False
        self.held: dict[int, dict] = {}
        self.plans: list[dict] = []
        self.finishes = 0
        self.drops = 0
        # The streamed encodes: the rows of each live stream, and each
        # operation as (op, key, rows).
        self.streams: dict[int, list[torch.Tensor]] = {}
        self.stream_ops: list[tuple[str, int, int]] = []
        self._keys = 0
        # The window latents the workers keep, by key (as worker.py ``kept``).
        self.kept: dict[int, torch.Tensor] = {}

    def stream_key(self) -> int:
        self._keys += 1
        return self._keys

    def stream_ingest(
        self, key: int, total: int, frames: torch.Tensor, *, first: bool
    ) -> bool:
        assert frames.dtype == torch.uint8 and tuple(frames.shape[1:]) == (3, 256, 1248)
        self.stream_ops.append(("ingest", key, int(frames.shape[0])))
        if first:
            self.streams[key] = []
        rows = self.streams.get(key)
        if rows is None:
            return False
        rows.append(frames.clone())
        assert sum(len(r) for r in rows) < total
        return True

    def stream_complete(
        self, key: int, total: int, frame: torch.Tensor
    ) -> torch.Tensor | None:
        self.stream_ops.append(("complete", key, int(frame.shape[0])))
        rows = self.streams.pop(key, [] if total == 1 else None)
        if rows is None or sum(len(r) for r in rows) != total - 1:
            return None
        # One encode of the whole window: the bits of the workers' stream.
        latent = FakeEngine.encode(self, torch.cat([*rows, frame], dim=0))
        self.kept[key] = latent
        return latent

    def holds_window(self, window: tuple[int, int, int], depth: int) -> bool:
        return window[0] in self.kept

    def stream_drop(self, key: int, total: int) -> None:
        self.stream_ops.append(("drop", key, 0))
        self.streams.pop(key, None)

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        assert frames.dtype == torch.uint8 and tuple(frames.shape[1:]) == (3, 256, 1248)
        t = int(frames.shape[0])
        assert t in (1, 21, 45, 69)
        self.encodes.append(t)
        x = frames.float().permute(1, 0, 2, 3)[None] / 255.0  # (1, 3, T, H, W)
        lat_t = 1 + (t - 1) // 4
        pooled = F.adaptive_avg_pool3d(x, (lat_t, 8, 39))  # (1, 3, T', 8, 39)
        return pooled.repeat(1, 64, 1, 1, 1).to(torch.bfloat16)

    def sample(self, depth: int, **request) -> torch.Tensor:
        assert depth in self.depths
        # A worker drops the plan of the depth before it samples (worker.py).
        self.held.pop(depth, None)
        self.samples.append(dict(request, depth=depth))
        return self._actions(depth, request)

    def plan(self, depth: int, **request) -> str:
        assert depth in self.depths
        request = with_window(dict(request, depth=depth), self.kept)
        self.held[depth] = request
        self.plans.append(dict(request, depth=depth))
        return f"{len(self.plans):064x}"

    def finish(
        self, depth: int, *, proprio: torch.Tensor, identity: dict
    ) -> torch.Tensor:
        request = self.held.pop(depth)
        assert (
            identity["call"] == request["call"] and identity["seed"] == request["seed"]
        )
        self.finishes += 1
        return self._actions(depth, dict(request, proprio=proprio))

    def drop(self, depth: int) -> None:
        self.held.pop(depth, None)
        self.drops += 1

    def _actions(self, depth: int, request: dict) -> torch.Tensor:
        # The workers draw the noise from the seed (request.with_noise).
        request = with_noise(request)
        value = (
            request["ref0"].mean()
            + sum(request[f"ref{i + 1}"].mean() for i in range(depth))
            + request["text"].float().mean()
            + request["proprio"][-1].mean()
        )
        base = request["action_noise"].clone()
        return torch.tanh(base * 0.1 + value).float()

    def close(self) -> None:
        self.closed = True


class FakeText:
    """A text encoder: one token per word, a fixed embedding per token."""

    def encode(self, prompts):
        out = []
        for p in prompts:
            words = (p if p.strip() else " ").split() or [" "]
            rows = [torch.full((2048,), (hash(w) % 997) / 997.0) for w in words]
            out.append(torch.stack(rows)[None].to(torch.bfloat16))
        return out


def yam_checkpoint(tmp_path: Path) -> Path:
    """Write a checkpoint directory with the praxis-1-yam config and an empty index."""
    path = tmp_path / "praxis-1-yam"
    path.mkdir()
    (path / "config.json").write_text(YAM_CONFIG.read_text())
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    return path
