"""The Trainium pipeline: praxis robot I/O on the host, the model on Neuron.

:class:`TrainiumPipeline` has the interface of
:class:`praxis.pipeline.PraxisPipeline` that the server and the sessions use.
The robot input and output are the CUDA-free praxis modules
(:mod:`praxis.bimanual`, :mod:`praxis.robot_io`, :mod:`praxis.sampler`):
the canvas, the context window, the proprio and the command decoding are the
praxis code. Only the VAE encode and the sampler run on Neuron
(:class:`praxis.aws_trainium.runtime.NeuronEngine`).

The Neuron sampler is the prepared sampler
(``model.chunk_policy.prepared_sampler``): the trunk of both Euler steps,
then the action-expert cross K/V, then the two action-expert steps. It
implements the ``window_joint`` sampler of the checkpoint for these settings
only (``configs/serve_yam.yaml``): 2 Euler steps, ``t_shift`` 1.0 (the grid
1, 0.5, 0), no text guidance, the video decoder of the last step skipped,
and context depth 0 or 1 (``max_context_chunks`` 0 or 1). Other settings are
refused.

Known numerical differences to the praxis implementation (both BF16 models):

- The Neuron sampler integrates the video state of step 1 in BF16; praxis
  keeps it in FP32.
- The Neuron model runs only the target chunk of the window: the noised
  copy of the history chunk is pruned. The chunk-causal masks make it
  independent of the target, so this changes no value up to rounding.
- Neuron kernels (NKI attention, MoE, VAE convolutions) sum in other orders.

The precompute of the periodic sessions (``precompute: on``) runs the window
encode and the trunk of a prediction one row ahead of it, as the praxis
server does; the prediction then runs only the expert steps.

The noise is the praxis noise: :func:`praxis.sampler.seeded_normal` of the
whole window, and the target chunk is its last 6 latents. Each worker draws
it from the seed (:func:`praxis.aws_trainium.request.request_noise`); the
request does not carry it.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from praxis import bimanual
from praxis.aws_trainium import trace
from praxis.aws_trainium.rig import TrainiumBimanualSession
from praxis.aws_trainium.text import CPUTextEncoder, pad_text
from praxis.checkpoint import model_variant
from praxis.robot_io import NormStats, text_encoder_prompt
from praxis.sampler import (
    check_guidance,
    window_time_grid,
)

logger = logging.getLogger(__name__)

#: The rig of each embodiment: the rig module, its serve session and its
#: default control mode (:data:`praxis.pipeline.RIGS`, bimanual only). The
#: session skips the unused current-frame encode (:mod:`praxis.aws_trainium.rig`).
RIGS = {"bimanual": (bimanual, TrainiumBimanualSession, "none")}

#: The sampler layouts (:data:`praxis.model.LAYOUTS`).
LAYOUTS = ("window_joint",)
#: The depths that the Neuron sampler serves (``prepared_sampler``: MCC1).
SUPPORTED_DEPTHS = (0, 1)
#: The time grid of the Neuron sampler (``contract.TIMESTEPS``).
NEURON_GRID = [1.0, 0.5, 0.0]


@dataclass
class SamplerSettings:
    """Sampler settings of one call: the fields of :class:`praxis.model.SamplerSettings`.

    The defaults are the ``sampler`` block of ``configs/serve_yam.yaml``.
    :func:`check_neuron_sampler` tells which values the Neuron sampler runs.
    """

    num_steps: int = 2
    t_shift: float = 1.0
    solver: str = "euler"
    action_steps: int | None = None
    layout: str = "window_joint"
    cfg_scale: float = 1.0
    cfg_video_scale: float = 1.0
    cfg_batched: bool = False

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {self.layout!r}")
        check_guidance(self.cfg_scale, self.cfg_video_scale)
        if self.solver != "euler":
            raise ValueError("layout='window_joint' needs solver='euler'")
        if self.action_steps not in (None, self.num_steps):
            raise ValueError("layout='window_joint' has no expert-only sub-steps")

    @property
    def guided(self) -> bool:
        """True if text guidance is on (a scale is not 1.0)."""
        return check_guidance(self.cfg_scale, self.cfg_video_scale)

    @classmethod
    def from_config(cls, s: dict) -> SamplerSettings:
        return cls(
            num_steps=int(s["num_steps"]),
            t_shift=float(s["t_shift"]),
            solver=str(s["solver"]),
            action_steps=s.get("action_steps"),
            layout=str(s.get("layout", "window_joint")),
            cfg_scale=float(s.get("cfg_scale", 1.0)),
            cfg_video_scale=float(s.get("cfg_video_scale", 1.0)),
            cfg_batched=bool(s.get("cfg_batched", False)),
        )


def check_neuron_sampler(settings: SamplerSettings, max_context_chunks: int) -> None:
    """Refuse the settings that the Neuron sampler does not implement."""
    problems = []
    if settings.layout != "window_joint":
        problems.append(f"layout {settings.layout!r} (Neuron: window_joint)")
    grid = window_time_grid(settings.num_steps, settings.t_shift)
    if grid != NEURON_GRID:
        problems.append(
            f"num_steps {settings.num_steps} with t_shift {settings.t_shift} gives the grid"
            f" {grid} (Neuron: {NEURON_GRID}, num_steps 2 and t_shift 1.0)"
        )
    if settings.guided:
        problems.append("text guidance (Neuron: cfg_scale 1.0 and cfg_video_scale 1.0)")
    if not 0 <= int(max_context_chunks) <= max(SUPPORTED_DEPTHS):
        problems.append(f"max_context_chunks {max_context_chunks} (Neuron: 0 or 1)")
    if problems:
        raise ValueError("The Neuron sampler does not run " + "; ".join(problems))


@dataclass
class StepResult:
    """Outputs of one policy call (:class:`praxis.pipeline.StepResult`)."""

    commands: list[dict]
    action_rows_norm: np.ndarray
    action_rel: np.ndarray
    pred_video_latent: Tensor | None
    pred_action_norm: Tensor
    depth: int
    seed: int
    prompt: str
    inputs: dict = field(default_factory=dict)


def canvas_frames(clip: Tensor) -> Tensor:
    """Turn a praxis canvas clip ``(1, 3, T, H, W)`` in [0, 255] into uint8 ``(T, 3, H, W)``.

    :func:`praxis.bimanual.canvas_clip` rounds and clamps each value, so the
    conversion is exact.
    """
    if clip.ndim != 5 or clip.shape[0] != 1 or clip.shape[1] != 3:
        raise ValueError(
            f"Expected a canvas clip (1, 3, T, H, W), got {tuple(clip.shape)}"
        )
    frames = clip[0].permute(1, 0, 2, 3)
    return frames.round().clamp(0, 255).to(torch.uint8).contiguous()


class NeuronVAE:
    """The VAE encoder of the pipeline: ``encode`` runs on the Neuron workers."""

    norm_block_c = None
    fused_encoder = None

    def __init__(self, engine) -> None:
        self.engine = engine

    def encode(self, clip: Tensor) -> Tensor:
        """Encode a canvas clip ``(1, 3, T, 256, 1248)``; return ``(1, 192, T', 8, 39)`` BF16."""
        return self.engine.encode(canvas_frames(clip.detach().cpu()))

    def stream(self, n_frames: int) -> NeuronStreamEncode | None:
        """Return a streamed encode of a window of ``n_frames`` rows, or None.

        None when the engine has no streamed encode, or for a window that is
        not 21, 45 or 69 rows: the caller then encodes the whole window.
        """
        if not hasattr(self.engine, "stream_ingest") or n_frames not in (21, 45, 69):
            return None
        return NeuronStreamEncode(self.engine, n_frames)


class NeuronStreamEncode:
    """:meth:`NeuronVAE.encode` of a window whose rows arrive one at a time.

    The Neuron counterpart of :class:`praxis.vae.StreamEncode`, with its
    interface (``add``, ``done``, ``latent``). Each row goes to the workers
    as it is added (:meth:`NeuronEngine.stream_ingest`), and they encode each
    causal group as soon as its rows are in: the first row alone, then 4
    rows. The last row is kept until :meth:`latent`, which encodes the last
    group (:meth:`NeuronEngine.stream_complete`). The worker runs the groups
    of the encode of the whole window in the same order, so the latent has
    its bits.

    When the workers no longer hold the stream (a worker keeps a few streams
    and ends the oldest), :meth:`latent` encodes the kept rows of the whole
    window with :meth:`NeuronEngine.encode`: the latent is the same, only
    later.
    """

    def __init__(self, engine, n_frames: int) -> None:
        self.engine = engine
        self.n = int(n_frames)
        self.key = engine.stream_key()
        self.rows: list[Tensor] = []
        self.lost = False
        self.closed = False
        # True once the workers have kept the window latents under the key.
        self.kept = False

    @property
    def done(self) -> bool:
        return len(self.rows) == self.n

    @property
    def window(self) -> tuple[int, int] | None:
        """``(key, total)`` of the window latents the workers keep, or None."""
        return (self.key, self.n) if self.kept else None

    def add(self, frame: Tensor) -> None:
        """Add the next row, a canvas clip ``(1, 3, 1, 256, 1248)``."""
        if self.closed or self.done:
            raise RuntimeError("the window of this stream is complete")
        row = canvas_frames(frame.detach().cpu())
        if row.shape[0] != 1:
            raise ValueError(f"add takes one row, not {row.shape[0]}")
        self.rows.append(row)
        if len(self.rows) < self.n and not self.lost:
            first = len(self.rows) == 1
            if not self.engine.stream_ingest(self.key, self.n, row, first=first):
                self.lost = True

    def latent(self) -> Tensor:
        """Return the latent of the window, ``(1, 192, T', 8, 39)`` BF16."""
        if not self.done:
            raise RuntimeError(f"the window has {len(self.rows)} of {self.n} rows")
        self.closed = True
        if not self.lost:
            latent = self.engine.stream_complete(self.key, self.n, self.rows[-1])
            if latent is not None:
                self.kept = True
                return latent
            self.lost = True
        logger.warning(
            "streamed encode %d lost: the window is encoded at once", self.key
        )
        return self.engine.encode(torch.cat(self.rows, dim=0))

    def close(self) -> None:
        """End the stream in the workers, if it is still open."""
        if self.closed:
            return
        self.closed = True
        if self.rows and not self.lost:
            try:
                self.engine.stream_drop(self.key, self.n)
            except Exception:
                logger.warning(
                    "streamed encode %d: drop failed", self.key, exc_info=True
                )


class NeuronPolicy:
    """The backbone and the action expert on Neuron (:class:`praxis.model.PraxisPolicy` calls)."""

    supports_context_cache = True
    routed_quantization: dict = {}  # noqa: RUF012

    def __init__(self, engine, config: dict) -> None:
        self.engine = engine
        self.config = config
        self.device = torch.device("cpu")
        self.dtype = torch.bfloat16
        self._calls = 0
        self._lock = threading.Lock()

    def _request(
        self,
        text: Tensor,
        anchor: Tensor,
        cleans: list[Tensor],
        seed: int,
        settings,
        window: tuple[int, int, int] | None = None,
    ) -> tuple[int, dict]:
        """The Neuron inputs of one call, without the proprio: text, references, noise."""
        d = len(cleans)
        check_neuron_sampler(settings, d)
        lat = int(self.config["chunking"]["latents_per_chunk"])
        a_dim = int(self.config["action_expert"]["action_patch_dim"])
        padded, mask, length = pad_text(text.detach().cpu(), self.engine.text_capacity)
        mask_fields = dict(text_mask=mask, text_valid_length=length)
        if not getattr(self.engine, "padded_text", True):
            if length != self.engine.text_capacity:
                raise ValueError(
                    f"The prompt has {length} tokens; this policy is compiled for exactly"
                    f" {self.engine.text_capacity} (padded_text off)"
                )
            mask_fields = dict(text_mask=None, text_valid_length=None)
        refs = {"ref0": anchor.detach().cpu().float().contiguous()}
        if window is None:
            for i, clean in enumerate(cleans):
                refs[f"ref{i + 1}"] = clean.detach().cpu().float().contiguous()
        else:
            # The workers keep the window latents: they cut the cleans themselves.
            key, total, lat = window
            refs.update(
                latent_key=int(key), latent_total=int(total), latent_lat=int(lat)
            )
        with self._lock:
            call = self._calls
            self._calls += 1
        # The workers draw the noise from seed, lat and a_dim (request.request_noise).
        return d, dict(
            text=padded,
            **mask_fields,
            lat=lat,
            a_dim=a_dim,
            session="praxis-trainium",
            call=call,
            seed=int(seed),
            **refs,
        )

    @staticmethod
    def _proprio(proprio_all: Tensor, d: int) -> Tensor:
        pro = proprio_all if proprio_all.ndim == 3 else proprio_all[None]
        if pro.shape[:2] != (1, d + 1):
            raise ValueError(f"proprio_all {tuple(pro.shape)} for {d + 1} chunks")
        return pro[0].detach().cpu().float().contiguous()

    @torch.no_grad()
    def sample_window_joint(
        self,
        text: Tensor,
        text_uncond: Tensor | None,
        anchor: Tensor,
        cleans: list[Tensor],
        proprio_all: Tensor,
        seed: int,
        settings: SamplerSettings,
        skip_last_video: bool | None = None,
        **_ignored,
    ) -> tuple[None, Tensor]:
        """Sample one chunk; return ``(None, actions (1, 6, 80) float32)``.

        The arguments are those of :meth:`praxis.model.PraxisPolicy.sample_window_joint`.
        The video of the last step is never decoded, so the video is None.
        """
        d, request = self._request(text, anchor, cleans, seed, settings)
        proprio = self._proprio(proprio_all, d)
        return None, self.engine.sample(d, proprio=proprio, **request)

    @torch.no_grad()
    def plan_window_joint(
        self,
        text: Tensor,
        text_uncond: Tensor | None,
        anchor: Tensor,
        cleans: list[Tensor],
        seed: int,
        settings: SamplerSettings,
        skip_last_video: bool | None = None,
        window: tuple[int, int, int] | None = None,
        **_ignored,
    ) -> TrunkPlan:
        """Start the trunk of a call ahead of it (:meth:`praxis.model.PraxisPolicy.plan_window_joint`).

        The Neuron workers run both trunk steps and the expert cross K/V and
        keep the plan; the call returns before they finish.
        """
        d = len(cleans)
        # A window the workers of this depth hold is referred to by key; the
        # cleans stay in the TrunkPlan for the host's match check.
        held = window is not None and self.engine.holds_window(window, d)
        d, request = self._request(
            text, anchor, cleans, seed, settings, window=window if held else None
        )
        digest = self.engine.plan(d, **request)
        return TrunkPlan(
            policy=self,
            depth=d,
            text=text,
            text_uncond=text_uncond,
            anchor=anchor,
            cleans=list(cleans),
            seed=int(seed),
            settings=settings,
            identity=dict(
                session=request["session"],
                call=request["call"],
                seed=request["seed"],
                digest=digest,
            ),
        )

    @torch.no_grad()
    def finish_window_joint(
        self, plan: TrunkPlan, proprio_all: Tensor
    ) -> tuple[None, Tensor]:
        """Run the expert steps of a plan with the call's proprio; return ``(None, actions)``."""
        if plan.policy is not self or plan.used:
            raise ValueError("finish_window_joint needs an unused plan of this policy")
        plan.used = True
        proprio = self._proprio(proprio_all, plan.depth)
        return None, self.engine.finish(
            plan.depth, proprio=proprio, identity=plan.identity
        )

    def drop_plan(self, plan: TrunkPlan) -> None:
        """Discard the workers' copy of an unused plan."""
        if not plan.used:
            plan.used = True
            self.engine.drop(plan.depth)


@dataclass
class TrunkPlan:
    """The trunk of one call run ahead of it (:class:`praxis.model.TrunkPlan`).

    The Neuron workers hold the trunk contexts and the expert cross K/V; this
    object holds the inputs, so a call uses the plan only when its own
    inputs are equal (:meth:`matches`).
    """

    policy: NeuronPolicy
    depth: int
    text: Tensor
    text_uncond: Tensor | None
    anchor: Tensor
    cleans: list[Tensor]
    seed: int
    settings: SamplerSettings
    identity: dict
    used: bool = False

    def matches(
        self,
        text: Tensor,
        text_uncond: Tensor | None,
        anchor: Tensor,
        cleans: list[Tensor],
        seed: int,
        settings: SamplerSettings,
    ) -> bool:
        """True if a call with these inputs gives the same trunk passes."""

        def same(a: Tensor | None, b: Tensor | None) -> bool:
            if a is None or b is None:
                return a is None and b is None
            return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)

        return (
            not self.used
            and int(seed) == self.seed
            and settings == self.settings
            and same(text, self.text)
            and same(text_uncond, self.text_uncond)
            and same(anchor, self.anchor)
            and len(cleans) == len(self.cleans)
            and all(same(a, b) for a, b in zip(cleans, self.cleans, strict=True))
        )


class TrainiumPipeline:
    """Load the model parts once and open sessions on them.

    The interface is the part of :class:`praxis.pipeline.PraxisPipeline` that
    the server uses. ``engine`` is a started
    :class:`praxis.aws_trainium.runtime.NeuronEngine` (or a stand-in with its
    ``encode``, ``sample``, ``text_capacity`` and ``depths``).
    """

    def __init__(
        self,
        checkpoint: str | Path,
        text_encoder: str | Path | None,
        engine,
        sampler: SamplerSettings | None = None,
        text: object | None = None,
    ) -> None:
        from praxis.aws_trainium.checkpoint import PraxisCheckpoint, validate_config

        self.device = torch.device("cpu")
        ckpt = PraxisCheckpoint.open(checkpoint)
        validate_config(ckpt.config)
        self.engine = engine
        self.policy = NeuronPolicy(engine, ckpt.config)
        self.vae = NeuronVAE(engine)
        self.text = text if text is not None else CPUTextEncoder(text_encoder)
        self.sampler = sampler or SamplerSettings()
        self.embodiment = str(ckpt.config["embodiment"])
        self.variant = model_variant(ckpt.config)
        norm = ckpt.config["normalization"]
        self.stats = NormStats(
            action_q01=np.asarray(norm["action_q01"], dtype=np.float32),
            action_q99=np.asarray(norm["action_q99"], dtype=np.float32),
            proprio_mean=np.asarray(norm["proprio_mean"], dtype=np.float32),
            proprio_std=np.asarray(norm["proprio_std"], dtype=np.float32),
        )
        self._text_cache: dict[str, Tensor] = {}
        self._text_lock = threading.Lock()

    def encode_text(self, prompt: str) -> Tensor:
        with self._text_lock:
            if prompt not in self._text_cache:
                self._text_cache[prompt] = self.text.encode([prompt])[0].detach().cpu()
            return self._text_cache[prompt]

    def encode_uncond_text(self) -> Tensor:
        return self.encode_text(self.variant.blank_caption)

    def session(
        self,
        prompt: str = "",
        seed: int = 0,
        max_context_chunks: int = 1,
        control_mode: str | None = None,
        exec_horizon: int | None = 24,
        sampler: SamplerSettings | None = None,
        skip_last_video: bool = False,
        precompute: bool = False,
        rig_options: dict | None = None,
    ) -> Session:
        """Open a session for one robot episode (:meth:`PraxisPipeline.session`)."""
        return Session(
            self,
            prompt,
            seed,
            max_context_chunks,
            control_mode=control_mode,
            exec_horizon=exec_horizon,
            sampler=sampler,
            skip_last_video=skip_last_video,
            precompute=precompute,
            rig_options=rig_options,
        )

    def close(self) -> None:
        close = getattr(self.engine, "close", None)
        if close is not None:
            close()


class EncodeMemo:
    """The encode of a rig session, with latents of the next call made ahead.

    A copy of :class:`praxis.pipeline.EncodeMemo`. A call gets a kept latent
    only for a clip equal to the kept clip (same shape, dtype and device,
    ``torch.equal``). Any other clip is encoded.
    """

    def __init__(self, encode) -> None:
        self.encode = encode
        self.hits = 0
        self._kept: list[tuple[Tensor, Tensor]] = []

    def __call__(self, clip: Tensor) -> Tensor:
        for kept, latent in self._kept:
            if (
                kept.shape == clip.shape
                and kept.dtype == clip.dtype
                and kept.device == clip.device
                and torch.equal(kept, clip)
            ):
                self.hits += 1
                return latent
        return self.encode(clip)

    def put(self, clip: Tensor, latent: Tensor) -> None:
        """Keep ``latent``, the encode of ``clip``, for the next call."""
        self._kept.append((clip, latent))

    def store(self, clip: Tensor) -> Tensor:
        """Encode ``clip`` now and keep its latent for the next call."""
        latent = self.encode(clip)
        self.put(clip, latent)
        return latent

    def clear(self) -> None:
        self._kept = []
        self.hits = 0


class Session:
    """The context state of one robot episode (:class:`praxis.pipeline.Session`).

    The rig state machine is :class:`praxis.aws_trainium.rig.TrainiumBimanualSession`
    (:class:`praxis.bimanual.BimanualServeSession` without the unused
    current-frame encode).
    The Neuron sampler always skips the video decoder of the last step, so
    ``skip_last_video=False`` is refused.

    ``precompute=True`` lets the server run the window encode and the trunk
    of the next call ahead of it (:meth:`plan`,
    :mod:`praxis.aws_trainium.serve.precompute`). The call then runs only the
    expert steps, on the Neuron plan, when its inputs equal the plan's.
    """

    pair_cfg = False
    ctx_cache = True
    overlap_expert = False

    def __init__(
        self,
        pipeline: TrainiumPipeline,
        prompt: str = "",
        seed: int = 0,
        max_context_chunks: int = 1,
        control_mode: str | None = None,
        exec_horizon: int | None = 24,
        sampler: SamplerSettings | None = None,
        skip_last_video: bool = False,
        precompute: bool = False,
        rig_options: dict | None = None,
    ) -> None:
        self.pipe = pipeline
        self.sampler = sampler or pipeline.sampler
        if not skip_last_video:
            raise ValueError(
                "The Neuron sampler skips the video decoder of the last step; open the"
                " session with skip_last_video=True (skip_video_decoder: on)"
            )
        check_neuron_sampler(self.sampler, max_context_chunks)
        self.skip_last_video = True
        self.seed = int(seed)
        config = pipeline.policy.config
        embodiment = str(config.get("embodiment"))
        if embodiment not in RIGS:
            raise ValueError(
                f"The Trainium pipeline serves {sorted(RIGS)}, not {embodiment!r}"
            )
        rig, session_cls, default_mode = RIGS[embodiment]
        if control_mode is None:
            control_mode = default_mode
        if rig_options:
            raise ValueError(
                f"rig_options {sorted(rig_options)} are not settings of the {embodiment} rig"
            )
        variant = model_variant(config)
        self.state = session_cls(
            encode=pipeline.vae.encode,
            stats=pipeline.stats,
            device=pipeline.device,
            prompt=prompt,
            max_context_chunks=max_context_chunks,
            fps=float(config["chunking"].get("grid_hz", rig.FPS)),
            dims=rig.q99_dims(config),
            control_mode=control_mode,
            exec_horizon=exec_horizon,
            n_chunks=int(config["chunking"].get("n_chunks", rig.N_CHUNKS)),
            tile_size=variant.tile_size,
            aspect_tol=variant.aspect_tol,
            antialias=variant.antialias,
        )
        self.timings: dict[str, float] = {}
        # The trunk of the next call, run ahead of it (plan), and the encode
        # that serves its stored latents.
        self._plan: TrunkPlan | None = None
        self.memo: EncodeMemo | None = None
        # "hit" when the last call used its plan, "miss" when its inputs
        # differed from the plan's, None without a plan.
        self.plan_result: str | None = None
        self.memo_hits = 0
        if precompute:
            self.memo = EncodeMemo(self.state.encode)
            self.state.encode = self.memo

    @property
    def has_plan(self) -> bool:
        return self._plan is not None

    def drop_plan(self) -> None:
        """Drop the plan of the next call and the latents kept for it."""
        plan, self._plan = self._plan, None
        if plan is not None:
            self.pipe.policy.drop_plan(plan)
        if self.memo is not None:
            self.memo.clear()

    @torch.inference_mode()
    def plan(
        self,
        anchor: Tensor,
        cleans: list[Tensor],
        prompt: str,
        skip_last_video: bool | None = None,
        window: tuple[int, int, int] | None = None,
    ) -> None:
        """Start the trunk of the next call now, on ``anchor`` and ``cleans``.

        Needs a session opened with ``precompute=True``. The plan samples with
        ``prompt`` and the seed and the settings of the next call. One plan is
        kept at a time, and every call drops it. The Neuron workers run the
        trunk while the server takes the next samples.
        """
        if self.memo is None:
            raise RuntimeError("plan needs a session opened with precompute")
        old, self._plan = self._plan, None
        if old is not None:
            old.used = True  # the new plan replaces it in the workers
        text = self.pipe.encode_text(text_encoder_prompt(prompt))
        self._plan = self.pipe.policy.plan_window_joint(
            text=text,
            text_uncond=None,
            anchor=anchor,
            cleans=cleans,
            seed=self.seed + self.state.chunk_index,
            settings=self.sampler,
            skip_last_video=True,
            window=window,
        )

    @torch.inference_mode()
    def step(self, obs: dict, executed_rows: int | None = None) -> StepResult:
        """Run one policy call on ``obs`` and return the commands of the chunk."""
        state = self.state
        t0 = time.monotonic()
        if self.memo is None:
            inputs = state.prepare(obs, executed_rows)
            t1 = time.monotonic()
            actions, text = self._sample(inputs)
        else:
            self.plan_result = None
            try:
                inputs = state.prepare(obs, executed_rows)
                t1 = time.monotonic()
                self.memo_hits = self.memo.hits
                actions, text = self._sample(inputs)
            finally:
                self.drop_plan()
        t2 = time.monotonic()
        commands = state.finish(inputs, actions)
        rows, rel = state.decode_actions(inputs, actions)
        t3 = time.monotonic()
        # Host and Neuron time of this call: the rig prepare (canvas, VAE
        # encodes, proprio), the sampler call, and the command decoding.
        self.timings = {
            "prepare_ms": (t1 - t0) * 1e3,
            "sample_ms": (t2 - t1) * 1e3,
            "decode_ms": (t3 - t2) * 1e3,
        }
        trace.RECORDER.add("prepare", "infer", t0, t1)
        trace.RECORDER.add("sample", "infer", t1, t2)
        trace.RECORDER.add("decode", "infer", t2, t3)
        return StepResult(
            commands=commands,
            action_rows_norm=rows,
            action_rel=rel,
            pred_video_latent=None,
            pred_action_norm=actions,
            depth=inputs.depth,
            seed=self.seed + inputs.chunk_index,
            prompt=inputs.prompt,
            inputs={
                "text_embedding": text,
                "anchor": inputs.anchor,
                "cleans": inputs.cleans,
                "proprio": inputs.proprio,
                "proprio_all": inputs.proprio_all,
                "boundary_poses": inputs.boundary_poses,
                "pose_now": inputs.pose_now,
            },
        )

    def _sample(self, inputs) -> tuple[Tensor, Tensor]:
        """Sample one chunk; a plan whose inputs equal the call's gives the trunk."""
        text = self.pipe.encode_text(inputs.prompt)
        seed = self.seed + inputs.chunk_index
        plan, self._plan = self._plan, None
        if plan is not None:
            if plan.matches(
                text, None, inputs.anchor, inputs.cleans, seed, self.sampler
            ):
                self.plan_result = "hit"
                _video, actions = self.pipe.policy.finish_window_joint(
                    plan, inputs.proprio_all
                )
                return actions, text
            self.plan_result = "miss"
            # The sample below replaces the plan in the workers.
            plan.used = True
        _video, actions = self.pipe.policy.sample_window_joint(
            text=text,
            text_uncond=None,
            anchor=inputs.anchor,
            cleans=inputs.cleans,
            proprio_all=inputs.proprio_all,
            seed=seed,
            settings=self.sampler,
            skip_last_video=True,
        )
        return actions, text


def replace_sampler(settings: SamplerSettings, **changes) -> SamplerSettings:
    """``dataclasses.replace`` for the sampler settings."""
    return dataclasses.replace(settings, **changes)


__all__ = [
    "RIGS",
    "NeuronPolicy",
    "NeuronVAE",
    "SamplerSettings",
    "Session",
    "StepResult",
    "TrainiumPipeline",
    "check_neuron_sampler",
    "text_encoder_prompt",
]
