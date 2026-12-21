"""The Neuron worker groups of the server process.

A :class:`WorkerGroup` is 8 spawned processes on 8 LNC2 cores (2 trn3 chips,
:mod:`praxis.aws_trainium.worker`). :class:`NeuronEngine` places the served
context depths (0 and 1 for ``max_context_chunks: 1``) on groups by its
``layout``:

- ``shared``: one group serves every depth, on the cores ``core_offsets[0]
  .. core_offsets[0] + WORKERS - 1`` (WORKERS is ``neuron.tp_degree``: 8, or 4 on a trn2.3xlarge). Each worker holds one model per depth on one copy
  of the weights.
- ``per_depth``: one group per depth; group ``i`` takes the cores
  ``core_offsets[i] .. core_offsets[i] + WORKERS - 1``, and each group loads the
  checkpoint. The groups load at the same time.

The server process keeps no Neuron state: it
sends canvas frames through a shared buffer and small tensors through the
pipes, and gets latents and actions back from rank 0.
"""

from __future__ import annotations

import itertools
import logging
import multiprocessing as mp
import threading
import time
import uuid
from multiprocessing.connection import wait
from pathlib import Path

import torch
from torch import Tensor

from praxis.aws_trainium import trace
from praxis.aws_trainium import worker as worker_module
from praxis.aws_trainium.model.contract import POLICY_WORKERS
from praxis.aws_trainium.request import request_digest, stage

logger = logging.getLogger(__name__)

WORKERS = POLICY_WORKERS
FRAME_BYTES = worker_module.MAX_FRAMES * 3 * 256 * 1248
#: The shared buffer of the tensors of one request (text, anchor and clean
#: latents, proprio): one copy for the 8 workers. A request that does not fit
#: is pickled to each worker instead (:meth:`WorkerGroup._envelope`).
STAGING_BYTES = 64 * 1024 * 1024
STARTUP_TIMEOUT_S = 3600
#: The first call of each shape compiles its graphs (minutes on a cold cache).
CALL_TIMEOUT_S = 3600
#: The placements of the depths on worker groups (:class:`NeuronEngine`).
LAYOUTS = ("shared", "per_depth")


class WorkerError(RuntimeError):
    """A worker failed; the group cannot serve another call."""


class WorkerGroup:
    """8 worker processes that serve the context depths ``depths``."""

    def __init__(
        self, *, depths: tuple[int, ...], core_offset: int, config: dict
    ) -> None:
        self.depths = tuple(int(d) for d in depths)
        self.label = "depth " + "-".join(str(d) for d in self.depths)
        self.core_offset = int(core_offset)
        ctx = mp.get_context("spawn")
        self.frames = ctx.RawArray("B", FRAME_BYTES)
        self._frames_view = torch.frombuffer(self.frames, dtype=torch.uint8).reshape(
            worker_module.MAX_FRAMES, *worker_module.FRAME_SHAPE
        )
        self.staging = ctx.RawArray("B", STAGING_BYTES)
        self._staging_view = torch.frombuffer(self.staging, dtype=torch.uint8)
        cache = Path(config["cache"])
        cache.mkdir(parents=True, exist_ok=True)
        tag = "-".join(str(d) for d in self.depths)
        rendezvous = cache / f"rendezvous-depth{tag}-{uuid.uuid4().hex}"
        self.config = dict(
            config,
            geometry=dict(height=8, width=39, text_tokens=int(config["text_capacity"])),
            depths=list(self.depths),
            core_offset=self.core_offset,
            rendezvous=rendezvous.as_uri(),
        )
        self._rendezvous = rendezvous
        self.connections, self.processes = [], []
        self.ready: dict[int, dict] = {}
        self.failed: str | None = None
        self._ids = 0
        self.last_phases: dict[str, float] = {}
        self._pending: tuple[int, float, str] | None = None
        self.last_pending_seconds = 0.0
        self.last_pending_wait = 0.0
        self._lock = threading.RLock()
        for rank in range(WORKERS):
            parent, child = ctx.Pipe()
            process = ctx.Process(
                target=worker_module.main,
                args=(rank, child, self.config, self.frames, self.staging),
                name=f"praxis-trn-d{tag}-r{rank}",
                daemon=True,
            )
            process.start()
            child.close()
            self.connections.append(parent)
            self.processes.append(process)

    def _collect(
        self, kind: str, ident=None, timeout: float = CALL_TIMEOUT_S
    ) -> dict[int, dict]:
        pending = {c: r for r, c in enumerate(self.connections)}
        results: dict[int, dict] = {}
        deadline = time.monotonic() + timeout
        while pending:
            left = deadline - time.monotonic()
            if left <= 0:
                self.failed = f"{self.label}: timed out waiting for {kind}"
                raise WorkerError(self.failed)
            for conn in wait(list(pending), timeout=min(1.0, left)):
                rank = pending.pop(conn)
                try:
                    value = conn.recv()
                except EOFError:
                    self.failed = f"{self.label} rank {rank}: the worker exited"
                    raise WorkerError(self.failed) from None
                if value.get("kind") == "error":
                    self.failed = f"{self.label} rank {rank} failed:\n{value['error']}"
                    raise WorkerError(self.failed)
                if value.get("kind") != kind or (
                    ident is not None and value.get("id") != ident
                ):
                    self.failed = f"{self.label} rank {rank}: unexpected answer {value.get('kind')}"
                    raise WorkerError(self.failed)
                results[rank] = value
            for conn, rank in list(pending.items()):
                if self.processes[rank].exitcode is not None and not conn.poll():
                    self.failed = (
                        f"{self.label} rank {rank}: exited with code"
                        f" {self.processes[rank].exitcode}"
                    )
                    raise WorkerError(self.failed)
        return results

    def wait_ready(self, timeout: float = STARTUP_TIMEOUT_S) -> dict[int, dict]:
        self.ready = self._collect("ready", timeout=timeout)
        return self.ready

    def _envelope(self, op: str, payload: dict) -> dict:
        """Return the request of ``op``: its tensors in the staging buffer, the rest pickled.

        Called after :meth:`wait`, so the workers have finished the previous
        operation and no longer read the buffer.
        """
        tensors = {k: v for k, v in payload.items() if isinstance(v, Tensor)}
        rest = {k: v for k, v in payload.items() if not isinstance(v, Tensor)}
        if tensors:
            layout = stage(self._staging_view, tensors)
            if layout is None:
                rest.update(tensors)
            else:
                rest["staged"] = layout
        return dict(op=op, id=self._ids, **rest)

    def submit(self, op: str, **payload) -> int:
        """Send one operation to all 8 workers without waiting; return its id.

        The next :meth:`call` or :meth:`wait` collects its answer first.
        """
        with self._lock:
            self.wait()
            t0 = time.monotonic()
            self._ids += 1
            request = self._envelope(op, payload)
            request["sent"] = time.monotonic()
            for conn in self.connections:
                conn.send(request)
            self._pending = (self._ids, time.monotonic(), op)
            trace.RECORDER.add("submit " + op, "infer", t0, time.monotonic())
            return self._ids

    def wait(self) -> dict[int, dict] | None:
        """Collect the answer of the submitted operation, if one is pending."""
        with self._lock:
            if self.failed:
                raise WorkerError(self.failed)
            if self._pending is None:
                return None
            ident, started, op = self._pending
            self._pending = None
            t0 = time.monotonic()
            results = self._collect("result", ident)
            t1 = time.monotonic()
            self.last_pending_seconds = max(r["seconds"] for r in results.values())
            self.last_pending_wait = t1 - started
            self.last_phases = results[0].get("phases") or {}
            # The wait of the caller for the submitted operation to end.
            trace.RECORDER.add("wait " + op, "infer", t0, t1)
            trace.RECORDER.extend(results[0].get("events"))
            return results

    def call(self, op: str, **payload) -> tuple[object, float]:
        """Run one operation on all 8 workers; return rank 0's value and the max seconds."""
        with self._lock:
            self.wait()
            t0 = time.monotonic()
            self._ids += 1
            request = self._envelope(op, payload)
            request["sent"] = time.monotonic()
            for conn in self.connections:
                conn.send(request)
            results = self._collect("result", self._ids)
            self.last_phases = results[0].get("phases") or {}
            trace.RECORDER.add("call " + op, "infer", t0, time.monotonic())
            trace.RECORDER.extend(results[0].get("events"))
            return results[0]["value"], max(r["seconds"] for r in results.values())

    def encode(self, frames: Tensor) -> tuple[Tensor, float]:
        """VAE-encode ``frames`` uint8 ``(T, 3, 256, 1248)``; return BF16 latents."""
        count = int(frames.shape[0])
        with self._lock:
            self._frames_view[:count].copy_(frames)
            return self.call("encode", frames=count)

    def stream(
        self, op: str, frames: Tensor | None = None, **payload
    ) -> tuple[object, float]:
        """Run one ``stream_*`` operation, with ``frames`` in the shared buffer.

        As :meth:`encode`, the call waits for the answer: the workers copy the
        rows out of the buffer before they answer, and no operation that runs
        without a wait (``plan``) reads the buffer.
        """
        with self._lock:
            count = 0
            if frames is not None:
                count = int(frames.shape[0])
                self._frames_view[:count].copy_(frames)
            return self.call(op, frames=count, **payload)

    def close(self) -> None:
        try:
            if not self.failed:
                self.wait()
                for conn in self.connections:
                    conn.send({"op": "stop"})
                self._collect("stopped", timeout=60)
        except BaseException as error:
            logger.warning("%s workers did not stop cleanly: %s", self.label, error)
        finally:
            for p in self.processes:
                p.join(timeout=10)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=10)
            self._rendezvous.unlink(missing_ok=True)


class NeuronEngine:
    """The Neuron policy and VAE of one server, on the worker groups of ``layout``."""

    def __init__(
        self,
        *,
        checkpoint: str | Path,
        vae_weights: str | Path,
        cache: str | Path,
        platform_target: str,
        text_capacity: int,
        depths: tuple[int, ...] = (0, 1),
        core_offsets: tuple[int, ...] = (0, WORKERS),
        padded_text: bool = True,
        text_key_pack: bool = True,
        layout: str = "shared",
        features: dict | None = None,
    ) -> None:
        if layout not in LAYOUTS:
            raise ValueError(f"Unknown layout {layout!r}; known: {LAYOUTS}")
        depths = tuple(int(d) for d in depths)
        if not depths:
            raise ValueError("Serve at least one depth")
        if layout == "per_depth" and len(core_offsets) < len(depths):
            raise ValueError("Give one core offset per served depth")
        self.layout = layout
        from praxis.aws_trainium.mxfp8 import routed_format

        self.routed_format = routed_format(checkpoint)
        if self.routed_format == "mxfp8" and platform_target != "trn3":
            raise ValueError(
                "MXFP8 routed experts run on trn3 only (the nkilib MX kernels)"
            )
        config = dict(
            routed_format=self.routed_format,
            checkpoint=str(Path(checkpoint).expanduser().resolve()),
            vae=str(Path(vae_weights).expanduser().resolve()),
            cache=str(Path(cache).expanduser().resolve()),
            platform_target=platform_target,
            text_capacity=int(text_capacity),
            padded_text=bool(padded_text),
            text_key_pack=bool(text_key_pack),
            # contract.ENABLED_FEATURES values (serve.config.feature_overrides);
            # None: the served path.
            features=None if features is None else dict(features),
        )
        if text_key_pack and not padded_text:
            raise ValueError("text_key_pack needs padded_text")
        self.text_capacity = int(text_capacity)
        # False: every prompt must have exactly text_capacity tokens (no mask).
        self.padded_text = bool(padded_text)
        self.groups: dict[int, WorkerGroup] = {}
        t0 = time.monotonic()
        try:
            if layout == "shared":
                group = WorkerGroup(
                    depths=depths, core_offset=core_offsets[0], config=config
                )
                self.groups = dict.fromkeys(depths, group)
            else:
                for depth, offset in zip(depths, core_offsets, strict=False):
                    self.groups[depth] = WorkerGroup(
                        depths=(depth,), core_offset=offset, config=config
                    )
            for group in self._unique_groups():
                group.wait_ready()
        except BaseException:
            self.close()
            raise
        logger.info(
            "Neuron worker groups %s (layout %s, %s routed experts) ready in %.0f s",
            [list(g.depths) for g in self._unique_groups()],
            layout,
            self.routed_format,
            time.monotonic() - t0,
        )
        self.timings: dict[str, float] = {}
        self._stream_keys = itertools.count(1)

    @property
    def depths(self) -> tuple[int, ...]:
        return tuple(sorted(self.groups))

    def _unique_groups(self) -> list[WorkerGroup]:
        groups: list[WorkerGroup] = []
        for group in self.groups.values():
            if all(group is not g for g in groups):
                groups.append(group)
        return groups

    def _encode_group(self, t: int) -> WorkerGroup:
        """Return the group that encodes a window of ``t`` rows: the group of its depth."""
        depth = 0 if t == 1 else (t - 21) // 24 + 1
        return self.groups.get(depth) or self.groups[max(self.groups)]

    def encode(self, frames: Tensor) -> Tensor:
        """Encode a uint8 canvas ``(T, 3, 256, 1248)`` with T in 1, 21, 45, 69."""
        latents, seconds = self._encode_group(int(frames.shape[0])).encode(frames)
        self.timings["encode_ms"] = seconds * 1e3
        return latents

    def holds_window(self, window: tuple[int, int, int], depth: int) -> bool:
        """True if the workers of ``depth`` hold the window latents of ``window`` (key, total, lat).

        The window latents stay on the group that encoded them (:meth:`stream_complete`),
        so only that group can take a plan that refers to them by key.
        """
        _key, total, _ = window
        group = self.groups.get(depth)
        return group is not None and group is self._encode_group(total)

    def stream_key(self) -> int:
        """Return a new key for a streamed encode (:meth:`stream_ingest`)."""
        return next(self._stream_keys)

    def stream_ingest(
        self, key: int, total: int, frames: Tensor, *, first: bool
    ) -> bool:
        """Add the rows ``frames`` uint8 ``(n, 3, 256, 1248)`` to the streamed encode ``key``.

        ``total`` is the rows of the window (21, 45 or 69), ``first`` starts the
        stream. The workers encode each causal group as soon as its rows are in:
        the first row alone, then 4 rows. The last row of the window goes to
        :meth:`stream_complete`. Returns False when the workers no longer hold
        the stream (it was ended or replaced): the caller encodes the window
        with :meth:`encode`.
        """
        if total not in worker_module.WINDOW_FRAMES[1:]:
            raise ValueError(f"A streamed window has 21, 45 or 69 rows, not {total}")
        value, seconds = self._encode_group(total).stream(
            "stream_ingest", frames, key=int(key), total=int(total), first=bool(first)
        )
        self.timings["stream_ingest_ms"] = seconds * 1e3
        return bool(value)

    def stream_complete(self, key: int, total: int, frame: Tensor) -> Tensor | None:
        """Add the last row ``frame`` ``(1, 3, 256, 1248)`` and return the window latents.

        The latents have the bits of :meth:`encode` on the whole window. A
        window of 1 row needs no :meth:`stream_ingest`. Returns None when the
        workers no longer hold the stream, or when it lacks rows.
        """
        if total not in worker_module.WINDOW_FRAMES:
            raise ValueError(f"A VAE window has 1, 21, 45 or 69 rows, not {total}")
        value, seconds = self._encode_group(total).stream(
            "stream_complete", frame, key=int(key), total=int(total)
        )
        self.timings["stream_complete_ms"] = seconds * 1e3
        return value

    def stream_drop(self, key: int, total: int) -> None:
        """End the streamed encode ``key`` of a window of ``total`` rows."""
        if total not in worker_module.WINDOW_FRAMES:
            return
        self._encode_group(total).stream("stream_drop", key=int(key), total=int(total))

    def sample(self, depth: int, **request) -> Tensor:
        """Run one call at ``depth``; return the normalized actions ``(1, 6, 80)``."""
        if depth not in self.groups:
            raise ValueError(
                f"No Neuron worker group serves depth {depth} (served: {self.depths})"
            )
        request["digest"] = request_digest(request)
        actions, seconds = self.groups[depth].call("sample", depth=depth, **request)
        self.timings["sample_ms"] = seconds * 1e3
        self.timings.update(self.groups[depth].last_phases)
        return actions

    def plan(self, depth: int, **request) -> str:
        """Start the trunk of a call at ``depth`` and keep it in the workers; return its digest.

        The workers run the trunk of both Euler steps and the expert cross K/V
        (``prepare`` and ``warm_actions``) and hold the plan. The call returns
        at once; :meth:`finish` runs the expert steps on it. A later plan, a
        sample or :meth:`drop` at the same depth discards it.
        """
        if depth not in self.groups:
            raise ValueError(f"No Neuron worker group serves depth {depth}")
        request["digest"] = request_digest(request)
        self.groups[depth].submit("plan", depth=depth, **request)
        return request["digest"]

    def finish(self, depth: int, *, proprio: Tensor, identity: dict) -> Tensor:
        """Run the expert steps of the held plan with the late ``proprio``; return the actions."""
        group = self.groups[depth]
        t0 = time.monotonic()
        actions, seconds = group.call(
            "finish", depth=depth, proprio=proprio, **identity
        )
        self.timings["plan_ms"] = group.last_pending_seconds * 1e3
        self.timings["finish_ms"] = seconds * 1e3
        self.timings["finish_wait_ms"] = (time.monotonic() - t0) * 1e3
        return actions

    def drop(self, depth: int) -> None:
        """Discard the plan held at ``depth`` (no-op without one)."""
        if depth in self.groups:
            self.groups[depth].call("drop", depth=depth)

    def close(self) -> None:
        for group in self._unique_groups():
            group.close()
        self.groups = {}
