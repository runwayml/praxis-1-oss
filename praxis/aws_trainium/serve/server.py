"""WebSocket policy server of praxis on Trainium: a copy of :mod:`praxis.serve.server`.

The protocol, the endpoints and the answers are those of the praxis server.
The changes for Neuron:

* :func:`build_factory` starts the Neuron worker groups
  (:class:`praxis.aws_trainium.runtime.NeuronEngine`, the ``neuron`` block of the
  config) and the CPU text encoder, and builds a
  :class:`praxis.aws_trainium.pipeline.TrainiumPipeline`.
* The warmup runs depths 0 and 1 of a chunked session and one periodic
  session. The Neuron policy pads every prompt to one text capacity, so one
  prompt warms all prompt lengths.
* :func:`serve` binds to ``127.0.0.1`` by default.
* With ``PRAXIS_TRN_TRACE=1`` (:mod:`praxis.aws_trainium.trace`) the
  ``server_timing`` block of each answer also holds ``recv_t``, the receive
  time on the trace clock, and ``events``, the spans recorded since the
  previous answer: the receive, the queue, the policy call and the reply of
  each sample, the precompute, the worker calls and their phases.

The rest of this docstring is the praxis one.

WebSocket policy server of praxis. It speaks the Positronic offboard protocol.

A chunked session speaks protocol v1. A real-time session (``schedule=rtc``,
the periodic flow) speaks protocol v2, which the periodic recipe of the
client needs.

Endpoints:

* ``ws://<host>:<port>/api/v1/session`` and ``/api/v1/session/<model_id>``:
  one robot session per connection. The query holds the session parameters
  (:mod:`praxis.serve.params`).
* ``GET /api/v1/models``: ``{"models": ["default"]}``.

All frames are binary msgpack frames (:mod:`praxis.serve.wire`). A session
goes through these steps:

1. The server sends ``{"status": "loading", "message": "Loading policy..."}``.
2. The server sends ``{"status": "ready", "meta": {...}}``. The meta holds the
   session settings and the rig-side pipeline (``local_stack``).
3. For each observation, the server sends ``{"result": [rows],
   "effective_prompt": str, "prompt_original": None, "server_timing":
   {...}}``. The prompt goes to the model verbatim, so ``prompt_original``
   (the prompt before a rewrite) is always None. A rig can add keys next to
   ``result`` (:meth:`praxis.serve.policy.ServedPolicy.answer_extras`): an
   so101 session adds ``actions`` ``(R, 6)`` float32, ``timestamps`` and
   ``joint_names`` for the LeRobot client.

Protocol v2 (a real-time session) differs in these steps:

* The ready message also holds ``"protocol_version": 2``, a ``session_id``
  and ``max_in_flight``, the calls that the client may have in flight
  (https://github.com/Positronic-Robotics/positronic/pull/1153).
* Each request is ``{"session_id": id, "observation": {...}}``. The request
  ``{"session_id": id, "end_session": True}`` ends the session. The server
  answers it with the same message after the context is dropped.
* ``result`` is None for a sample that does not predict. Each answer also
  holds ``timing``, the served, decode, inference and queue times in ms.
* An error answer holds ``"status": "error"``, so the client closes too.

Errors:

* A bad session parameter or an unknown model: ``{"status": "error",
  "error": msg}``, then the close code 1008.
* A failed policy call: ``{"error": msg}``, then the close code 1011.
* ``max_chunks_per_episode`` reached: ``{"error": msg}``. The server stops
  reading the session.

All policy calls of all sessions run one after the other on one worker
thread. The event loop stays free for the pings of the clients.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import secrets
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket

from praxis import robot_io
from praxis.aws_trainium import trace
from praxis.aws_trainium.pipeline import SamplerSettings, TrainiumPipeline
from praxis.aws_trainium.serve.config import (  # noqa: F401  (re-exported)
    NEURON_DEFAULTS,
    feature_overrides,
    load_config,
    neuron_settings,
)
from praxis.aws_trainium.serve.policy import (
    ChunkBudgetExhausted,
    PolicyFactory,
    ServedPolicy,
    warmup_obs,
)
from praxis.serve import params, periodic
from praxis.serve.wire import deserialise_request, serialise

logger = logging.getLogger(__name__)


def _iso_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class InferenceServer:
    """The FastAPI app of the policy server.

    ``registry`` maps a model id to its policy factory. The first entry is
    the default model. ``executor`` runs the policy calls.
    """

    def __init__(
        self, registry: dict[str, PolicyFactory], executor: ThreadPoolExecutor
    ) -> None:
        if not registry:
            raise ValueError("the registry must hold at least one policy")
        self.registry = registry
        self.default_key = next(iter(registry))
        self.executor = executor
        self.app = FastAPI()
        self.app.get("/api/v1/models")(self.get_models)
        self.app.websocket("/api/v1/session")(self.session)
        self.app.websocket("/api/v1/session/{model_id:path}")(self.session)

    def close(self) -> None:
        """Stop the Neuron workers of every model."""
        for factory in self.registry.values():
            factory.pipe.close()
        self.executor.shutdown(wait=False)

    async def get_models(self) -> dict:
        return {"models": list(self.registry)}

    async def session(self, websocket: WebSocket, model_id: str | None = None) -> None:
        """Serve one robot session."""
        await websocket.accept()
        try:
            overrides = params.parse_session_params(websocket.query_params)
        except ValueError as exc:
            await _refuse(websocket, str(exc))
            return
        rollout_id, source = params.resolve_rollout_id(
            websocket.query_params.get("rollout_id")
        )
        logger.info(
            "session open: client=%s model=%s rollout_id=%s overrides=%s",
            websocket.client,
            model_id or self.default_key,
            rollout_id,
            overrides,
        )
        factory = self.registry.get(model_id or self.default_key)
        if factory is None:
            await _refuse(
                websocket,
                f"Unknown model {model_id!r}; this endpoint serves "
                f"{sorted(self.registry)} (see GET /api/v1/models).",
            )
            return
        policy: ServedPolicy | None = None
        try:
            await websocket.send_bytes(
                serialise({"status": "loading", "message": "Loading policy..."})
            )
            try:
                policy = factory(overrides)
                meta = {
                    **policy.meta,
                    "rollout_id": rollout_id,
                    "rollout_id_source": source,
                    "session_overrides": {k: str(v) for k, v in overrides.items()},
                }
                ready_msg: dict[str, object] = {"status": "ready", "meta": meta}
                session_id = None
                if policy.protocol_version == 2:
                    session_id = secrets.token_hex(16)
                    ready_msg["protocol_version"] = 2
                    ready_msg["session_id"] = session_id
                    ready_msg["max_in_flight"] = policy.max_in_flight
                # A session value that msgpack cannot pack fails here.
                ready = serialise(ready_msg)
            except Exception as exc:  # any bad session value refuses the session
                logger.warning("session refused: %s", exc)
                await _refuse(websocket, str(exc))
                return
            await websocket.send_bytes(ready)
            await self._calls(websocket, policy, rollout_id, session_id)
        except Exception as exc:  # the client left, or a send failed
            logger.info("session closed: %s", exc)
        finally:
            if policy is not None:
                policy.close()

    async def _calls(
        self,
        websocket: WebSocket,
        policy: ServedPolicy,
        rollout_id: str,
        session_id: str | None = None,
    ) -> None:
        """Answer the observations of one session until it ends.

        ``session_id`` is the id of a protocol v2 session, None for v1.
        """
        loop = asyncio.get_running_loop()
        v2 = session_id is not None
        n_calls = 0
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            data = message.get("bytes")
            if data is None:
                await _refuse(
                    websocket,
                    "Text frames are not served. Send each observation as one "
                    "binary msgpack frame.",
                )
                return
            t_recv = time.monotonic()
            recv_iso = _iso_now()
            try:
                obs, stats = deserialise_request(data)
                if v2:
                    if not isinstance(obs, dict) or obs.get("session_id") != session_id:
                        raise ValueError(
                            "The session ID does not belong to this connection"
                        )
                    if obs.get("end_session") is True:
                        await loop.run_in_executor(self.executor, policy.close)
                        await websocket.send_bytes(
                            serialise({"session_id": session_id, "end_session": True})
                        )
                        return
                    obs = obs.get("observation")
                    if not isinstance(obs, dict):
                        raise ValueError("a v2 request carries an observation dict")
                t_des = time.monotonic()
                codec = "+".join(sorted(stats.codecs)) if stats.codecs else "raw"
                timing: dict[str, object] = {
                    "request_bytes": len(data),
                    "deserialize_ms": round((t_des - t_recv) * 1e3, 1),
                    "jpeg_decode_ms": round(stats.jpeg_ms, 1),
                    "video_decode_ms": round(stats.video_ms, 1),
                    "image_codec": codec,
                    "wire_jpeg_quality_est": stats.jpeg_quality,
                    "recv_iso": recv_iso,
                }
                if n_calls == 0:
                    logger.info(
                        "rollout %s: image codec %s, JPEG quality %s, %d bytes",
                        rollout_id,
                        codec,
                        stats.jpeg_quality,
                        len(data),
                    )
                n_calls += 1
                t_queue = time.monotonic()
                rows, t_call, t_ret = await loop.run_in_executor(
                    self.executor, _timed, policy.select_action, obs
                )
                t_pol = time.monotonic()
                # The sample of the spans: its index (protocol v2), else the call.
                index = obs.get(periodic.SAMPLE_INDEX) if v2 else n_calls - 1
                s = int(index) if isinstance(index, int | np.integer) else None
                rec = trace.RECORDER
                rec.add("deserialize", "server", t_recv, t_des, s=s)
                rec.add("queue", "server", t_queue, t_call, s=s)
                rec.add("policy", "infer", t_call, t_ret, s=s, predict=rows is not None)
                response: dict[str, object] = {
                    "result": rows,
                    "effective_prompt": policy.effective_prompt,
                    "prompt_original": None,
                }
                timing["policy_ms"] = round((t_pol - t_des) * 1e3, 1)
                response.update(policy.answer_extras(rows))
                timing.update(policy.timing)
                timing["send_iso"] = _iso_now()
                if trace.RECORDER.on:
                    # The receive time on the trace clock, and the spans so far.
                    timing["recv_t"] = round(t_recv, 6)
                    timing["events"] = trace.RECORDER.drain()
                if policy.return_timing:
                    response["server_timing"] = timing
                if v2:
                    # The timing block of the protocol: numbers only.
                    response["timing"] = {
                        "served_ms": round((t_pol - t_recv) * 1e3, 1),
                        "decode_ms": round((t_des - t_recv) * 1e3, 1),
                        "infer_ms": round((t_pol - t_des) * 1e3, 1),
                        "queued_ms": round((t_call - t_queue) * 1e3, 1),
                    }
                await websocket.send_bytes(serialise(response))
                # The reply goes with the spans of the next answer.
                rec.add("reply", "server", t_pol, time.monotonic(), s=s)
                if rows is not None:
                    junction = {k: v for k, v in timing.items() if k.startswith("rtc_")}
                    logger.info(
                        "rollout %s call %d: %d rows, policy %.1f ms%s",
                        rollout_id,
                        n_calls,
                        len(rows),
                        timing["policy_ms"],
                        f", {junction}" if junction else "",
                    )
            except ChunkBudgetExhausted as exc:
                logger.info("rollout %s: %s", rollout_id, exc)
                with contextlib.suppress(Exception):
                    await websocket.send_bytes(serialise(_error(str(exc), v2)))
                return
            except Exception as exc:
                # The call can fail after it changed the context, so the
                # session cannot continue. The next session starts cold.
                logger.exception("rollout %s: the policy call failed", rollout_id)
                await websocket.send_bytes(serialise(_error(str(exc), v2)))
                with contextlib.suppress(Exception):
                    await websocket.close(code=1011)
                return


def _timed(
    function: Callable[[dict], list[dict] | None], obs: dict
) -> tuple[list[dict] | None, float, float]:
    """Run ``function(obs)`` on the worker. Return its result, its start and end times."""
    t_call = time.monotonic()
    result = function(obs)
    return result, t_call, time.monotonic()


def _error(reason: str, v2: bool) -> dict[str, object]:
    """Return the error answer of a call. A v2 client closes on ``status`` error."""
    return {"status": "error", "error": reason} if v2 else {"error": reason}


async def _refuse(websocket: WebSocket, reason: str) -> None:
    """Send the error status, then close the session with the code 1008."""
    await websocket.send_bytes(serialise({"status": "error", "error": reason}))
    await websocket.close(code=1008, reason=reason[:100])


def build_factory(cfg: dict) -> PolicyFactory:
    """Start the Neuron workers of a serve config and return its policy factory.

    The server serves the bimanual checkpoint. ``model.embodiment`` of the
    config must match the checkpoint, else the boot fails. The ``neuron``
    block sets the platform target (``auto``, ``trn2`` or ``trn3``), the
    compile cache, the text capacity of the policy, the placement of the
    context depths on worker groups of ``tp_degree`` cores (``layout``: ``shared``, one
    group for every depth, or ``per_depth``, one group per depth) and the
    first core of each group (``core_offsets``; ``shared`` uses the first).
    ``tp_degree`` (8 on trn3, 4 on one trn2.3xlarge) is set before the model
    modules import.
    """
    from praxis.aws_trainium.environment import resolve_platform_target
    from praxis.aws_trainium.runtime import NeuronEngine
    from praxis.aws_trainium.text import CPUTextEncoder

    m, s = cfg["model"], cfg["sampler"]
    n = neuron_settings(cfg)
    from praxis.aws_trainium.model import contract

    if contract.POLICY_WORKERS != n["tp_degree"]:
        raise ValueError(
            f"neuron.tp_degree is {n['tp_degree']}, but the model modules are "
            f"loaded with {contract.POLICY_WORKERS}: set the degree before the "
            "first import (python -m praxis.aws_trainium.serve does)."
        )
    sampler = SamplerSettings.from_config(s)
    session = dict(cfg.get("session") or {})
    depths = tuple(range(int(session.get("max_context_chunks", 1)) + 1))
    # Fail before the workers start: the boot sessions must be served.
    from praxis.aws_trainium.checkpoint import PraxisCheckpoint, validate_config

    ckpt = PraxisCheckpoint.open(m["checkpoint"])
    validate_config(ckpt.config)
    if m.get("embodiment") != ckpt.config.get("embodiment"):
        raise ValueError(
            f"model.embodiment of the serve config is {m.get('embodiment')!r}, but "
            f"the checkpoint {m['checkpoint']} is for the "
            f"{ckpt.config.get('embodiment')!r} rig."
        )
    platform_target = resolve_platform_target(str(n["platform_target"]))
    text = CPUTextEncoder(m["text_encoder"])
    t0 = time.monotonic()
    engine = NeuronEngine(
        checkpoint=m["checkpoint"],
        vae_weights=m["vae_weights"],
        cache=n["cache"],
        platform_target=platform_target,
        text_capacity=int(n["text_capacity"]),
        text_key_pack=bool(n["text_key_pack"]),
        depths=depths,
        core_offsets=tuple(int(c) for c in n["core_offsets"]),
        layout=str(n["layout"]),
        features=feature_overrides(n),
    )
    try:
        pipe = TrainiumPipeline(
            m["checkpoint"], None, engine, sampler=sampler, text=text
        )
        factory = PolicyFactory(pipe, session, str(m["checkpoint"]))
        factory({}).close()  # a bad default fails the boot, not each session
    except BaseException:
        engine.close()
        raise
    logger.info(
        "loaded %s (%s rig, %s routed experts) on Neuron %s, depths %s (layout %s),"
        " text capacity %d, sampler %s, in %.0f s",
        m["checkpoint"],
        pipe.embodiment,
        engine.routed_format,
        platform_target,
        engine.depths,
        engine.layout,
        engine.text_capacity,
        pipe.sampler,
        time.monotonic() - t0,
    )
    return factory


def warmup(factory: PolicyFactory, executor: ThreadPoolExecutor) -> None:
    """Run one session over the context depths 0 to ``max_context_chunks``.

    The warmup compiles the attention kernels of each depth before the first
    robot call. It uses 2 sampler steps and synthetic observations. Each
    later session starts with a new context. A real-time session samples the
    same window shapes, so the chunked warmup covers it too. A rig with
    several canvases runs one session per canvas
    (``RigHooks.warmup_variants``: the 2-view and the 1-view so101 canvas).
    The log line gives the peak CUDA memory of the process after it.
    """
    t0 = time.monotonic()
    depths = int(factory.defaults["max_context_chunks"]) + 1
    for variant in factory.hooks.warmup_variants:
        policy = factory(
            {
                "schedule": "chunked",
                "context_mode": "observed",
                "num_steps": 2,
                "action_steps": None,
                "max_context_chunks": depths - 1,
                **variant,
            }
        )
        for step in range(depths):
            obs = warmup_obs(step, embodiment=factory.embodiment, **variant)
            executor.submit(policy.select_action, obs).result()
        policy.close()
    if factory.hooks.warmup_variants == ({},):
        # The backbone sequence holds the prompt's tokens, so the attention
        # kernels compile once per token count. Warm the counts of short task
        # prompts at depth 0 and 1 (2-step calls), so a robot's first prompt
        # finds them compiled.
        # Compile only: the action expert's CUDA graph slots (8) stay for the
        # shapes of the robot's prompts, captured on their first call.
        # The Neuron policy pads every prompt to its text capacity: one prompt
        # length warms all of them.
        _warm_prompt(factory, executor, WARMUP_PROMPT_TOKENS[0])
        # The plan path of a periodic session (streamed encode, trunk planned
        # ahead) runs other kernels than the chunked call: warm it too, so the
        # first robot session does not pay for it.
        executor.submit(_warm_periodic, factory).result()
    logger.info(
        "warmup: %d depths x %d sessions in %.1f s",
        depths,
        len(factory.hooks.warmup_variants),
        time.monotonic() - t0,
    )


# The prompt token counts the warmup compiles for: the short task sentences of
# the robot clients ("Put the cup in the bowl" is 6 tokens). Longer prompts
# compile on first use.
WARMUP_PROMPT_TOKENS: tuple[int, ...] = tuple(range(2, 25))


def _warm_prompt(
    factory: PolicyFactory, executor: ThreadPoolExecutor, tokens: int
) -> None:
    """Run depths 0 and 1 of a chunked session whose prompt has ``tokens`` tokens."""
    variant = factory.hooks.warmup_variants[0]
    prompt = " ".join(["the"] * tokens)
    try:
        policy = factory(
            {
                "schedule": "chunked",
                "context_mode": "observed",
                "num_steps": 2,
                "action_steps": None,
                "max_context_chunks": 1,
                "prompt": prompt,
                **variant,
            }
        )
    except ValueError:
        return  # a deploy that serves no observed context
    for step in range(2):
        obs = warmup_obs(step, embodiment=factory.embodiment, **variant)
        executor.submit(policy.select_action, obs).result()
    policy.close()


def _warm_periodic(factory: PolicyFactory, samples: int = 90) -> None:
    """Drive one periodic session (``periodic_chunked``, the plan on) over
    synthetic samples until it has planned and used a plan once."""
    try:
        policy = factory(
            {"schedule": "periodic_chunked", "num_steps": 2, "max_context_chunks": 1}
        )
    except ValueError:
        return  # a deploy without the observed context serves no periodic session
    last = None
    for i in range(samples):
        stack = warmup_obs(i // robot_io.ACTION_CHUNK, embodiment=factory.embodiment)
        obs = {k: v[-1] for k, v in stack.items()}
        obs.update(
            {
                periodic.SAMPLE_INDEX: i,
                periodic.OBS_TIME_NS: round(i / factory.fps * 1e9),
                periodic.CALL_ID: i,
                periodic.CALL_TIMINGS: []
                if last is None
                else [{periodic.CALL_ID: last, periodic.ELAPSED_SEC: 0.2}],
            }
        )
        if policy.select_action(obs) is not None:
            last = i
    policy.close()


def build_server(cfg: dict) -> InferenceServer:
    """Load the model, run the warmup and return the server.

    Set ``PRAXIS_SKIP_WARMUP=1`` to skip the warmup.
    """
    factory = build_factory(cfg)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="praxis-infer")
    if os.environ.get("PRAXIS_SKIP_WARMUP", "0") != "1":
        warmup(factory, executor)
    trace.RECORDER.drain()  # the spans of the boot are not for a client
    return InferenceServer({"default": factory}, executor)


def serve(app: FastAPI, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Serve ``app`` with uvicorn until the process stops.

    The default binds the loopback interface only. The server has no
    authentication of its own: reach it from another machine through an SSH
    tunnel (``ssh -L 8000:127.0.0.1:8000 <host>``), not a wider bind.

    The server pings each client every 120 s, so a long first call does not
    close the connection. A request frame can be up to 256 MiB.
    """
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
        ws_ping_interval=120.0,
        ws_ping_timeout=300.0,
        ws_max_size=256 * 1024 * 1024,
        # No permessage-deflate: the 0.9 MB request frames cost about 23 ms to
        # deflate on the client and to inflate here (measured 23.0 ms vs 0.4 ms).
        ws_per_message_deflate=False,
    )
