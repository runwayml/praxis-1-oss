"""One Neuron worker process of a TP8 group: the policy shard and the VAE shard.

A group holds 8 workers on 8 LNC2 cores (2 trn3 chips), the
``SHARED_LAYOUT`` of ``model.neuron.execution_layout``: each worker runs its TP8/EP8 policy
shard and its width-TP8 VAE shard one after the other. The Neuron policy
model fixes its window layout for one context depth
(``PolicyGeometry.depth``). A worker serves the depths of ``config["depths"]``
with one ``ChunkPolicyModel`` per depth: the first loads the checkpoint, and
the others share its weight tensors (:func:`praxis.aws_trainium.checkpoint.share_praxis_checkpoint`),
so the weights are in device memory once. Each worker loads the praxis
checkpoint with :mod:`praxis.aws_trainium.checkpoint` and runs the padded
text of ``model.chunk_policy.text_padding``.

Operations, sent to all 8 workers of a group over their pipes. ``sample``,
``plan``, ``finish`` and ``drop`` name the context depth of their call
(``depth``); each depth keeps its own plan:

- ``encode``: VAE-encode the first ``frames`` canvas rows of the shared frame
  buffer (1, 21, 45 or 69 rows). Rank 0 answers the packed BF16 latents
  ``(1, 192, T', 8, 39)``.
- ``sample``: run both Euler steps of one call (trunk, action expert). Rank 0
  answers the normalized actions ``(1, 6, 80)`` float32.
- ``plan``: run the trunk of both Euler steps and the expert cross K/V of one
  call and keep the plan (no answer value). ``finish``: run the two expert
  steps of the kept plan with the late proprio; rank 0 answers the actions.
  ``drop``: discard the kept plan. A ``sample`` or a new ``plan`` at the same
  depth discards it too.
- ``stream_ingest``, ``stream_complete``, ``stream_drop``: the streamed
  encode of a window of ``total`` rows (1, 21, 45 or 69), one stream per
  ``key``. ``stream_ingest`` adds the first ``frames`` rows of the shared
  frame buffer to the stream of ``key`` (made on its first rows) and encodes
  the causal groups that are complete: the first row alone, then groups of 4
  (``PolicyVAEStream.ingest``). ``stream_complete`` adds the last row (row 0
  of the buffer), encodes the last group and ends the stream; rank 0 answers
  the latents of ``encode`` on the whole window, with the same bits: the
  same groups run in the same order. ``stream_drop`` ends a stream. A worker
  keeps at most ``MAX_STREAMS`` streams and ends the oldest past that. An
  ingest into an ended stream answers False, and a complete answers None,
  so a lost stream costs the caller a fallback encode, not the worker.
- ``stop``: shut the runtime down.

With ``PRAXIS_TRN_TRACE=1`` or ``PRAXIS_TRN_PHASE_TIMING=1``
(:mod:`praxis.aws_trainium.trace`), the answer of rank 0 holds the
``events`` of the operation: its span, and with phase timing the span of
each phase, each one after a device synchronization:

- ``vae 0``, ``vae 1-4``, ...: one VAE causal group (the first frame of the
  window alone, then groups of 4). The numbers are the frames of the window.
- ``E0``, ``D0``, ``E1``: the encoder and decoder passes of the trunk.
- ``expert_kv``: the expert cross K/V of both Euler steps.
- ``A0``, ``A1``: the two action expert steps.
"""

from __future__ import annotations

import logging
import os
import time
import traceback
from pathlib import Path

from praxis.aws_trainium import trace

FRAME_SHAPE = (3, 256, 1248)
MAX_FRAMES = 69
#: The window rows of a VAE encode (``encode``, ``stream_*``).
WINDOW_FRAMES = (1, 21, 45, 69)
#: The live streamed encodes that a worker keeps (one per session window).
MAX_STREAMS = 4
#: Set to 1 to synchronize after each sampler phase and report its time
#: (``phases`` of a ``sample`` answer). The synchronizations cost a little time.
PHASE_TIMING_ENV = "PRAXIS_TRN_PHASE_TIMING"


def configure_features(geometry: dict, features: dict | None = None) -> None:
    """Bind the geometry and the feature flags before the model modules import.

    ``features`` holds the ``contract.ENABLED_FEATURES`` values of the
    optimization switches of the serve config
    (:func:`praxis.aws_trainium.serve.config.feature_overrides`). None gives the
    switches of the served path: ``decoder_cp8``, ``encoder_sequence_parallel``,
    the local expert routing and the layer-parallel action K/V on.
    """
    from praxis.aws_trainium.model.chunk_policy.geometry import (
        PolicyGeometry,
        configure_geometry,
    )
    from praxis.aws_trainium.serve.config import feature_overrides, neuron_settings

    configure_geometry(PolicyGeometry(**geometry))
    os.environ.pop("UNSAFE_FP8FNCAST", None)
    from praxis.aws_trainium.model import contract

    if features is None:
        features = feature_overrides(neuron_settings({}))
    unknown = sorted(set(features) - set(contract.ENABLED_FEATURES))
    if unknown:
        raise ValueError(f"Unknown features {unknown}")
    contract.ENABLED_FEATURES.update(features)
    from praxis.aws_trainium.model.neuron.decoder_cp import validate_configuration

    validate_configuration()


def main(rank: int, connection, config: dict, frame_buffer, staging_buffer) -> None:
    """Worker entry point (a spawned process)."""
    from praxis.aws_trainium.environment import apply_worker_environment
    from praxis.aws_trainium.request import unstage, with_noise, with_window

    apply_worker_environment(Path(config["cache"]), config["platform_target"])
    # Tracing opens the pseudo file names of generated code ("<unknown>")
    # relative to the working directory, thousands of times. On a network
    # file system each such lookup is a round trip, and the workers wait on
    # each other's lookups for minutes. Work in the compile cache directory,
    # which should be on a local disk.
    Path(config["cache"]).mkdir(parents=True, exist_ok=True)
    os.chdir(config["cache"])
    depths = tuple(int(d) for d in config["depths"])
    label = "depth" + "-".join(str(d) for d in depths)
    logging.basicConfig(
        level=logging.INFO,
        format=f"{label} rank{rank} %(asctime)s %(message)s",
        force=True,
    )
    log = logging.getLogger("praxis.aws_trainium.worker")
    from praxis.aws_trainium.model.neuron.execution_layout import SHARED_LAYOUT
    from praxis.aws_trainium.model.neuron.parallel_runtime import (
        initialize_parallel_runtime,
        shutdown_parallel_runtime,
    )

    try:
        geometries = {d: dict(config["geometry"], depth=d) for d in depths}
        configure_features(geometries[depths[0]], config.get("features"))
        placement = initialize_parallel_runtime(
            rank,
            config["rendezvous"],
            layout=SHARED_LAYOUT,
            core_offset=config["core_offset"],
        )
        import torch

        if len(depths) > 1:
            # Each depth's model compiles the same functions for its own
            # instance; these are the limits of model.neuron.worker_setup.
            torch._dynamo.config.recompile_limit = 512
            torch._dynamo.config.accumulated_recompile_limit = 4096
        from praxis.aws_trainium.checkpoint import (
            load_praxis_checkpoint,
            share_praxis_checkpoint,
            share_prepared_experts,
        )
        from praxis.aws_trainium.model import contract
        from praxis.aws_trainium.model.chunk_policy.geometry import PolicyGeometry
        from praxis.aws_trainium.model.chunk_policy.model import (
            ChunkPolicyModel,
            compile_regions,
        )
        from praxis.aws_trainium.model.chunk_policy.prepared_sampler import (
            RequestIdentity,
            finish,
            prepare,
            warm_actions,
        )
        from praxis.aws_trainium.model.neuron.exact_timestep_tables import (
            install_exact_timestep_tables,
        )
        from praxis.aws_trainium.model.neuron.parallel_runtime import get_tp_group
        from praxis.aws_trainium.model.neuron.reference import configure_neuron_model
        from praxis.aws_trainium.model.neuron.runtime import configure_native_runtime
        from praxis.aws_trainium.model.neuron.vae_parallel import (
            WidthPartition,
            make_native_all_gather,
        )
        from praxis.aws_trainium.model.streaming_vae.vae import (
            PolicyNeuronCausalVAE,
            PolicyRankFrameUploader,
            PolicyVAEStream,
            PreparedPolicyFrames,
            configure_width_parallel,
        )

        t0 = time.monotonic()
        with torch.no_grad():
            configure_native_runtime(Path(config["cache"]) / f"{label}-rank{rank}")
            routed_format = config["routed_format"]
            configure_neuron_model(tp_rank=rank, routed_format=routed_format)
            device = torch.device("neuron", rank)
            models: dict[int, ChunkPolicyModel] = {}
            for d in depths:
                models[d] = ChunkPolicyModel(
                    PolicyGeometry(**geometries[d]), head_key="actions"
                )
                if d == depths[0]:
                    report = load_praxis_checkpoint(
                        models[d], config["checkpoint"], tp_rank=rank, device=device
                    )
                    log.info(
                        "checkpoint loaded in %.0f s: %s", time.monotonic() - t0, report
                    )
                else:
                    shared = share_praxis_checkpoint(
                        models[depths[0]],
                        models[d],
                        config["checkpoint"],
                        tp_rank=rank,
                        device=device,
                    )
                    log.info("depth %d shares the weights: %s", d, shared)
            # Share before any compile: compile_regions rewrites the loaded
            # MXFP8 experts into their kernel layout and releases the originals.
            for d in depths:
                install_exact_timestep_tables(models[d])
                models[d].initialize_runtime_buffers(device)
                compile_regions(
                    models[d],
                    padded_text=bool(config.get("padded_text", True)),
                    native_text_key_pack=bool(config.get("text_key_pack", True)),
                )
                if d != depths[0]:
                    # compile_regions rebuilt the expert buffers from the shared
                    # weights; keep one copy (the graphs trace at the first call).
                    n = share_prepared_experts(models[depths[0]], models[d])
                    log.info("depth %d shares %d prepared expert buffers", d, n)
            vae = PolicyNeuronCausalVAE.load(
                config["vae"], device=device, pixel_height=256
            )
            gather = make_native_all_gather(
                get_tp_group().device_group,
                degree=contract.POLICY_WORKERS,
                compile_backend="neuron",
            )
            configure_width_parallel(vae, tp_rank=rank, gather_fn=gather)
            uploader = PolicyRankFrameUploader(
                device=device,
                pixel_span=WidthPartition(contract.POLICY_WORKERS, rank).pixel_span,
                pixel_height=256,
            )
        frames_all = torch.frombuffer(frame_buffer, dtype=torch.uint8).reshape(
            MAX_FRAMES, *FRAME_SHAPE
        )
        staging_all = torch.frombuffer(staging_buffer, dtype=torch.uint8)
        connection.send(
            dict(
                kind="ready",
                rank=rank,
                placement=placement,
                checkpoint=report,
                features=dict(contract.ENABLED_FEATURES),
                seconds=time.monotonic() - t0,
            )
        )

        def sync():
            torch.neuron.current_stream().synchronize()

        @torch.inference_mode()
        def encode(request):
            count = int(request["frames"])
            if count not in (1, 21, 45, 69):
                raise ValueError(
                    f"A VAE window has 1, 21, 45 or 69 frames, not {count}"
                )
            frames = frames_all[:count].clone()
            vae_cursor[0] = 0
            if count == 1:
                stream = PolicyVAEStream(vae, uploader, total_frames=1)
            else:
                stream = PreparedPolicyFrames(
                    vae, uploader, frames[:-1], total_frames=count
                )
            latents = stream.complete(frames[-1:])
            sync()
            return latents

        streams: dict[int, PolicyVAEStream] = {}
        # The window latents of the last streamed encodes, on the device, by key
        # (stream_complete keeps them; a plan that refers to a key takes them).
        kept: dict[int, torch.Tensor] = {}
        kept_windows = 4

        def end_stream(key: int) -> None:
            stream = streams.pop(key, None)
            if stream is not None:
                stream.close()

        @torch.inference_mode()
        def stream_ingest(request) -> bool:
            """Add rows to the stream of ``key``; False if the stream has ended."""
            key, total = int(request["key"]), int(request["total"])
            count = int(request["frames"])
            if request.get("first"):
                end_stream(key)
                while len(streams) >= MAX_STREAMS:
                    end_stream(next(iter(streams)))
                if total not in WINDOW_FRAMES[1:]:
                    return False
                streams[key] = PolicyVAEStream(vae, uploader, total_frames=total)
            stream = streams.get(key)
            if (
                stream is None
                or stream.total_frames != total
                or count < 1
                or stream.received_frames + count >= total
            ):
                end_stream(key)
                return False
            vae_cursor[0] = stream.encoded_frames
            stream.ingest(frames_all[:count].clone())
            return True

        @torch.inference_mode()
        def stream_complete(request):
            """Add the last row and return the window latents; None if the stream has ended."""
            key, total = int(request["key"]), int(request["total"])
            stream = streams.pop(key, None)
            if stream is None and total == 1:
                stream = PolicyVAEStream(vae, uploader, total_frames=1)
            if (
                stream is None
                or stream.total_frames != total
                or stream.received_frames != total - 1
            ):
                if stream is not None:
                    stream.close()
                return None
            vae_cursor[0] = stream.encoded_frames
            latents = stream.complete(frames_all[:1].clone())
            sync()
            kept[key] = latents
            while len(kept) > kept_windows:
                kept.pop(next(iter(kept)))
            return latents

        timed = os.environ.get(PHASE_TIMING_ENV) == "1"
        tracing = trace.enabled() and rank == 0
        phases: dict[str, float] = {}
        # The spans of the running operation (rank 0, tracing only).
        op_events: list[dict] = []

        def mark(name, since):
            if timed:
                sync()
                now = time.monotonic()
                phases[name] = (now - since) * 1e3
                if tracing:
                    op_events.append(trace.span_dict(name[:-3], "neuron", since, now))
                return now
            return since

        # The first window frame of the next VAE group, for the span names.
        vae_cursor = [0]
        # The passes of each tower in the running operation, for the span names.
        pass_counts: dict[str, int] = {}
        if timed and tracing:
            inner_chunk = vae._chunk

            def timed_chunk(pixels, *cache):
                sync()
                t0 = time.monotonic()
                out = inner_chunk(pixels, *cache)
                sync()
                n, c = len(pixels), vae_cursor[0]
                name = f"vae {c}" if n == 1 else f"vae {c}-{c + n - 1}"
                op_events.append(
                    trace.span_dict(name, "neuron", t0, time.monotonic(), frames=n)
                )
                vae_cursor[0] = c + n
                return out

            vae._chunk = timed_chunk

            def time_passes(module, prefix: str) -> None:
                started: list[float] = []

                def pre(_module, _args):
                    sync()
                    started.append(time.monotonic())

                def post(_module, _args, _out):
                    sync()
                    i = pass_counts.get(prefix, 0)
                    pass_counts[prefix] = i + 1
                    op_events.append(
                        trace.span_dict(
                            f"{prefix}{i}", "neuron", started.pop(), time.monotonic()
                        )
                    )

                module.register_forward_pre_hook(pre)
                module.register_forward_hook(post)

            # Outside the compiled graphs: compile_regions compiles ``forward``,
            # and the hooks run in ``Module.__call__`` around it.
            for m in models.values():
                time_passes(m.denoiser.encoder, "E")
                time_passes(m.denoiser.decoder, "D")
                time_passes(m.action_expert, "A")

        held: dict[int, tuple] = {}

        def depth_of(request) -> int:
            d = int(request.get("depth", depths[0]))
            if d not in models:
                raise ValueError(f"This worker serves the depths {depths}, not {d}")
            return d

        def identity_of(request):
            return RequestIdentity(
                str(request["session"]),
                int(request["call"]),
                int(request["seed"]),
                request["digest"],
            )

        def drop_held(d):
            kept = held.pop(d, None)
            if kept is not None:
                kept[0].close()

        @torch.inference_mode()
        def make_plan(request, identity):
            """Both trunk steps and the expert cross K/V of one call (no proprio)."""
            d = depth_of(request)
            drop_held(d)
            model = models[d]
            request = with_window(request, kept)
            t_noise = time.monotonic()
            request = with_noise(request)
            if tracing:
                op_events.append(
                    trace.span_dict("noise", "neuron", t_noise, time.monotonic())
                )
            references = [request["ref0"], *[request[f"ref{i + 1}"] for i in range(d)]]
            t = time.monotonic()
            plan = prepare(
                model,
                text=request["text"],
                text_mask=request["text_mask"],
                text_valid_length=None
                if request["text_valid_length"] is None
                else int(request["text_valid_length"]),
                references=references,
                video_noise=request["video_noise"],
                action_noise=request["action_noise"],
                identity=identity,
                device=device,
            )
            try:
                t = mark("trunk_ms", t)
                if contract.ENABLED_FEATURES["action_kv_prefill"]:
                    warm_actions(plan)
                    mark("expert_kv_ms", t)
            except BaseException:
                plan.close()
                raise
            return plan

        @torch.inference_mode()
        def finish_plan(plan, proprio, identity):
            t = time.monotonic()
            try:
                result = finish(plan, proprio=proprio, identity=identity)
            finally:
                plan.close()
            sync()
            mark("expert_steps_ms", t)
            return result["pred_actions_norm"]

        def sample(request):
            phases.clear()
            identity = identity_of(request)
            plan = make_plan(request, identity)
            return finish_plan(plan, request["proprio"], identity)

        def plan_op(request):
            """Keep the plan of a call in this worker until finish_op or drop."""
            phases.clear()
            identity = identity_of(request)
            plan = make_plan(request, identity)
            sync()
            held[depth_of(request)] = (plan, identity)

        def finish_op(request):
            plan, identity = held.pop(depth_of(request), (None, None))
            if plan is None or identity != identity_of(request):
                if plan is not None:
                    plan.close()
                raise RuntimeError("finish needs the plan of the same call")
            return finish_plan(plan, request["proprio"], identity)

        def op_span(op, request, started):
            """Return the spans of the operation that just ran, its own span first."""
            attrs = {k: request[k] for k in ("depth", "frames", "key") if k in request}
            own = trace.span_dict(op, "neuron", started, time.monotonic(), **attrs)
            return [own, *op_events]

        while True:
            request = connection.recv()
            op = request.get("op")
            if op == "stop":
                break
            started = time.monotonic()
            value = None
            op_events.clear()
            pass_counts.clear()
            if tracing and "sent" in request:
                # From the send of the request to its receipt, the unpickle included.
                op_events.append(
                    trace.span_dict("receive", "neuron", request["sent"], started)
                )
            if "staged" in request:
                t_unpack = time.monotonic()
                request.update(unstage(staging_all, request.pop("staged")))
                if tracing:
                    op_events.append(
                        trace.span_dict("unpack", "neuron", t_unpack, time.monotonic())
                    )
            if op == "encode":
                value = encode(request)
            elif op == "sample":
                drop_held(depth_of(request))
                value = sample(request)
            elif op == "plan":
                plan_op(request)
            elif op == "finish":
                value = finish_op(request)
            elif op == "drop":
                drop_held(depth_of(request))
            elif op == "stream_ingest":
                value = stream_ingest(request)
            elif op == "stream_complete":
                value = stream_complete(request)
            elif op == "stream_drop":
                end_stream(int(request["key"]))
            else:
                raise ValueError(f"Unknown worker operation {op!r}")
            connection.send(
                dict(
                    kind="result",
                    rank=rank,
                    id=request["id"],
                    value=value if rank == 0 else None,
                    seconds=time.monotonic() - started,
                    phases=dict(phases) if op in ("sample", "plan", "finish") else {},
                    events=op_span(op, request, started) if tracing else [],
                )
            )
        for key in list(streams):
            end_stream(key)
        shutdown_parallel_runtime()
        connection.send(dict(kind="stopped", rank=rank))
    except BaseException:
        try:
            connection.send(dict(kind="error", rank=rank, error=traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
        try:
            shutdown_parallel_runtime()
        except BaseException:
            pass
        raise
    finally:
        connection.close()
