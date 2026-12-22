# Latency benchmarks of the Trainium server

These scripts measure the latency of `praxis.aws_trainium`: through the
WebSocket server with a robot-like client, and through the pipeline without
the server. They need a Trainium host (trn3, or one trn2.3xlarge with
`serve_yam_trn2.yaml`), the container image and the weights of the Quick
start in `praxis/aws_trainium/README.md`, and the compile cache of a first
boot. Run them from the root of the repository.

Both take a serve config of `praxis/aws_trainium/configs/` and `--set
key=value` overrides, as `python -m praxis.aws_trainium.serve` does. The
`neuron` block (`tp_degree`, `layout`, `cache`, ...) is the same in both.

| File | What it does |
|---|---|
| `client.py` | Drives a running server like a robot client and prints one JSON line per call |
| `run_server.sh` | Starts the server, waits until it listens, runs `client.py`, stops the server |
| `pipeline_calls.py` | Times the calls of `TrainiumPipeline` without the server |
| `timeline.py` | Draws the timeline of one prediction from a traced `client.jsonl` |

The scripts live under `serve/` because the client imports the server
packages (`praxis.serve`, `websockets`): `tests/serve/test_serve_isolation.py`
lists `praxis/aws_trainium/serve/` as a part of the server.

## Server latency

```bash
bash praxis/aws_trainium/serve/benchmarks/run_server.sh \
    praxis/aws_trainium/configs/serve_yam_mxfp8.yaml outputs/bench/mxfp8_shared \
    --set model.checkpoint=checkpoints/praxis-1-yam-mxfp8
```

- The server boots with the config and the `--set` values. Add
  `--set neuron.layout=per_depth` for the 4-chip layout of trn3, and
  `--set neuron.cache=DIR` for a cache on another local disk.
- On one trn2.3xlarge, use `praxis/aws_trainium/configs/serve_yam_trn2.yaml`
  (BF16, `neuron.tp_degree: 4`). MXFP8 runs on trn3 only.
- The boot warmup compiles the graphs of both depths on a cold cache, then
  runs one session per depth. The client starts after the warmup.
- The client runs 3 `chunked` sessions of 3 calls (depths 0, 1, 1), then 3
  `periodic_chunked` sessions of 150 samples. With `--paced` it sends one
  sample every 1/15 s, like a robot, and reports the duration of each
  prediction back to the server. The precompute is on (the config default).
- `CLIENT_ARGS` changes the client options. Without `--paced` the samples go
  out back to back, so a plan has no head start on its prediction.
- The output is `OUT_DIR/server.log` and `OUT_DIR/client.jsonl`.

The fields of `client.jsonl`:

| Field | Meaning |
|---|---|
| `round_trip_ms` | Client side: from the send of the request to the answer, on the same host |
| `policy_ms` (`chunked`) | The server's time in the policy for the call |
| `timing.served_ms` (`periodic_chunked`) | The server's time from the receipt of the prediction sample to the answer. It does not include the network. |
| `rtc_plan` | How the trunk of the prediction ran: `hit` (planned ahead), `late`, `miss`, `stale` or `none` (a cold start) |
| `plan_ms` | The worker time of the plan of a hit: the trunk of both Euler steps and the expert cross K/V |

The periodic latency of a warm session is the `served_ms` of its `hit`
predictions. The first two predictions of each session are cold starts
(`none`): the first at depth 0, the second at depth 1 without a plan.

## Timeline of a prediction

```bash
PRAXIS_TRN_PHASE_TIMING=1 CLIENT_ARGS="--paced --skip-chunked --trace --sessions 2 --samples 150" \
  bash praxis/aws_trainium/serve/benchmarks/run_server.sh \
    praxis/aws_trainium/configs/serve_yam_mxfp8.yaml outputs/bench/trace
uv run --with matplotlib python -m praxis.aws_trainium.serve.benchmarks.timeline \
    outputs/bench/trace/client.jsonl --out outputs/bench/trace/timeline.png
```

- `PRAXIS_TRN_TRACE=1` makes the server record timestamped spans
  (`praxis/aws_trainium/trace.py`): the receive, queue and reply of each
  sample, the precompute (canvas, anchor encode, window rows, plan), the
  policy call (`restack`, `prepare`, `sample`, `decode`), each worker call
  and the operation of the rank 0 worker. The spans do not change the run.
- `PRAXIS_TRN_PHASE_TIMING=1` also records the phases inside the worker
  operations: each VAE group (`vae 0`, `vae 1-4`, ...), `E0`, `D0`, `E1`,
  `expert_kv`, `A0`, `A1`. Each phase ends with a device synchronization,
  so the run is a little slower. Read the critical path from a
  `PRAXIS_TRN_TRACE=1` run, the phases from this one.
- `client.py --trace` prints one line per sample, also for the samples that
  do not predict, with the spans that the server sent since its previous
  answer. All the times are `time.monotonic()` of the host.
- `timeline.py` draws the second `hit` of the last session (`--session`,
  `--sample` pick another): the execution of the previous chunk, the stall
  (the client round trip of the prediction) and the lanes of the client,
  the server, the inference thread and the worker. The vertical lines are
  the 15 Hz samples of the client.

## Pipeline calls without the server

```bash
python -m praxis.aws_trainium.serve.benchmarks.pipeline_calls \
    --config praxis/aws_trainium/configs/serve_yam_mxfp8.yaml --save outputs/bench/calls_shared
```

- The pipeline is built as the server builds it
  (`praxis.aws_trainium.serve.server.build_factory`), with the `model`,
  `neuron` and `sampler` blocks of the config. The sessions take
  `max_context_chunks`, `control_mode`, `exec_horizon` and
  `skip_video_decoder` from its `session` block.

- It runs 2 sessions of 3 calls (depths 0, 1, 1) and prints, per call, the
  wall time of `session.step` (`call_ms`), `sample_ms` and `encode_ms`.
  The first session compiles on a cold cache; read the second.
- `PRAXIS_TRN_PHASE_TIMING=1` makes the workers synchronize after each
  sampler phase and report `trunk_ms`, `expert_kv_ms` and
  `expert_steps_ms`. The synchronizations add a little time.
- `--save DIR` keeps each call's actions and commands. Run it once per
  layout (`--set neuron.layout=per_depth`) to check that `shared` and
  `per_depth` give the same bits.

## Notes

- Keep the compile cache on a local disk (see "Operation notes" in
  `praxis/aws_trainium/README.md`).
- Run one benchmark at a time: the server and `pipeline_calls.py` use the
  same Neuron cores.
- The numbers depend on the instance, the SDK and the checkpoint format
  (BF16 or MXFP8). Report them with the command, the commit, the instance
  type and the image.
