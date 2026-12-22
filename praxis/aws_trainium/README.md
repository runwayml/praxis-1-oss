# Praxis-1 on AWS Trainium

`praxis/aws_trainium/` runs the bimanual checkpoint
[`praxis-1-yam`](https://huggingface.co/runwayml/praxis-1-yam) on [AWS
Trainium (trn3)](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium3.html) and serves it with the praxis policy server protocol. A robot
client of `python -m praxis.serve` connects to it without a change. For each
policy call, the model predicts the next action chunk from the three camera
views, the poses of the two arms and the task string.

The robot input and output, the session rules and the wire format are the
praxis code. The VAE encoder, the backbone and the action expert run on the
Neuron devices (`model/`).

The routed experts can also run as MXFP8 on trn3 (see
[MXFP8 routed experts](#mxfp8-routed-experts)).

## Quick start

**Requirements**

- A trn3 instance with at least 2 Trainium3 chips (8 LNC2 cores). With
  `neuron.layout: per_depth`, 4 chips (see [Layout](#layout)).
- A [Neuron Deep Learning Container for torch-neuronx](https://github.com/aws-neuron/deep-learning-containers#torch-neuronx). The Neuron SDK 2.34.1 container image
  `public.ecr.aws/neuron/torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.1-ubuntu26.04`.
  Run every step in it.
- Access to the gated checkpoint `runwayml/praxis-1-yam`: request it on its
  [Hugging Face page](https://huggingface.co/runwayml/praxis-1-yam) and wait
  for the approval. Without it, `hf download` stops with "Access denied.
  This repository requires approval."

**1. Clone the repository.**

```bash
git clone https://github.com/runwayml/praxis-1-oss.git praxis-1 && cd praxis-1
```

**2. Install the host packages.** The `-c` constraint keeps the torch of the image.

```bash
pip install -c <(python -c 'import torch; print("torch==" + torch.__version__)') \
    "transformers==5.2.0" fastapi uvicorn websockets msgpack av pyyaml scipy safetensors
pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torchvision==0.29.*"
```

**3. Log in to Hugging Face** with the account that has the checkpoint access.

```bash
hf auth login
```

**4. Download the weights and check the checkpoint.**

```bash
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir weights
hf download Qwen/Qwen3.5-2B --local-dir weights/Qwen3.5-2B
hf download runwayml/praxis-1-yam --local-dir checkpoints/praxis-1-yam
(cd checkpoints/praxis-1-yam && sha256sum -c --quiet SHA256SUMS && echo "checkpoint OK")
```

**5. Start the server.**

```bash
python -m praxis.aws_trainium.serve --config praxis/aws_trainium/configs/serve_yam.yaml
```

- The server listens on `ws://127.0.0.1:8000/api/v1/session`.
- The first boot compiles the graphs of both context depths into
  `outputs/neuron_cache`. A later boot with the same cache loads them.
- "Install", "Serve" and "Settings" below give the details.

## Model parts

| Part | File | Where it runs | Function |
|---|---|---|---|
| Video backbone (14 encoder + 6 decoder blocks, MoE) | `model/chunk_policy/`, `model/architecture/`, `model/neuron/` | Neuron, TP8 attention, EP8 routed experts | Denoises the target video chunk. Gives the taps to the action expert. |
| Action expert (16 blocks) | `model/chunk_policy/action_expert.py` | Neuron, TP8 | Denoises the actions. Reads the taps through cross-attention. |
| Video autoencoder encoder (Wan2.2 VAE) | `model/streaming_vae/`, `model/neuron/vae*.py`, `model/neuron/kernels/nkilib_conv3d/` | Neuron, width TP8 | Maps the canvas rows to latents. The predicted video is not decoded. |
| Text encoder (Qwen3.5-2B) | `text.py` | Host CPU, once per prompt | Maps the task string to the text embeddings. |
| Sampler | `model/chunk_policy/prepared_sampler.py`, `praxis.sampler` | Neuron; the noise and the time grid on the host | Two flow-matching Euler steps from noise to the actions. |
| Robot input and output | `praxis.bimanual`, `praxis.robot_io` | Host CPU | Camera canvas, context window, proprio normalization, command decoding. |
| Checkpoint loader | `checkpoint.py` | Neuron workers | Loads the praxis safetensors into the TP8/EP8 shards of each worker. |
| MXFP8 routed experts (optional) | `mxfp8.py`, `tools/convert_mxfp8.py` | Converter on the host, MX kernels on Neuron | Stores the routed experts as `float8_e4m3fn` with E8M0 scales. |
| Workers and runtime | `worker.py`, `runtime.py` | Neuron | One worker per LNC2 core; one worker group of 8 workers for every context depth (`neuron.layout`). |
| Pipeline | `pipeline.py` | Host CPU | `TrainiumPipeline`: the `PraxisPipeline` interface that the server sessions use. |
| Server | `serve/policy.py`, `serve/server.py`, `serve/precompute.py` | Host CPU | The praxis policy server on `TrainiumPipeline`, with the wire, the handshake and the periodic flow of `praxis.serve`. |

The backbone and the action expert load from the praxis checkpoint. The
autoencoder and the text encoder use their public weights.

### Layout

A worker group holds 8 workers on 8 LNC2 cores (2 trn3 chips), the
`SHARED_LAYOUT` of `model/neuron/execution_layout.py`. Each worker holds its
TP8/EP8 policy shard and its width-TP8 VAE shard, and runs them one after the
other. The Neuron policy model fixes its window for one context depth
(`PolicyGeometry.depth`). A session uses depth 0 on its first call and
depth 1 on every later call (`max_context_chunks: 1`). `neuron.layout`
places the depths on worker groups:

| `neuron.layout` | Chips (LNC2 cores) | Placement |
|---|---|---|
| `shared` (default) | 2 (8), cores `core_offsets[0]` to `core_offsets[0] + 7` | One group serves both depths. Each worker builds one model per depth. The depth-0 model loads the checkpoint; the depth-1 model shares its weight tensors and its prepared expert buffers (`checkpoint.share_praxis_checkpoint`, `share_prepared_experts`), so the weights are in device memory once. Each call runs the graphs of its depth. |
| `per_depth` | 4 (16): depth 0 on cores 0-7, depth 1 on cores 8-15 (`core_offsets`) | One group per depth. Each group loads the checkpoint. |

Both layouts give the same output bits for the same calls (BF16 and MXFP8,
checked on trn3 for the calls of two sessions at depths 0, 1, 1).

## Execution

### Inference optimizations

The feature flags of the Neuron path are
`ENABLED_FEATURES` of `model/contract.py`; `worker.configure_features`
sets the flags of the served path before the model modules import. The
`neuron` block of the serve config turns the main ones on or off (see
[Optimization switches](#optimization-switches)); the others are fixed.
The tables give the baseline behavior and what the served path does instead.

The Neuron kernels are written in
[NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html),
the Neuron Kernel Interface. Most of them are reused from the
[NKI library](https://github.com/aws-neuron/nki-library/tree/main/src/nkilib_src/nkilib)
(`nkilib`, shipped in the container image); the tables name the nkilib
kernel of each row. The NKI kernels of this package are in
`model/neuron/kernels/`.

### Default policy and sampler optimizations

| Optimization | Baseline behavior | Served default and implementation |
|---|---|---|
| Whole-model graphs | One graph per block or per module | `full_model_graphs`: one compiled Neuron graph per model part (VAE chunk, encoder prefix, encoder forward, decoder, action expert); `model/chunk_policy/model.py` `compile_regions`. |
| Tensor and expert parallelism | One device per model | TP8 attention and dense layers, EP8 routed experts (`expert_parallel`, `moe_tp_degree=1`): each of the 8 ranks holds 16 of the 128 experts; `model/neuron/parallel.py`, `expert_parallel.py`. |
| Encoder sequence parallelism | TP all-reduce after each attention and FFN | `encoder_sequence_parallel`: the encoder residual stream is token-sharded on the TP8 group. Each attention and FFN all-gathers its input and reduce-scatters its output; `model/neuron/encoder_sp.py`. |
| Decoder context parallelism | Every rank runs every decoder row | `decoder_cp8`: each rank owns the registers and its parent rows of the decoder sequence. The MoE keeps its TP8/EP8 arithmetic on the gathered rows and exits with a reduce-scatter; `model/neuron/decoder_cp.py`. |
| Target pruning | Run the noised copy of each history chunk | `target_pruning`: run only the target chunk of the window. The chunk-causal mask makes it independent of the other noised chunks; `model/neuron/pruning.py`. |
| Encoder prefix reuse | Recompute the clean prefix at each Euler step | `encoder_prefix_reuse`, `encoder_prefix_preparation`: the K/V of the clean prefix are collected once per call and reused by both Euler steps; `model/neuron/prefix_cache.py`, `encoder_preparation.py`. |
| Attention | Eager masked attention | `native_flash_attention`: nkilib `attention_cte` through `model/neuron/scalar_flash_attention.py` (active-KV scalar mode). On an SDK other than the one of "Install", check it with `tools/qualify_scalar_attention.py`. |
| Padded text | One graph per prompt length | Prompts are padded to `neuron.text_capacity` (64) with a mask; `model/chunk_policy/text_padding.py`. The padding rows get no expert routes. One graph serves every prompt length. |
| Text key packing | Masked text keys stay in the attention | `neuron.text_key_pack: on`: an NKI kernel of this package, `model/neuron/kernels/text_key_pack.py`, moves the valid text keys next to the image keys and zeroes the rest, so the attention reads only the valid keys. Data movement only; the attention arithmetic is unchanged. |
| QKV projection | Three linear layers | `qkv_projection_kernel`: nkilib `qkv`, the fused-QKV kernel; `model/neuron/qkv_nkilib.py`. |
| Routed experts (BF16) | Dense per-expert loops | `moe_kernel='nkilib_i'`, block 256: nkilib `bwmm_shard_on_I`, the shard_on_I hybrid kernel, runs the active blocks only; `model/neuron/moe_cte_partials.py`. |
| Local expert routing | Global routing metadata on every rank | `moe_local_lookup`: each rank builds the lookup and the gates of its own experts from one compare of the top-k slots; `model/neuron/moe_mx_layout.py` `local_routes`. |
| Expert accumulation | All-reduce of the full routed output | `expert_local_accumulation`, `suppress_padding_routes`, `adaptive_expert_chunks`: each rank accumulates its experts locally, the padding tokens get no routes, and the token chunk follows the token count; `model/neuron/expert_parallel.py`. |
| Action expert cross K/V | Every rank projects the K/V of every cross layer | `action_expert_layer_parallel`: each rank projects the K/V of its share of the cross layers, and one BF16 all-gather shares them; `model/chunk_policy/action_expert.py`. |
| Action projections | Project the taps at each step | `action_projection_cache`: the tap projections of the history prefix are kept across the Euler steps; `model/neuron/action_cache.py`. |
| Timestep embedding | Compute the timestep expression on the device | Exact tables of the fixed time grid, installed after the checkpoint load; `model/neuron/exact_timestep_tables.py`. |
| Sampler order | Trunk and expert interleaved per step | The prepared sampler: the trunk of both Euler steps, then the expert cross K/V, then the two expert steps with the late proprio; `model/chunk_policy/prepared_sampler.py`. |
| Precompute of periodic sessions | Run the whole call after the prediction sample | `session.precompute: on`: each window row goes to the workers when its sample arrives, and they encode each causal group of the VAE as soon as its rows are in (the first row alone, then 4 rows; `stream_ingest`). When the last window row arrives, one row before the prediction, the workers encode the last group (`stream_complete`) and run the trunk and the cross K/V (`plan`). The prediction runs only the expert steps (`finish`) if its inputs match the plan; `serve/precompute.py`, `worker.py`. |

### Default VAE, text and host optimizations

| Optimization | Baseline behavior | Served default and implementation |
|---|---|---|
| VAE width parallelism | One device encodes the full canvas | `vae_width_parallel`: each of the 8 ranks encodes a width span of the canvas and exchanges halos with its neighbors; `model/neuron/vae_parallel.py`. |
| VAE convolutions | Framework 3D convolutions | `vae_nki_convolutions`: nkilib `conv3d`, copied with 16-byte SBUF heap alignment to fix an SBUF write race on trn3; `model/neuron/kernels/nkilib_conv3d/`. |
| VAE norms and stages | Separate norm and activation ops, one graph per layer | `vae_norm_fusion`, `vae_history_norm_compile`, `vae_residual_domains`, `vae_stage_domains`: fused norm and SiLU, and one compiled graph per VAE chunk; `model/neuron/vae.py`, `history_norm_compile.py`. |
| Frame upload | Upload the full canvas to every rank | `rank_local_frame_upload`, `owned_vae_frame_snapshot`: each rank uploads and normalizes only its width span; `model/streaming_vae/vae.py` `PolicyRankFrameUploader`. |
| Shared frame buffer | Send the frames over the worker pipes | The host writes the canvas rows into one shared buffer that every worker reads; `runtime.py`, `worker.py`. |
| Text encoder | Encode the prompt at every call | Each new prompt is encoded once on the host CPU and cached; `pipeline.py`, `text.py`. |

### Optional paths

| Path or control | Default | Scope |
|---|---|---|
| MXFP8 routed experts | Off (BF16 checkpoint) | A converted checkpoint (`quantization_config.json`) runs the routed experts with nkilib `bwmm_shard_on_block_mx` (or `bwmm_shard_on_I_mx`) and the fused RMSNorm, router and input quantization of nkilib `rmsnorm_mx_prefill` (`moe_mx_kernel`, `moe_mx_prequant`). trn3 only. See "MXFP8 routed experts". |
| `neuron.layout` | `shared` | `per_depth` runs one worker group per context depth on 4 chips (see [Layout](#layout)). |
| `neuron.text_key_pack` | `on` | `off` keeps the masked text keys in the attention. |
| `session.precompute` | `on` | `off` runs the whole call after the prediction sample. No effect on `schedule: chunked`. |
| `mlp_projection_kernel`, `output_projection_kernel` | `False` | nkilib `mlp` and `output_projection_cte` (`mlp_nkilib.py`, `outproj_nkilib.py`). Numerically correct; off at this model's scale. |
| `moe_kernel`, `moe_tp_degree` | `'nkilib_i'`, `1` | Other routed-expert kernels (`'runway'`: `model/neuron/kernels/sparse_moe_ep_accumulate_nki.py`; `'nkilib_b'`: nkilib `bwmm_shard_on_block_v2`) and expert splits (EP8 to TP8). Local expert routing needs `'nkilib_i'`. |
| `PRAXIS_TRN_PHASE_TIMING=1` | Off | Synchronizes after each sampler phase and reports its time in the `phases` of a `sample` answer. The synchronizations add a little time. |
| `PRAXIS_SKIP_WARMUP=1` | Off | Boots without the warmup; the first call of each depth then compiles. |

### Numerical agreement

The Neuron path is checked against the praxis pipeline of this repository
on the CPU, with the same observations, prompt, seed and sampler settings:
`tools/compare_cpu_reference.py` runs both pipelines on the same calls and
fails when the actions differ by more than its bound (see "Tests").
With the same inputs, seed and packages, the server gives the same bits on
every run. Measure task success before deploying.

## MXFP8 routed experts

The MXFP8 path runs the 34 routed expert weights of the 17 MoE layers as
MXFP8 on trn3: `float8_e4m3fn` values with one E8M0 scale per 32 rows of the
contraction dimension (`mxfp8.py`). Every other weight stays BF16.

Convert the checkpoint once (the tool then checks every tensor):

```bash
python -m praxis.aws_trainium.tools.convert_mxfp8 \
    --src checkpoints/praxis-1-yam --out checkpoints/praxis-1-yam-mxfp8
```

The output is a praxis checkpoint directory with `quantization_config.json`
beside `config.json`. The 34 routed weights become FP8 plus `<key>_scale`;
the other 533 tensors are copied byte for byte. Serve it with
`configs/serve_yam_mxfp8.yaml`: the loader reads the format from the
checkpoint directory, and refuses it on trn2.

## Install

The container image `public.ecr.aws/neuron/torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.1-ubuntu26.04`
holds torch 2.14.0, torch-neuronx 2.14.3.1, neuronx-cc 2.29, nki 0.8.1 and
nkilib. Keep its Neuron stack, and add the host packages of the server and
the text encoder (the `-c` constraint keeps the torch of the image):

```bash
pip install -c <(python -c 'import torch; print("torch==" + torch.__version__)') \
    "transformers==5.2.0" fastapi uvicorn websockets msgpack av pyyaml scipy safetensors
pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torchvision==0.29.*"
```

The image ships `torchao-neuron`, whose `torchao` module has no `torchao`
distribution metadata. transformers fails on it at import;
`praxis.aws_trainium.compat.fix_torchao_metadata` answers that one metadata
query.

## Get the weights

The weights are those of the top README (see "Get the weights" in the top
README): the checkpoint `runwayml/praxis-1-yam`, the Wan2.2 VAE weights
`Wan2.2_VAE.pth` and the text encoder `Qwen3.5-2B`. The default paths of
`configs/serve_yam.yaml` are `checkpoints/praxis-1-yam`,
`weights/Wan2.2_VAE.pth` and `weights/Qwen3.5-2B`, relative to the working
directory. The checkpoint repository is gated (see "Quick start"); the VAE
and the text encoder are public.

## Serve

```bash
python -m praxis.aws_trainium.serve --config praxis/aws_trainium/configs/serve_yam.yaml \
    --set model.checkpoint=/weights/checkpoints/praxis-1-yam \
    --set model.vae_weights=/weights/weights/Wan2.2_VAE.pth \
    --set model.text_encoder=/weights/weights/Qwen3.5-2B \
    --set neuron.cache=/cache/neuron
```

The server binds `127.0.0.1:8000` by default and has no authentication of its
own. A robot client on another machine reaches it through an SSH tunnel
(`ssh -L 8000:127.0.0.1:8000 <trainium-host>`), at
`ws://127.0.0.1:8000/api/v1/session`.

On one trn2.3xlarge (4 LNC2 cores) serve at TP/EP 4 with the BF16 checkpoint.
`configs/serve_yam_trn2.yaml` sets `neuron.tp_degree: 4`; any config does it
with `--tp-degree 4` or `--set neuron.tp_degree=4`:

```bash
python -m praxis.aws_trainium.serve --config praxis/aws_trainium/configs/serve_yam_trn2.yaml \
    --set model.checkpoint=... --set model.vae_weights=... --set model.text_encoder=...
```

The boot starts 8 worker processes (16 with `neuron.layout: per_depth`; 4 at
`neuron.tp_degree: 4`),
loads the checkpoint and runs the warmup, which compiles the graphs of both
depths. Keep `neuron.cache`
between boots: a warm cache skips the compilation.

## Settings

The Neuron sampler implements the `window_joint` sampler for the settings of
`configs/serve_yam.yaml`, and only those:

| Setting | Served value |
|---|---|
| `num_steps`, `t_shift` | 2, 1.0 (the time grid 1, 0.5, 0) |
| `cfg_scale`, `cfg_video_scale` | 1.0, 1.0 (no text guidance) |
| `max_context_chunks` | 0 or 1 |
| `skip_video_decoder` | on |
| `precompute` | on or off (periodic sessions) |

A session that asks for another value is refused at the handshake with the
reason. The schedules `chunked`, `periodic_chunked` (the default) and `rtc`
use the praxis session code unchanged. `rtc` runs the praxis junction code on
the host; it has not been tested on Trainium. A prompt longer than
`neuron.text_capacity` tokens is refused.

| Setting | Default | Function |
|---|---|---|
| `neuron.platform_target` | `auto` | `trn2` or `trn3`; `auto` reads the instance type. |
| `neuron.cache` | `outputs/neuron_cache` | The compiled graphs, and the working directory of the workers. |
| `neuron.text_capacity` | 64 | The prompt tokens that the compiled policy holds. |
| `neuron.text_key_pack` | `on` | The NKI text key packing. |
| `neuron.layout` | `shared` | `shared`: one worker group for every depth (2 chips). `per_depth`: one group per depth (4 chips). |
| `neuron.tp_degree` | 8 | The tensor- and expert-parallel degree, so the cores of a worker group: 8 on trn3, 4 on one trn2.3xlarge (4 LNC2 cores, BF16 checkpoint). The entry point sets it before the model modules import. |
| `neuron.core_offsets` | `[0, tp_degree]` | The first LNC2 core of each worker group: `shared` uses the first, `per_depth` one per depth. |

### Optimization switches

The `neuron` block also turns each optimization of the Neuron path on or off,
to measure its contribution (`--set neuron.decoder_cp=off`). The shipped
configs (`configs/serve_yam*.yaml`) set every switch on. The code defaults
differ in two switches: `encoder_gated_oproj_kernel` and
`encoder_rope_norm_kernel` are off when a config does not set them. On trn3
(BF16, `pipeline_calls.py`, median of 6 depth-1 calls) the two kernels take
the policy time from 225.2 to 216.2 ms, and the actions differ from those
without them by 3.5e-2 relative L2. The nkilib `conv3d` of the 20 VAE encoder
convolutions has no switch: without it the VAE window graph does not compile
(neuronx-cc `NCC_ITIN902`) or does not load (DMA descriptor limit).
`serve/config.py` `FEATURE_SWITCHES` maps each switch to its
`contract.ENABLED_FEATURES` key; `worker.configure_features` sets them before
the model modules import. Each switch can change the output bits.

| Switch | Default | On | Off |
|---|---|---|---|
| `qkv_kernel` | `on` | nkilib fused QKV in the encoder and the decoder | three linear layers |
| `moe_kernel` | `nkilib_i` | `nkilib_i` (shard_on_I), `nkilib_b` (shard_on_block) or `runway` (`kernels/sparse_moe_ep_accumulate_nki.py`): the BF16 routed experts | |
| `moe_local_routing` | `on` | one-compare local routes (`moe_mx_layout.local_routes`) | global route scatter, then a gather of the owned experts |
| `decoder_cp` | `on` | decoder CP8, with its modulation and reduce-scatter MoE exit | TP8 decoder, all-reduce exits |
| `encoder_sp` | `on` | encoder sequence parallelism (`encoder_sp.py`) | TP8 encoder, all-reduce exits |
| `encoder_gated_oproj_kernel` | `off` | NKI gated attention output + o-proj in the encoder (`kernels/gated_oproj_kernel.py`) | |
| `encoder_rope_norm_kernel` | `off` | NKI RoPE + QK-norm in the encoder (`kernels/rope_norm_kernel.py`) | |
| `action_split_attention` | `on` | split-attention action expert (`new_split_cache`) | masked velocity graph with the projection cache |
| `action_layer_parallel_kv` | `on` | each rank produces the cross K/V of its cross layers, then one all-gather | every rank produces every layer |
| `action_kv_prefill` | `on` | the plan prefills the expert's cross K/V (`warm_actions`) | `finish` produces them after the late proprio |

`neuron_settings` refuses the combinations that no code path runs:
`decoder_cp` needs `qkv_kernel` and `moe_kernel: nkilib_i`; `encoder_sp` and
`moe_local_routing` need `nkilib_i`; the two encoder kernels need
`encoder_sp` (and `encoder_rope_norm_kernel` needs `qkv_kernel`);
`action_layer_parallel_kv` and `action_kv_prefill` need
`action_split_attention`. The MXFP8 experts use their own kernels
(`moe_mx_kernel`) and always the local routes.

## Operation notes

- Keep `neuron.cache` on a local disk. The workers also work in that
  directory: tracing opens pseudo file names such as `<unknown>` relative to
  the working directory thousands of times, and on a network file system the
  workers stall on those lookups.
- Each worker group holds one copy of the weights: 8 cores (2 trn3 chips)
  with `shared`, 16 cores (4 chips) with `per_depth`.

## Tests

The CPU tests need no device and no weights:

```bash
python -m pytest praxis/aws_trainium/tests
```

In the Neuron image, set `TORCH_DEVICE_BACKEND_AUTOLOAD=0` so that torch does
not load the Neuron backend for the CPU tests.
On a trn3 host, `tools/compare_cpu_reference.py` compares the Neuron
pipeline with the praxis pipeline on the CPU, call by call (its docstring
gives the three steps). `tools/qualify_scalar_attention.py` checks the padded-text attention kernel
on one Neuron core against the FP32 masked attention.

## Future work

- Context depths 2 and 3 (`max_context_chunks` up to 3), with padded text
  and the prepared sampler.
- Text guidance (`cfg_scale`, `cfg_video_scale` above 1.0) and other time
  grids.
- The predicted video (the video decoder of the last step).
- The single-arm and so101 checkpoints.
