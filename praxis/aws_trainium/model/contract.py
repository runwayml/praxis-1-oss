"""Fixed model and benchmark specification; importing this must not load Torch."""

from praxis.aws_trainium.parallelism import tp_degree_from_env

TRUNK_DIM = 3072
TEXT_DIM = 2048
REGISTER_TOKENS = 4
TEXT_TOKENS = 13
ENCODER_TAP_BLOCKS = (0, 2, 4, 6, 7, 9, 11, 13)
MOE_EXPERTS = 128
MOE_TOP_K = 8
MOE_HIDDEN_DIM = 1280
MOE_ROUTED_SCALE = 2.5

LATENT_CHANNELS = 48
SPATIAL_PATCH_SIZE = 2
PACKED_LATENT_CHANNELS = LATENT_CHANNELS * SPATIAL_PATCH_SIZE**2
LATENT_HEIGHT, LATENT_WIDTH = 8, 39
CHUNK_FRAMES = 6
MAX_HISTORY = 3
ACTION_DIM = 20
ACTION_PATCH_SIZE = 4
ACTION_PATCH_DIM = ACTION_DIM * ACTION_PATCH_SIZE

FRAMES_SHAPE = (25, 3, 256, 1248)
POSES_SHAPE = (FRAMES_SHAPE[0], 16)
TEXT_SHAPE = (1, TEXT_TOKENS, TEXT_DIM)
ANCHOR_SHAPE = (1, PACKED_LATENT_CHANNELS, 1, LATENT_HEIGHT, LATENT_WIDTH)
HISTORY_SHAPE = (1, PACKED_LATENT_CHANNELS, CHUNK_FRAMES, LATENT_HEIGHT, LATENT_WIDTH)
FUTURE_SHAPE = HISTORY_SHAPE
DECODER_SHAPE = (1, LATENT_CHANNELS, CHUNK_FRAMES,
                 LATENT_HEIGHT * SPATIAL_PATCH_SIZE, LATENT_WIDTH * SPATIAL_PATCH_SIZE)
ACTIONS_SHAPE = (1, CHUNK_FRAMES, ACTION_PATCH_DIM)
CHUNK_TOKENS = CHUNK_FRAMES * LATENT_HEIGHT * LATENT_WIDTH
ENCODER_GLOBAL_TOKENS = REGISTER_TOKENS + TEXT_TOKENS + LATENT_HEIGHT * LATENT_WIDTH
DECODER_CHUNK_TOKENS = CHUNK_TOKENS * SPATIAL_PATCH_SIZE**2
# Source positional slots are retained, but each prediction selects only one future.
SOURCE_HISTORY_SLOTS = MAX_HISTORY
SOURCE_FUTURE_SLOTS = 4
ENCODER_SOURCE_TOKENS = ENCODER_GLOBAL_TOKENS + (SOURCE_HISTORY_SLOTS + SOURCE_FUTURE_SLOTS) * CHUNK_TOKENS
DECODER_SOURCE_TOKENS = REGISTER_TOKENS + SOURCE_FUTURE_SLOTS * DECODER_CHUNK_TOKENS

TIMESTEPS = (1.0, 0.5, 0.0)
STEPS = len(TIMESTEPS) - 1
SEED = 1234
SESSIONS = 3
WARMUP_SESSIONS = 1
REQUESTS = 8
HISTORY_COUNTS = tuple(min(index, MAX_HISTORY) for index in range(REQUESTS))
FUTURE_CHUNKS = 1
# The TP/EP degree: 8 on trn3, 4 on one trn2.3xlarge. It comes from the
# environment (neuron.tp_degree of the serve config sets it before this import,
# see praxis.aws_trainium.parallelism).
POLICY_WORKERS = tp_degree_from_env()
VAE_WORKERS = POLICY_WORKERS
WORLD_SIZE = POLICY_WORKERS + VAE_WORKERS
PHYSICAL_DEVICES = (0, 1, 2, 3)
EXPERT_TOKEN_CHUNK_SIZE = 8192

# The features of the Neuron path. worker.configure_features sets the switches of
# the serve config's neuron block (serve/config.py FEATURE_SWITCHES) before the
# model modules import; the other keys are fixed.
ENABLED_FEATURES = dict(
    encoder_rope_norm_kernel=False,
    encoder_gated_output_projection_kernel=False,
    # encoder_sequence_parallel: the encoder residual stream (norms, residual adds) is token
    # sharded on the TP8 group, Megatron style (model/neuron/parallel.py sp_*, encoder_sp.py).
    # Each attention and FFN all-gathers its BF16 input at its column-parallel entry and
    # reduce-scatters its BF16 partial at its row-parallel exit, in place of the TP all-reduce;
    # each action tap is gathered to the whole sequence. The sequence pads to a multiple of 8
    # for the collectives; the token-wise dense FFN also runs on the pad rows. The action
    # expert keeps the whole sequence.
    encoder_sequence_parallel=False,
    decoder_cp8=False,
    target_pruning=True,
    encoder_prefix_reuse=True,
    vae_norm_fusion=True,
    vae_width_parallel=True,
    vae_nki_convolutions=True,
    vae_residual_domains=True,
    vae_stage_domains=True,
    native_flash_attention=True,
    native_sparse_moe=True,
    expert_parallel=True,
    expert_parallel_size=POLICY_WORKERS,
    suppress_padding_routes=True,
    expert_local_accumulation=True,
    owned_vae_frame_snapshot=True,
    auxiliary_vae=True,
    rank_local_frame_upload=True,
    encoder_prefix_preparation=True,
    auxiliary_metadata_gather_broadcast=True,
    auxiliary_payload_policy_group=True,
    vae_history_norm_compile=True,
    action_projection_cache=True,
    # action_expert_layer_parallel: the split-attention action expert (model/chunk_policy/action_expert.py)
    # splits its cross-layer K/V production over action_expert_layer_parallel_degree TP ranks: each
    # rank projects the K/V of num_cross_layers / degree contiguous cross layers inside the two step
    # graphs, and one BF16 all-gather over the TP group shares them. The degree must divide the
    # cross-layer count and be the TP group size. False: every rank produces every layer's K/V.
    action_expert_layer_parallel=True,
    action_expert_layer_parallel_degree=POLICY_WORKERS,
    # action_split_attention: the action expert runs its split-attention graphs (new_split_cache).
    # False: the masked velocity graph with the projection cache (new_projection_cache), the
    # path before the split; it has no layer-parallel K/V and no prefill.
    action_split_attention=True,
    # action_kv_prefill: the plan of a call prefills the split expert's cross K/V of both Euler
    # steps (prepared_sampler.warm_actions). False: finish produces them after the late proprio.
    action_kv_prefill=True,
    # One compiled graph per model (VAE chunk, encoder prefix/forward, decoder,
    # action expert); no per-block or per-stage regions.
    full_model_graphs=True,
    adaptive_expert_chunks=True,
    expert_token_chunk_size=EXPERT_TOKEN_CHUNK_SIZE,
    # nkilib projection kernels. Built from loaded weights at compile time by
    # MultiheadAttention/SwiGLUFFN.prepare_kernels() (model/architecture/core.py)
    # and called inside those modules' forward -- no monkey-patching, mirroring
    # the MoE kernel. QKV is on; MLP and output-projection are numerically
    # correct but default off at this model's scale.
    qkv_projection_kernel=True,
    mlp_projection_kernel=False,
    output_projection_kernel=False,
    # Routed expert split on the 8 policy ranks (model/neuron/expert_parallel.py).
    # moe_tp_degree: the ranks form 8 / moe_tp_degree expert groups. Each group holds
    # 16 * moe_tp_degree experts, and each rank of a group holds 1280 / moe_tp_degree of
    # the intermediate size of each of these experts. 1 is EP8, and 8 is TP8. The value
    # is 1, 2, 4 or 8. The default is 1.
    moe_tp_degree=1,
    # moe_kernel: 'runway' (sparse_moe_ep_accumulate_nki.py), 'nkilib_b' (the nkilib shard_on_block
    # v2 hybrid kernel; its dynamic loop stops at the padding blocks) or 'nkilib_i'
    # (the nkilib shard_on_I hybrid kernel; it runs the active blocks only, and it needs block
    # size 256), for each moe_tp_degree (moe_cte_partials.py). moe_nkilib_block_size: the
    # block size of the two nkilib kernels: 128, 256, 512 or 1024 ('nkilib_i' needs 256 or more).
    # The default is 'nkilib_i' with block 256.
    moe_kernel='nkilib_i',
    moe_nkilib_block_size=256,
    # Optional exact local routing metadata and gate-weight construction.
    moe_local_lookup=False,
    # moe_nkilib_skip_weight: the 'nkilib_b' kernel does not load the weights again for a block of
    # the same expert as its previous block. It keeps one whole expert in SBUF: at EP8 that is
    # 23.6 MB of BF16 weights, which does not fit on trn2 or trn3 (NCC_INKI016, stack out of memory).
    moe_nkilib_skip_weight=False,
    # MXFP8 routed experts (assets from tools/convert_mxfp8.py, TRN3 only) run the nkilib MX
    # kernel of moe_mx_kernel (moe_cte_mx.py): 'nkilib_b' (bwmm_shard_on_block_mx) or 'nkilib_i'
    # (the shard_on_I MX hybrid); moe_kernel is the kernel of BF16 experts. The MX kernels take
    # moe_nkilib_block_size too, and these four apply to them only:
    # moe_mx_skip_weight: 'nkilib_b' does not load the weights of a block of the same expert as its
    # previous block (skip_token is always on). moe_nkilib_skip_weight is BF16 only.
    # moe_nkilib_static_blocks: the blocks of the static loop, from the unpadded token count:
    # 'auto', 'valid', 'lower', 'balanced' or 'zero' (moe_mx_layout.static_block_count).
    # moe_nkilib_packed_scales: 'nkilib_b' loads each expert's scales in the packed layout.
    # moe_nkilib_pad_intermediate: 'nkilib_b' pads the intermediate to a multiple of 512 (1280 to
    # 1536) instead of keeping a partial last tile.
    # The defaults: 'nkilib_b', block 256, skip_weight, 'lower', packed scales, I 1280. Block 512
    # with skip_weight runs out of SBUF (NCC_INKI016).
    moe_mx_kernel='nkilib_b',
    moe_mx_skip_weight=True,
    moe_nkilib_static_blocks='lower',
    moe_nkilib_packed_scales=True,
    moe_nkilib_pad_intermediate=False,
    # moe_mx_prequant ('nkilib_b' only): each MXFP8 MoE layer runs its input RMSNorm, its router
    # and the MX quantization of its input in nkilib rmsnorm_mx_prefill, which packs the MXFP8
    # hidden states, their scales and the gates of all experts into one row per token; the MX
    # kernel gathers those rows and quantizes no hidden states (moe_cte_mx.make_mx_prequant_moe).
    # The router then contracts BF16 x * gamma, not the BF16 normed input. False quantizes the
    # hidden states inside the MX kernel.
    moe_mx_prequant=True,
)

def describe():
    return {name: value for name, value in globals().items() if name.isupper()}
