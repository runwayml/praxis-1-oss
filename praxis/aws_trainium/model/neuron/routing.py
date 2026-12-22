import math

import nki
import torch
from praxis.aws_trainium.model.contract import MOE_EXPERTS, MOE_TOP_K, POLICY_WORKERS
from nkilib.core.subkernels.find_nonzero_indices import find_nonzero_indices
from nkilib.core.subkernels.indexed_flatten import indexed_flatten
from torch_neuronx import wrap_nki


_find_nonzero = nki.jit()(find_nonzero_indices)
_indexed_flatten = nki.jit()(indexed_flatten)


def build_blockwise_mapping(expert_affinities, num_local_experts, num_experts_per_token,
                            block_size, moe_group=None, tp_degree=1,
                            padding_mask=None, rank=None):
    if moe_group is not None or type(tp_degree) is not int or tp_degree != 1:
        raise ValueError('Only unsharded local expert mapping is supported')
    if padding_mask is not None or rank is not None:
        raise ValueError('Padding and rank overrides are unsupported')
    if any(type(value) is not int for value in
           (num_local_experts, num_experts_per_token, block_size)):
        raise ValueError('Expert geometry must use integers')
    # An expert group of moe_tp_degree ranks holds 16 * moe_tp_degree experts.
    local_counts = tuple(MOE_EXPERTS // POLICY_WORKERS * tp for tp in (1, 2, 4, 8))
    if (num_local_experts not in local_counts or num_experts_per_token != MOE_TOP_K
            or block_size not in (128, 256, 512, 1024)):
        raise ValueError('Expected 16, 32, 64 or 128 local experts, top eight, and block size 128 to 1024')
    if expert_affinities.ndim != 2 or expert_affinities.shape[1] != num_local_experts:
        raise ValueError('Expected a tokens-by-local-experts tensor')
    if expert_affinities.dtype != torch.float32:
        raise ValueError('Expert affinities must use float32')
    total_tokens = expert_affinities.shape[0]
    chunk_size = min(total_tokens, 16384)
    f_len = min(128, total_tokens // 16)
    if (total_tokens < 128 or chunk_size % 128 or total_tokens % chunk_size
            or total_tokens % f_len or (total_tokens // f_len) % 16):
        raise ValueError('Unsupported native routing geometry')
    device = expert_affinities.device
    expert_mask = (expert_affinities != 0).to(torch.float32)
    find = wrap_nki(_find_nonzero)
    flatten = wrap_nki(_indexed_flatten)
    col_start = torch.tensor([0], dtype=torch.int32, device=device)
    indices, tokens_per_expert = find[2](input_tensor=expert_mask,
        col_start_id=col_start, n_cols=num_local_experts, chunk_size=chunk_size)
    blocks_per_expert = ((tokens_per_expert + block_size - 1) // block_size).to(torch.long)
    total_local_tokens = total_tokens * min(num_experts_per_token, num_local_experts)
    num_blocks = min(math.ceil((total_local_tokens - (num_local_experts - 1)) / block_size)
                     + num_local_experts - 1, total_local_tokens)
    rolling_sum = torch.zeros(1, 1, dtype=torch.float32, device=device)
    tril = torch.tril(torch.ones(num_local_experts, num_local_experts,
                                dtype=torch.float32, device=device))
    inclusive_cumsum = torch.cat([rolling_sum + torch.matmul(
        tril, blocks_per_expert.unsqueeze(1).to(torch.float32))], dim=0).to(torch.long)
    zero = torch.zeros(1, 1, dtype=inclusive_cumsum.dtype, device=device)
    cumulative_blocks_per_expert = torch.cat([zero, inclusive_cumsum[:-1]], dim=0)
    row_offsets = cumulative_blocks_per_expert * (block_size // f_len)
    padded = flatten[2](input_tensor=indices, f_len=f_len,
        output_len=num_blocks * block_size + total_tokens,
        row_offsets=row_offsets.reshape(-1).to(torch.int32),
        row_offsets_start=torch.tensor([0], dtype=torch.int32, device=device),
        padding_val=-1)
    token_position_to_id = padded[:num_blocks * block_size].clone()
    block_ids = torch.arange(num_blocks, device=device, dtype=torch.int32)
    block_to_expert = torch.sum(
        block_ids.unsqueeze(0) >= cumulative_blocks_per_expert[1:], dim=0).to(torch.int32)
    conditions = torch.any(token_position_to_id.view(num_blocks, block_size) != -1,
                           dim=1).to(torch.int32)
    return (expert_affinities.view(-1, 1), token_position_to_id.to(torch.int32),
            block_to_expert.to(torch.int32), conditions)
