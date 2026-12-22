from __future__ import annotations
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from praxis.aws_trainium.model import contract

MX_BLOCK = 32  # contraction rows of one MXFP8 scale


class _RoutedExperts(nn.Module):
    """The routed expert weights of one rank: BF16 parameters, or MXFP8 (``mxfp8=True``).

    MXFP8 holds the float8_e4m3fn values as their raw bytes in uint8 buffers (load_checkpoint
    copies the checkpoint's FP8 bytes in), with the uint8 E8M0 scales ``[E, K / 32, N]`` of
    tools/convert_mxfp8.py beside each weight. The BF16 cast of VideoActionModel leaves
    uint8 buffers alone.
    """

    def __init__(self, experts, channels, hidden, *, device=None, dtype=None, mxfp8=False):
        super().__init__()
        if not mxfp8:
            self.gate_up_weight = nn.Parameter(torch.empty(experts, channels, 2 * hidden, device=device, dtype=dtype))
            self.down_weight = nn.Parameter(torch.empty(experts, hidden, channels, device=device, dtype=dtype))
            return
        if channels % MX_BLOCK or hidden % MX_BLOCK:
            raise ValueError(f'MXFP8 experts need contraction sizes divisible by {MX_BLOCK}')
        u8 = dict(device=device, dtype=torch.uint8)
        self.register_buffer('gate_up_weight', torch.empty(experts, channels, 2 * hidden, **u8))
        self.register_buffer('gate_up_weight_scale', torch.empty(experts, channels // MX_BLOCK, 2 * hidden, **u8))
        self.register_buffer('down_weight', torch.empty(experts, hidden, channels, **u8))
        self.register_buffer('down_weight_scale', torch.empty(experts, hidden // MX_BLOCK, channels, **u8))

class _SharedExpert(nn.Module):

    def __init__(self, channels, hidden, *, device=None, dtype=None):
        super().__init__()
        self.gate_up = nn.Parameter(torch.empty(channels, 2 * hidden, device=device, dtype=dtype))
        self.down = nn.Parameter(torch.empty(hidden, channels, device=device, dtype=dtype))

class NeuronMoE(nn.Module):

    def __init__(self, *, device=None, dtype=None):
        super().__init__()
        c_in, c_hidden, num_routed = contract.TRUNK_DIM, contract.MOE_HIDDEN_DIM, contract.MOE_EXPERTS
        self.c_in, self.c_hidden, self.num_routed = (c_in, c_hidden, num_routed)
        self.top_k_routed, self.routed_scaling_factor = contract.MOE_TOP_K, contract.MOE_ROUTED_SCALE
        self.router = nn.Linear(c_in, num_routed, bias=False, device=device, dtype=dtype)
        self.routed = _RoutedExperts(num_routed, c_in, c_hidden, device=device, dtype=dtype)
        self.shared = _SharedExpert(c_in, c_hidden, device=device, dtype=dtype)
        self.register_buffer('expert_bias', torch.zeros(num_routed, device=device, dtype=torch.float32))
        self.register_buffer('log2phys', torch.arange(num_routed, device=device, dtype=torch.int64))
        self.register_buffer('phys2log', torch.arange(num_routed, device=device, dtype=torch.int64))
        self.register_buffer('expert_load_ema', torch.zeros(num_routed, device=device, dtype=dtype))
        self._compiled_sparse_partials = None
        self.requires_grad_(False)
        self.eval()

    def _start_sparse_regions(self, flat):
        indices, gates = self.routing(flat)
        physical = self.log2phys.index_select(0, indices.reshape(-1)).reshape(flat.shape[0], self.top_k_routed)
        return (physical, gates)

    def _run_chunked_expert_regions(self, flat, reduce=True, num_output_rows=None, row_mask=None):
        # reduce=False: each chunk returns its BF16 row-parallel partial (sequence parallelism).
        # num_output_rows: the real rows, then the first zero-pad rows of the last chunk (the SP pad
        # rows). A zero-pad row routes nowhere and has a zero input, so its output is zero.
        if flat.shape[0] == 0:
            return flat.clone()
        num_output_rows = flat.shape[0] if num_output_rows is None else num_output_rows
        chunk_size = self._expert_token_chunk_size
        if self._adaptive_expert_chunks:
            chunk_size = min(chunk_size, self._adaptive_chunk_tokens(flat.shape[0]))
        if not flat.shape[0] <= num_output_rows <= -(-flat.shape[0] // chunk_size) * chunk_size:
            raise ValueError('num_output_rows must lie between the real rows and the end of the last chunk')
        outputs = []
        for start in range(0, flat.shape[0], chunk_size):
            chunk = flat[start:start + chunk_size]
            valid_tokens = chunk.shape[0]
            if valid_tokens != chunk_size:
                padding = torch.zeros(chunk_size - valid_tokens, self.c_in, dtype=flat.dtype, device=flat.device)
                chunk = torch.cat((chunk, padding), dim=0)
                del padding
            extra = () if reduce else (False,)  # the TP call keeps its two-argument form
            # A whole chunk before the last one, else the last chunk's rows up to num_output_rows.
            kept = min(chunk_size, num_output_rows - start)
            if row_mask is None:
                outputs.append(self._run_padded_expert_regions(chunk, valid_tokens, *extra)[:kept])
            else:
                valid_rows = row_mask[start:start + valid_tokens]
                if valid_tokens != chunk_size:
                    valid_rows = torch.cat((valid_rows, torch.zeros(chunk_size - valid_tokens,
                        dtype=torch.bool, device=flat.device)))
                outputs.append(self._run_padded_expert_regions(
                    chunk, valid_tokens, reduce, valid_rows)[:kept])
            del chunk
        return torch.cat(outputs, dim=0)

    def _adaptive_chunk_tokens(self, rows):
        # The padded token count of a chunk that holds all the rows: the next power of two.
        return 1 << (rows - 1).bit_length()

    def routing(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if x.shape[-1] != self.c_in:
            raise ValueError('Input channels differ from c_in')
        flat = x.reshape(-1, self.c_in)
        logits = F.linear(flat.float(), self.router.weight.float())
        scores = torch.sigmoid(logits)
        _, indices = torch.topk(scores + self.expert_bias.float(), self.top_k_routed, dim=-1)
        selected = scores.gather(-1, indices)
        gates = selected / selected.sum(dim=-1, keepdim=True)
        return (indices, gates.to(flat.dtype))
