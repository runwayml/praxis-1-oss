"""Explicit fixed-grid ablation for the shared trained timestep expression.

Install once after strict checkpoint loading and final device/dtype placement,
before compilation. Inference then uses only a device lookup. Recreate and
reload the model to change checkpoint buffers after installing these tables.
"""
import hashlib
from types import MethodType

import torch

GRID = (0., .5, 1.)


def _tensor_sha256(value):
    raw = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _lookup_forward(module, time):
    table = module._exact_timestep_table
    if table.shape != (3, module.freqs.shape[-1]):
        raise RuntimeError('Install exact timestep tables after loading checkpoint buffers')
    if any(value.dtype != torch.bfloat16 for value in (time, table, module.freqs, module.phases)):
        raise ValueError('Exact timestep lookup requires BF16 inputs and buffers')
    if time.device != table.device:
        raise ValueError('Exact timestep input and table must share a device')
    if not torch.compiler.is_compiling():
        if not bool(((time == 0) | (time == .5) | (time == 1)).all()):
            raise ValueError('Exact timestep grid is only 0, 0.5 and 1')
    indices = (time.float() * 2).to(torch.int64).reshape(-1)
    shape = time.shape if time.ndim else (1,)
    return table.index_select(0, indices).reshape(*shape, module.freqs.shape[-1])


@torch.no_grad()
def install_exact_timestep_tables(model):
    """Preserve original classes and persistent checkpoint keys; return provenance."""
    from praxis.aws_trainium.model.architecture.core import TimestepEmbedding
    tensor_count_before = len(model.state_dict())
    clocks = [('encoder', model.denoiser.encoder.t_embedding),
              ('decoder.decoder', model.denoiser.decoder.decoder.t_embedding)]
    pending, reports = [], {}
    for name, clock in clocks:
        if type(clock) is not TimestepEmbedding or 'forward' in vars(clock):
            raise ValueError('Install on the original uncompiled timestep class')
        if hasattr(clock, '_exact_timestep_table'):
            raise ValueError('Exact timestep tables are already installed')
        if clock.freqs.device.type == 'meta' or clock.phases.device.type == 'meta':
            raise ValueError('Load real checkpoint clock buffers before installation')
        if (clock.freqs.dtype != torch.bfloat16 or clock.phases.dtype != torch.bfloat16
                or clock.freqs.ndim != 2 or clock.freqs.shape[0] != 1
                or clock.phases.shape != clock.freqs.shape or clock.freqs.device != clock.phases.device):
            raise ValueError('Require matching loaded BF16 [1,dim] clock buffers')
        frequencies, phases = clock.freqs.detach().cpu(), clock.phases.detach().cpu()
        if not bool(torch.isfinite(frequencies).all() and torch.isfinite(phases).all()):
            raise ValueError('Checkpoint clock buffers must be finite')
        if set(clock.state_dict()) != {'freqs', 'phases'}:
            raise ValueError('Unexpected persistent timestep checkpoint schema')
        times = torch.tensor(GRID, dtype=torch.bfloat16, device='cpu')
        # Pinned training TimestepEmbedding.forward, modulation_dtype='mixed'.
        # Preserve the BF16 rounding between each subsequent scalar operation.
        phase = (times[:, None].float() * frequencies.float() + phases.float()).bfloat16()
        table = (phase * 2 * torch.pi).cos() * .5
        # Validate against this worktree's actual unchanged original CPU class.
        # Its constructor must not change the caller's RNG stream.
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            original = TimestepEmbedding(dim=frequencies.shape[-1]).bfloat16().eval()
        original.load_state_dict({'freqs': frequencies, 'phases': phases}, strict=True)
        expected = original(times)
        table_hash, expected_hash = _tensor_sha256(table), _tensor_sha256(expected)
        if table_hash != expected_hash or table.shape != expected.shape:
            raise ValueError('Fixed-grid expression differs from the actual original CPU timestep class')
        pending.append((clock, table.to(clock.freqs.device).contiguous()))
        reports[name] = dict(original_class=type(clock).__module__+'.'+type(clock).__qualname__,
            grid=list(GRID), shape=list(table.shape), dtype=str(table.dtype),
            freqs_sha256=_tensor_sha256(frequencies), phases_sha256=_tensor_sha256(phases),
            table_sha256=table_hash, original_cpu_sha256=expected_hash,
            original_cpu_bit_exact=True, persistent_keys=['freqs', 'phases'])
    # Validate both clocks before altering either model instance.
    for clock, table in pending:
        clock.register_buffer('_exact_timestep_table', table, persistent=False)
        clock.forward = MethodType(_lookup_forward, clock)
        assert set(clock.state_dict()) == {'freqs', 'phases'}
    tensor_count_after = len(model.state_dict())
    assert tensor_count_before == tensor_count_after
    return dict(enabled=True, profile='exact-trained-timestep-table',
        source='praxis.aws_trainium.model.architecture.core.TimestepEmbedding.forward with mixed modulation',
        preparation='CPU once after strict load; native BF16 device lookup per inference',
        sampler_euler_unchanged=True, persistent_checkpoint_schema_unchanged=True,
        persistent_tensor_count_before=tensor_count_before, persistent_tensor_count_after=tensor_count_after,
        towers=reports)
