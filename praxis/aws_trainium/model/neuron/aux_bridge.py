from datetime import timedelta
import hashlib
import json
import math
import torch
import torch.distributed as dist
from praxis.aws_trainium.model import contract
from .metadata_transport import gather_broadcast, PACKET_BYTES

CURRENT_SHAPE = contract.ANCHOR_SHAPE


def shape(frames):
    return (1, contract.PACKED_LATENT_CHANNELS, frames, contract.LATENT_HEIGHT, contract.LATENT_WIDTH)


def digest(packet):
    return hashlib.sha256(memoryview(packet.numpy())).hexdigest()


def pack(value, expected):
    if not isinstance(value, torch.Tensor) or value.device.type != 'cpu' or value.dtype != torch.bfloat16 or tuple(value.shape) != expected or not value.is_contiguous() or not torch.isfinite(value).all():
        raise ValueError('Invalid finite CPU BF16 latent payload')
    return value.detach().clone().reshape(-1).view(torch.uint8)


class AuxiliaryBridge:
    def __init__(self, cpu_group, hierarchy, timeout_seconds=1200, *, payload_group):
        self.cpu_group = cpu_group
        self.payload_group = payload_group
        self.tp_group = hierarchy.attention_group
        self.global_rank = dist.get_rank()
        self.tp_rank = self.global_rank % contract.POLICY_WORKERS
        self.role = 'policy' if self.global_rank < contract.POLICY_WORKERS else 'vae'
        self.timeout_seconds = timeout_seconds
        self.closed = self.failed = False
        self.active = None
        self.reset_prepared_state()

    def reset_prepared_state(self):
        if self.active is not None:
            raise RuntimeError('Cannot reset during a request')
        self.previous = self.prefix = self.claimed = None
        self.prefix_resume_allowed = False

    def wait(self, work):
        if work.wait(timeout=timedelta(seconds=self.timeout_seconds)) is not True:
            raise TimeoutError('Auxiliary transport timed out')

    def metadata(self, phase, *, error=None, count=None, checksum=None, flag=None):
        context = self.active
        identity = [context.session_id, context.sequence_id, context.seed, phase]
        document = [identity, str(error)[:240] if error is not None else None, count, checksum, flag]
        content = json.dumps(document, separators=(',', ':')).encode()
        if len(content) > PACKET_BYTES - 4:
            raise ValueError('Auxiliary metadata is too large')
        local = torch.zeros(PACKET_BYTES, dtype=torch.uint8)
        data = len(content).to_bytes(4, 'big') + content
        local[:len(data)] = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        if phase == 'begin':
            rows = [torch.empty_like(local) for _ in range(contract.WORLD_SIZE)]
            self.wait(dist.all_gather(rows, local, group=self.cpu_group, async_op=True))
        else:
            rows = gather_broadcast(local, self.global_rank, self.cpu_group, self.timeout_seconds)
        records = []
        for row in rows:
            raw = row.numpy().tobytes()
            count = int.from_bytes(raw[:4], 'big')
            if not 0 < count <= PACKET_BYTES - 4:
                raise RuntimeError('Invalid auxiliary metadata framing')
            record = json.loads(raw[4:4 + count])
            if len(record) != 5 or record[0] != identity:
                raise RuntimeError('Auxiliary request/phase mismatch')
            records.append(record)
        if any(row[1] is not None for row in records):
            raise RuntimeError('Auxiliary worker failed: ' + repr([row[1] for row in records]))
        return records

    def begin(self, context):
        if self.closed or self.failed or self.active is not None:
            raise RuntimeError('Auxiliary bridge is unavailable')
        error = None
        if self.previous is None:
            if context.sequence_id != 0:
                error = 'Session must begin at sequence zero'
        elif (context.session_id, context.seed, context.sequence_id) != (self.previous.session_id, self.previous.seed, self.previous.sequence_id + 1):
            error = 'Noncontiguous auxiliary session'
        self.active = context
        self.agreed = self.ready = self.claim_requested = False
        self.agreement_error = None
        self.prefix_resume_allowed = False
        claims = self.metadata('begin', error=error, checksum=None if self.prefix is None else digest(self.prefix))
        present = {row[3] for row in claims if row[3] is not None}
        if len(present) > 1:
            raise RuntimeError('Prepared prefixes disagree')
        self.claimed = self.prefix if all(row[3] is not None for row in claims) else None
        self.prefix = None

    def claim_prepared_prefix(self, context):
        if context != self.active or self.role != 'policy' or self.claim_requested:
            raise RuntimeError('Invalid prefix claim')
        self.claim_requested = True
        if self.claimed is not None:
            count = (min(context.sequence_id, 3) - 1) * 6
            return dict(latents=self.claimed.view(torch.bfloat16).reshape(shape(count)).clone())

    def agreement(self, context, ready, error=None):
        invalid = error is not None or context != self.active or self.agreed or type(ready) is not bool
        value = torch.tensor([2 if invalid else int(ready)], dtype=torch.int32)
        values = [torch.empty_like(value) for _ in range(contract.POLICY_WORKERS)]
        self.wait(dist.all_gather(values, value, group=self.tp_group.cpu_group, async_op=True))
        self.agreed = True
        decisions = [item.item() for item in values]
        if any(item not in (0, 1) for item in decisions):
            self.agreement_error = 'Role preparation failed'
            raise RuntimeError(self.agreement_error)
        self.ready = all(decisions)
        return self.ready

    def agree_encoder_preparation(self, context, ready, *, error=None):
        if self.role != 'policy' or (ready and (not self.claim_requested or self.claimed is None)):
            error = 'Invalid policy preparation'
        return self.agreement(context, ready, error)

    def agree_vae_reuse(self, context, ready, *, error=None):
        return self.agreement(context, ready, error)

    def broadcast(self, packet, count, checksum):
        if self.global_rank > contract.POLICY_WORKERS:
            return packet
        if packet is None:
            packet = torch.empty(count, dtype=torch.uint8)
        self.wait(dist.broadcast(packet, src=contract.POLICY_WORKERS, group=self.payload_group, async_op=True))
        if digest(packet) != checksum:
            raise RuntimeError('Auxiliary payload integrity failed')
        return packet

    @staticmethod
    def replica_payload(records, count):
        hashes = {row[3] for row in records[8:]}
        if len(hashes) != 1 or (count > 0 and None in hashes) or any(row[2] != count for row in records[8:]) or any(row[2] is not None or row[3] is not None for row in records[:8]):
            raise RuntimeError('Auxiliary payload replicas disagree')
        return next(iter(hashes))

    def exchange_latents(self, context, *, current=None, history=None, error=None, prepared_reused=None):
        packet = None
        depth = min(context.sequence_id, 3)
        expected = shape(6 * depth) if depth else CURRENT_SHAPE
        try:
            if context != self.active:
                raise RuntimeError('Invalid active request')
            if not self.agreed:
                self.agreement(context, False, error)
            if self.agreement_error is not None:
                raise RuntimeError(self.agreement_error)
            if self.role == 'vae' and (type(prepared_reused) is not bool or prepared_reused != self.ready):
                raise RuntimeError('VAE reuse differs from role agreement')
            if error is None and self.role == 'vae':
                if (current is not None) == bool(depth) or (history is not None) != bool(depth):
                    raise ValueError('Unexpected cold/warm latents')
                packet = torch.cat([pack(history if depth else current, expected)])
        except BaseException as failure:
            error = error or failure
        records = self.metadata('latents_ready', error=error, count=None if packet is None else packet.numel(),
                                checksum=None if packet is None else digest(packet), flag=prepared_reused)
        count = math.prod(expected) * 2
        checksum = self.replica_payload(records, count)
        reuse = [row[4] for row in records[8:]]
        if any(type(item) is not bool for item in reuse) or len(set(reuse)) != 1:
            raise RuntimeError('VAE reuse replicas disagree')
        output = None
        matched = False
        error = None
        try:
            packet = self.broadcast(packet, count, checksum)
            if self.role == 'policy':
                value = packet.view(torch.bfloat16).reshape(expected).clone()
                if not torch.isfinite(value).all():
                    raise ValueError('Nonfinite received latent')
                output = (None, value) if depth else (value, None)
                if self.ready and self.claimed is not None and reuse[0]:
                    prefix = value[:, :, :(depth - 1) * 6].contiguous().reshape(-1).view(torch.uint8)
                    matched = torch.equal(prefix, self.claimed)
        except BaseException as failure:
            error = failure
        checks = self.metadata('latents_checked', error=error, flag=matched if self.role == 'policy' else None)
        self.prefix_resume_allowed = all(row[4] is True for row in checks[:8])
        return output

    def finish(self, context, error=None, *, prepared_prefix=None):
        packet = None
        warm = context.sequence_id > 0
        prefix_shape = shape(6 if context.sequence_id == 1 else 12)
        count = math.prod(prefix_shape) * 2 if warm else 0
        try:
            if context != self.active:
                raise RuntimeError('Invalid finish identity')
            if error is None and self.role == 'vae' and warm:
                packet = pack(prepared_prefix, prefix_shape)
            elif prepared_prefix is not None:
                raise ValueError('Unexpected prepared publication')
        except BaseException as failure:
            error = error or failure
        try:
            records = self.metadata('finish', error=error, count=(count if self.role == 'vae' else None),
                                    checksum=None if packet is None else digest(packet))
            checksum = self.replica_payload(records, count)
            pending, error = None, None
            if warm:
                try:
                    packet = self.broadcast(packet, count, checksum)
                    pending = packet if self.role == 'vae' else pack(packet.view(torch.bfloat16).reshape(prefix_shape), prefix_shape)
                except BaseException as failure:
                    error = failure
            self.metadata('prepared_checked', error=error, count=count, checksum=checksum)
            self.prefix, self.previous = pending, context
        except BaseException:
            self.failed = True
            self.prefix = None
            raise
        finally:
            self.active = self.claimed = None
        return dict(workers_finished=16, success=True)

    def close(self):
        if self.active is not None:
            raise RuntimeError('Cannot close an active bridge')
        if not self.closed:
            if self.global_rank <= contract.POLICY_WORKERS:
                dist.destroy_process_group(self.payload_group)
            dist.destroy_process_group(self.cpu_group)
            self.closed = True


def initialize_auxiliary_bridge(*, compile_backend='neuron', timeout_seconds=1200):
    from .hierarchical import initialize_hierarchy16
    hierarchy = initialize_hierarchy16(compile_backend=compile_backend)
    group = dist.new_group(ranks=list(range(contract.WORLD_SIZE)), backend='gloo', timeout=timedelta(seconds=timeout_seconds))
    payload_group = dist.new_group(ranks=list(range(contract.POLICY_WORKERS + 1)), backend='gloo', timeout=timedelta(seconds=timeout_seconds))
    return AuxiliaryBridge(group, hierarchy, timeout_seconds, payload_group=payload_group)
