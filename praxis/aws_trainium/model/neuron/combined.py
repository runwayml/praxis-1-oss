"""Sequential policy and VAE execution on the same eight native workers.

Only scheduling and the role handoff differ from the sixteen-worker factory.
The existing role implementations retain their model computations, host-owned
BF16 latent snapshots, prefix validation, and history/cache lifetime rules.
"""
from datetime import timedelta
import json
import logging
from pathlib import Path

import torch
import torch.distributed as dist

from praxis.aws_trainium.model import contract
from praxis.aws_trainium.model.engine import EngineRequestContext
from .aux_bridge import CURRENT_SHAPE, digest, pack, shape
from .auxiliary_vae import AuxiliaryPolicy, AuxiliaryVAEPolicy
from .backend import preflight
from .guard import native_compute_guard
from .parallel_runtime import get_tp_group
from .runtime import configure_native_runtime
from .validation import require_finite


class _StagedFrameUploader:
    """Upload once at guard entry, then supply that owned clip to the VAE.

    RankFrameUploader checks the guard's whole operation history for host
    copies. Running it before either model preserves that check's original
    meaning, without clearing or weakening the encompassing guard's tracking.
    """

    def __init__(self, uploader):
        self.uploader = uploader
        self.clear()

    def clear(self):
        self.frames = self.clip = None

    def stage(self, frames):
        if self.clip is not None:
            raise RuntimeError('Previous combined frame upload was not consumed')
        clip = self.uploader(frames)
        self.frames, self.clip = frames, clip

    def __call__(self, frames):
        if self.clip is None or frames is not self.frames:
            raise RuntimeError('Combined VAE requires the current one-use frame upload')
        clip = self.clip
        self.clear()
        return clip


class _RoleBridge:
    """The existing role methods' small bridge interface, backed by one owner."""

    def __init__(self, owner, role):
        self.owner, self.role = owner, role
        self.global_rank = owner.global_rank
        self.reset_request()

    def reset_request(self):
        self.agreed = self.ready = self.claim_requested = False

    @property
    def prefix_resume_allowed(self):
        return self.owner.prefix_resume_allowed

    def reset_prepared_state(self):
        self.owner.reset_prepared_state()

    def claim_prepared_prefix(self, context):
        if self.role != 'policy' or context != self.owner.active or self.claim_requested:
            raise RuntimeError('Invalid combined policy prefix claim')
        self.claim_requested = True
        if self.owner.claimed is not None:
            frames = (min(context.sequence_id, 3) - 1) * contract.CHUNK_FRAMES
            return dict(latents=self.owner.claimed.view(torch.bfloat16).reshape(shape(frames)).clone())

    def agreement(self, context, ready, error=None):
        if context != self.owner.active or self.agreed or type(ready) is not bool:
            error = error or RuntimeError('Invalid combined role readiness')
        if self.role == 'policy' and ready and (not self.claim_requested or self.owner.claimed is None):
            error = error or RuntimeError('Encoder readiness requires a claimed prefix')
        self.agreed = True
        records = self.owner.metadata(self.role + '_agreement', error=error, flag=ready)
        if any(type(record['flag']) is not bool for record in records):
            raise RuntimeError('Combined role readiness is not boolean')
        self.ready = all(record['flag'] for record in records)
        return self.ready

    def agree_encoder_preparation(self, context, ready, *, error=None):
        if self.role != 'policy':
            error = error or RuntimeError('Encoder agreement on the wrong role')
        return self.agreement(context, ready, error)

    def agree_vae_reuse(self, context, ready, *, error=None):
        if self.role != 'vae':
            error = error or RuntimeError('VAE agreement on the wrong role')
        return self.agreement(context, ready, error)


class CombinedBridge:
    """Eight-rank agreements and an owned local handoff; no role transport."""

    role = 'combined'
    packet_bytes = 2048

    def __init__(self, group, timeout_seconds=1200):
        self.tp_group = group
        self.global_rank = self.tp_rank = dist.get_rank()
        self.workers = contract.POLICY_WORKERS
        if (self.workers != 8 or contract.VAE_WORKERS != self.workers
                or dist.get_world_size() != self.workers
                or tuple(group.ranks) != tuple(range(self.workers))
                or dist.get_world_size(group.cpu_group) != self.workers
                or dist.get_world_size(group.device_group) != self.workers):
            raise ValueError('Combined execution requires one native TP8/VAE8 group')
        self.timeout_seconds = timeout_seconds
        self.active = None
        self.closed = self.failed = False
        self.policy = _RoleBridge(self, 'policy')
        self.vae = _RoleBridge(self, 'vae')
        self.reset_prepared_state()

    def reset_prepared_state(self):
        if self.active is not None:
            raise RuntimeError('Cannot reset during a combined request')
        self.previous = self.prefix = self.claimed = None
        self.prefix_resume_allowed = False
        self.policy.reset_request()
        self.vae.reset_request()

    def metadata(self, phase, *, error=None, count=None, checksum=None, flag=None):
        context = self.active
        identity = [context.session_id, context.sequence_id, context.seed, context.predict_video, phase]
        record = dict(identity=identity, error=None if error is None else str(error)[:240],
                      count=count, checksum=checksum, flag=flag)
        raw = json.dumps(record, separators=(',', ':'), allow_nan=False).encode()
        if len(raw) > self.packet_bytes - 4:
            raise ValueError('Combined metadata exceeds its fixed packet')
        packet = torch.zeros(self.packet_bytes, dtype=torch.uint8)
        payload = len(raw).to_bytes(4, 'big') + raw
        packet[:len(payload)] = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        peers = [torch.empty_like(packet) for _ in range(self.workers)]
        work = dist.all_gather(peers, packet, group=self.tp_group.cpu_group, async_op=True)
        if work.wait(timeout=timedelta(seconds=self.timeout_seconds)) is not True:
            raise TimeoutError('Combined metadata agreement timed out')
        records = []
        for peer in peers:
            encoded = peer.numpy().tobytes()
            length = int.from_bytes(encoded[:4], 'big')
            if not 0 < length <= self.packet_bytes - 4:
                raise RuntimeError('Invalid combined metadata framing')
            value = json.loads(encoded[4:4 + length])
            if set(value) != set(record) or value['identity'] != identity:
                raise RuntimeError('Combined request or phase disagreement')
            records.append(value)
        errors = [value['error'] for value in records if value['error'] is not None]
        if errors:
            raise RuntimeError('Combined worker failed: ' + repr(errors))
        return records

    def begin(self, context, error=None):
        if self.closed or self.failed or self.active is not None:
            raise RuntimeError('Combined bridge unavailable; failed workers require a fresh factory')
        self.active = context
        if self.previous is None:
            if context.sequence_id != 0:
                error = error or RuntimeError('Combined session must start at sequence zero')
        elif (context.session_id, context.seed, context.sequence_id) != (
                self.previous.session_id, self.previous.seed, self.previous.sequence_id + 1):
            error = error or RuntimeError('Noncontiguous combined session')
        self.policy.reset_request()
        self.vae.reset_request()
        self.prefix_resume_allowed = False
        records = self.metadata('begin', error=error,
                                checksum=None if self.prefix is None else digest(self.prefix))
        present = {record['checksum'] for record in records if record['checksum'] is not None}
        if len(present) > 1:
            raise RuntimeError('Combined prepared prefixes disagree')
        self.claimed = self.prefix if all(record['checksum'] is not None for record in records) else None
        self.prefix = None

    def handoff(self, context, current, history, reused):
        error = packet = value = None
        matched = False
        depth = min(context.sequence_id, 3)
        expected = shape(contract.CHUNK_FRAMES * depth) if depth else CURRENT_SHAPE
        try:
            if context != self.active or not self.policy.agreed or not self.vae.agreed:
                raise RuntimeError('Combined handoff requires both role agreements')
            if type(reused) is not bool or reused != self.vae.ready:
                raise RuntimeError('VAE reuse differs from combined agreement')
            if (current is not None) == bool(depth) or (history is not None) != bool(depth):
                raise ValueError('Unexpected combined cold/warm latents')
            packet = pack(history if depth else current, expected)
            value = packet.view(torch.bfloat16).reshape(expected).clone()
            if self.policy.ready and self.claimed is not None and reused:
                prefix = value[:, :, :(depth - 1) * contract.CHUNK_FRAMES].contiguous()
                matched = torch.equal(prefix.reshape(-1).view(torch.uint8), self.claimed)
        except BaseException as failure:
            error = failure
        records = self.metadata('latents_ready', error=error,
                                count=None if packet is None else packet.numel(),
                                checksum=None if packet is None else digest(packet), flag=reused)
        if (len({(record['count'], record['checksum'], record['flag']) for record in records}) != 1
                or records[0]['checksum'] is None):
            raise RuntimeError('Combined VAE latent replicas disagree')
        checks = self.metadata('latents_checked', flag=matched)
        self.prefix_resume_allowed = all(record['flag'] is True for record in checks)
        return (None, value) if depth else (value, None)

    def finish(self, context, *, error=None, prepared_prefix=None):
        packet = None
        try:
            try:
                if context != self.active:
                    raise RuntimeError('Invalid combined finish identity')
                if error is None and context.sequence_id > 0:
                    packet = pack(prepared_prefix, shape(6 if context.sequence_id == 1 else 12))
                elif prepared_prefix is not None:
                    raise ValueError('Unexpected combined prepared publication')
            except BaseException as failure:
                error = error or failure
            records = self.metadata('finish', error=error, count=0 if packet is None else packet.numel(),
                                    checksum=None if packet is None else digest(packet))
            if len({(record['count'], record['checksum']) for record in records}) != 1:
                raise RuntimeError('Combined next-prefix replicas disagree')
            self.prefix, self.previous = packet, context
            return dict(workers_finished=self.workers, success=True)
        except BaseException:
            self.failed = True
            self.prefix = None
            raise
        finally:
            self.active = self.claimed = None

    def close(self):
        if self.active is not None:
            raise RuntimeError('Cannot close an active combined bridge')
        self.reset_prepared_state()
        self.closed = True
        # The combined runtime owns and destroys both native and CPU groups.


class CombinedPolicy:
    role = 'combined'

    def __init__(self, policy, vae_policy, bridge, *, compute_guard=native_compute_guard):
        self.policy, self.vae_policy, self.bridge = policy, vae_policy, bridge
        self.compute_guard = compute_guard
        self.failed = False

    def _discard(self):
        errors = []
        self.vae_policy.frame_uploader.clear()
        for policy in (self.policy, self.vae_policy):
            try:
                policy._discard_preparation()
            except BaseException as failure:
                errors.append(failure)
        if errors:
            raise errors[0]

    def reset(self):
        if self.bridge.active is not None:
            raise RuntimeError('Cannot reset an active combined policy')
        errors = []
        self.vae_policy.frame_uploader.clear()
        for policy in (self.policy, self.vae_policy):
            try:
                policy.reset()
            except BaseException as failure:
                errors.append(failure)
        if errors:
            raise errors[0]
        # A failed collective/model state is never reused in the same worker.
        self.failed = self.bridge.failed

    def _stage(self, name, function, *, readiness=None):
        error = result = None
        try:
            result = function()
        except BaseException as failure:
            error = failure
        # If local validation failed before an in-method readiness callback,
        # join that callback so peers cannot proceed into model collectives.
        if readiness is not None and not readiness.agreed:
            try:
                readiness.agreement(self.bridge.active, False,
                    error or RuntimeError('Combined role omitted readiness agreement'))
            except BaseException as failure:
                error = error or failure
        self.bridge.metadata(name, error=error)
        return result

    @torch.no_grad()
    def predict_with_context(self, frames, poses, *, request_context):
        context = request_context
        if not isinstance(context, EngineRequestContext):
            raise TypeError('Expected immutable engine-owned context')
        # Reject before entering request cleanup: there is no active agreement
        # to finish after a prior failure, closure, or overlapping request.
        if self.failed or self.bridge.failed or self.bridge.closed or self.bridge.active is not None:
            raise RuntimeError('Combined policy requires idle live workers; failed workers need a fresh factory')
        error = result = audit = None
        try:
            if frames is None:
                error = RuntimeError('Combined workers require live state and owned frames')
            for policy in (self.policy, self.vae_policy):
                if (policy.failed or context.sequence_id != policy.chunk_id
                        or context.seed != policy.seed or context.predict_video
                        or policy.session not in (None, context.session_id)):
                    error = error or RuntimeError('Combined policy context mismatch')
                policy.context = context
                policy.staged_prefix = None
                policy.reused = False
            self.bridge.begin(context, error=error)
            for policy in (self.policy, self.vae_policy):
                policy.session = context.session_id
            with self.compute_guard() as audit:
                self._stage('frames_uploaded', lambda: self.vae_policy.frame_uploader.stage(frames))
                self._stage('encoder_prepared', lambda: self.policy._before_exchange(frames, poses),
                            readiness=self.bridge.policy)
                current, history = self._stage('vae_encoded',
                    lambda: self.vae_policy._before_exchange(frames, poses), readiness=self.bridge.vae)
                received = self.bridge.handoff(context, current, history, self.vae_policy.reused)

                def sample():
                    value = self.policy._after_exchange(received, poses)
                    require_finite(value)
                    return value

                result = self._stage('policy_sampled', sample)
                self._stage('vae_prepared', lambda: self.vae_policy._after_exchange(None, poses))
        except BaseException as failure:
            error = error or failure
        try:
            if error is not None:
                try:
                    self._discard()
                except BaseException as failure:
                    error = error or failure
                logging.error('Combined worker %s request failed', self.bridge.global_rank,
                              exc_info=(type(error), error, error.__traceback__))
            finished = self.bridge.finish(context, error=error,
                prepared_prefix=None if error is not None else self.vae_policy.staged_prefix)
            if error is not None:
                raise error
        except BaseException:
            self.failed = self.policy.failed = self.vae_policy.failed = True
            self.bridge.failed = True
            self._discard()
            raise
        finally:
            for policy in (self.policy, self.vae_policy):
                policy.context = policy.staged_prefix = None
        self.policy.chunk_id += 1
        self.vae_policy.chunk_id += 1
        logging.info('Native request %s', json.dumps(dict(rank=self.bridge.global_rank,
            role=self.role, session_id=context.session_id, sequence_id=context.sequence_id,
            guard=audit, finish=finished)))
        return result


class CombinedPolicyFactory:
    def __init__(self, config, *, tp_degree=contract.POLICY_WORKERS):
        if tp_degree != 8 or contract.POLICY_WORKERS != 8 or contract.VAE_WORKERS != 8:
            raise ValueError('Combined factory requires policy TP8 and width-parallel VAE8')
        self.config, self.policy = config, None
        self.loaded = False

    def load(self):
        from .components import load_policy_components, load_vae_components
        import torch_neuronx

        if self.loaded or not preflight(self.config)['ready']:
            raise RuntimeError('Combined factory already loaded or missing assets/native runtime')
        group = get_tp_group()
        self.auxiliary_bridge = CombinedBridge(group)
        self.worker_rank = rank = self.auxiliary_bridge.global_rank
        device = torch.device('neuron', torch_neuronx.current_device())
        configure_native_runtime(Path(self.config.cache_dir) / f'combined-tp8-vae8-rank{rank}')

        policy = self.policy_components = load_policy_components(self.config, rank=rank, device=device)
        self.model = policy.model
        self.text = policy.text
        self.load_report = policy.load_report
        self.encoder_preparation = policy.encoder_preparation

        vae = self.vae_components = load_vae_components(self.config, rank=rank, group=group, device=device)
        self.vae = vae.vae
        self.history_norm = vae.history_norm
        self.frame_uploader = _StagedFrameUploader(vae.frame_uploader)
        self.loaded = True

    def __call__(self, *, seed, predict_video):
        from praxis.aws_trainium.model.architecture import stream
        if not self.loaded or predict_video or seed != contract.SEED or self.auxiliary_bridge.failed:
            raise ValueError('Combined policy requires loaded live workers, seed1234 and actions-only output')
        if self.policy is not None:
            self.policy.reset()
        policy = AuxiliaryPolicy(self.model, self.text, source_stream=stream,
            bridge=self.auxiliary_bridge.policy, seed=seed, predict_video=False,
            compute_guard=native_compute_guard, encoder_preparation=self.encoder_preparation)
        vae_policy = AuxiliaryVAEPolicy(self.vae, bridge=self.auxiliary_bridge.vae,
            seed=seed, predict_video=False, compute_guard=native_compute_guard,
            frame_uploader=self.frame_uploader, history_norm_compile=self.history_norm)
        self.policy = CombinedPolicy(policy, vae_policy, self.auxiliary_bridge)
        return self.policy

    policy_backend = __call__

    def close(self):
        if self.policy is not None:
            self.policy.reset()
            self.policy = None
