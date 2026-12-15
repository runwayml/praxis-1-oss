from contextlib import nullcontext
import json
import logging
import numpy as np
import torch
from praxis.aws_trainium.model.contract import SEED
from .validation import require_finite
from .vae import FrameWindow


class _ContextualPolicy:
    def __init__(self, *, bridge, seed, predict_video, compute_guard):
        if seed != SEED or predict_video or bridge.role != self.role:
            raise ValueError('Invalid fixed policy configuration')
        self.bridge, self.seed, self.compute_guard = bridge, seed, compute_guard
        self.chunk_id = 0
        self.session = None
        self.failed = False
        self.context = self.staged_prefix = None
        self.reused = False

    def _discard_preparation(self):
        self.staged_prefix = None

    @torch.no_grad()
    def predict_with_context(self, frames, poses, *, request_context):
        context = request_context
        self.context = context
        self.staged_prefix = None
        self.reused = False
        self.bridge.begin(context)
        error = result = audit = None
        exchanged = False
        try:
            with self.compute_guard() as audit:
                current = history = None
                try:
                    if self.failed or context.sequence_id != self.chunk_id or context.seed != self.seed or context.predict_video or self.session not in (None, context.session_id):
                        raise RuntimeError('Policy context mismatch')
                    self.session = context.session_id
                    current, history = self._before_exchange(frames, poses)
                except BaseException as failure:
                    error = failure
                try:
                    exchanged = True
                    received = self.bridge.exchange_latents(context, current=current, history=history,
                        error=error, prepared_reused=self.reused if self.role == 'vae' else None)
                except BaseException as failure:
                    error = error or failure
                if error is None:
                    result = self._after_exchange(received, poses)
                    require_finite(result)
        except BaseException as failure:
            error = error or failure
            if not exchanged:
                try:
                    self.bridge.exchange_latents(context, error=error)
                except BaseException:
                    pass
        finally:
            try:
                if error is not None:
                    self._discard_preparation()
            except BaseException as failure:
                error = error or failure
            try:
                if error is not None:
                    logging.error('Worker %s request failed', self.bridge.global_rank, exc_info=(type(error), error, error.__traceback__))
                finished = self.bridge.finish(context, error=error,
                    prepared_prefix=self.staged_prefix)
                if error is None:
                    logging.info('Native request %s', json.dumps(dict(rank=self.bridge.global_rank,
                        role=self.role, session_id=context.session_id, sequence_id=context.sequence_id,
                        guard=audit, finish=finished)))
            except BaseException:
                self.failed = True
                self._discard_preparation()
                raise
            finally:
                self.context = self.staged_prefix = None
        if error is not None:
            self.failed = True
            raise error
        self.chunk_id += 1
        return result

    def _reset_common(self):
        self.chunk_id = 0
        self.session = None
        self.failed = False
        self.context = self.staged_prefix = None
        self.bridge.reset_prepared_state()


class AuxiliaryPolicy(_ContextualPolicy):
    role = 'policy'

    def __init__(self, model, text, *, source_stream, bridge, seed, predict_video,
                 compute_guard, encoder_preparation):
        super().__init__(bridge=bridge, seed=seed, predict_video=predict_video, compute_guard=compute_guard)
        self.model, self.text, self.source = model, text, source_stream
        self.encoder_preparation = encoder_preparation
        self.stats = source_stream.numpy_stats()
        self.poses = self.pose_rows = self.encoder_state = None

    @property
    def depth(self):
        return 0 if self.poses is None else {21: 1, 45: 2, 69: 3}[len(self.poses)]

    def reset(self):
        self._discard_preparation()
        self.poses = self.pose_rows = None
        self._reset_common()

    def _discard_preparation(self):
        self.encoder_preparation.discard()
        self.encoder_state = None
        super()._discard_preparation()

    def _before_exchange(self, frames, poses):
        rows = poses.numpy()
        if self.chunk_id:
            count = 21 if self.poses is None else 24
            incoming = rows[-(count + 1):-1]
            self.poses = incoming.copy() if self.poses is None else np.concatenate((self.poses, incoming), axis=0)
            if len(self.poses) > 69:
                self.poses = self.poses[-69:]
        self.pose_rows = rows.copy()
        claim = self.bridge.claim_prepared_prefix(self.context)
        if claim is None:
            self.bridge.agree_encoder_preparation(self.context, False)
            self.encoder_state = None
        else:
            self.encoder_state = self.encoder_preparation.prepare(claim['latents'], depth=self.depth,
                request_context=self.context,
                readiness_agreement=lambda ready: self.bridge.agree_encoder_preparation(self.context, ready))
        return None, None

    def _after_exchange(self, received, poses):
        current, history = received
        depth, rows = self.depth, self.pose_rows
        if depth == 0:
            references = [current.to(self.text.device)]
            boundaries = rows[-1:]
        else:
            # Slice on host: device slices would each need their own copy program.
            references = [history[:, :, :1].contiguous()] + [history[:, :, k * 6:(k + 1) * 6].contiguous() for k in range(depth)]
            references = [value.to(self.text.device) for value in references]
            boundaries = np.concatenate((self.poses[[0, 21, 45][:depth]], rows[-1:]), axis=0).astype(np.float32)
        proprio = torch.from_numpy(np.ascontiguousarray(self.source.normalized_proprio(boundaries, self.stats))).to(self.text.device)
        if self.bridge.prefix_resume_allowed:
            preparation = self.encoder_preparation.use(self.encoder_state, references, request_context=self.context)
        else:
            self._discard_preparation()
            preparation = nullcontext()
        try:
            with preparation:
                video, actions = self.source.predict_chunk(self.model, self.text, references, proprio,
                    seed=self.seed + self.chunk_id, predict_video=False)
        finally:
            self.encoder_state = None
        if video is not None:
            raise RuntimeError('Actions-only sampler returned video')
        relative = self.source.unpack_actions(actions, depth, self.stats)
        result = dict(chunk_id=self.chunk_id, depth=depth, actions=actions.detach().cpu(),
            relative_actions=torch.from_numpy(relative), commands=self.source.robot_commands(relative, rows[-1]),
            video_latents=None)
        self.pose_rows = None
        return result


class AuxiliaryVAEPolicy(_ContextualPolicy):
    role = 'vae'

    def __init__(self, vae, *, bridge, seed, predict_video, compute_guard,
                 frame_uploader, history_norm_compile):
        super().__init__(bridge=bridge, seed=seed, predict_video=predict_video, compute_guard=compute_guard)
        self.vae, self.frame_uploader, self.norm = vae, frame_uploader, history_norm_compile
        self.frames = self.prepared = None

    @property
    def depth(self):
        return 0 if self.frames is None else {21: 1, 45: 2, 69: 3}[len(self.frames)]

    def _discard_preparation(self):
        if self.prepared is not None:
            self.prepared.close()
        self.prepared = None
        super()._discard_preparation()

    def reset(self):
        self._discard_preparation()
        self.frames = None
        self._reset_common()

    def _before_exchange(self, frames, poses):
        clip = self.frame_uploader(frames)
        if self.chunk_id:
            count = 21 if self.frames is None else 24
            incoming = FrameWindow([clip[-(count + 1):-1]])
            self.frames = incoming if self.frames is None else self.frames[-(69 - count):] + incoming
        current = history = None
        if self.depth and self.prepared is not None:
            prepared = self.prepared
            try:
                with self.norm.history(phase='history_resume'):
                    history = prepared.complete(self.frames,
                        reuse_agreement=lambda ready: self.bridge.agree_vae_reuse(self.context, ready))
                self.reused = bool(prepared.reused)
            finally:
                prepared.close()
                self.prepared = None
        else:
            self.bridge.agree_vae_reuse(self.context, False)
            if not self.depth:
                current = self.vae.encode(FrameWindow([clip[-1:]]))
            else:
                with self.norm.history(phase='history_fresh'):
                    history = self.vae.encode(self.frames)
        # The VAE gathers chunk latents to host; each chunk was checked to run on device.
        return current, history

    def _after_exchange(self, received, poses):
        if self.frames is not None:
            count = len(self.frames)
            prefix = self.frames[max(0, count + 24 - 69):]
            with self.norm.history(phase='prepare'):
                self.prepared = self.vae.prepare(prefix, total_frames=min(count + 24, 69))
            self.staged_prefix = self.prepared.snapshot_prefix()
        return dict(chunk_id=self.chunk_id, depth=self.depth, auxiliary_vae=True, prepared_next=self.prepared is not None)
