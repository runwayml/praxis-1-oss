"""Split the native causal VAE around the final required camera frame.

Inputs are immutable, normalized, rank-local FP32 TCHW clips produced by the
frame uploader. A fresh request supplies 68 frames; a rolling request supplies
only 23 new frames and retains the previous request's 45-frame prefix by view.
Ingestion encodes through frame 64 and buffers frames 65--67. Completion joins
those three frames with frame 68 into one contiguous causal four-frame group.

All encoding, device concatenation, latent CPU copies, and finite validation
happen inside ingest(), complete(), or defer_next(). The caller charges frame
upload/normalization and owns phase clocks and the outer native guard. reset()
and metadata() perform no model work or tensor copies.
"""

from copy import deepcopy

import torch

from .guard import native_compute_guard
from .vae import FrameWindow


class StreamingVAE:
    """One live request and one single-use deferred prefix per worker.

    ``readiness_agreement(phase, local_ready)`` must return a unanimous bool.
    Missing or misbound deferred state fails closed without fresh re-encoding.
    Uploaded clips must remain immutable while this adapter retains their views.
    """

    total_frames = 69
    arrived_frames = 68
    encoded_frames = 65
    known_frames = 45
    known_latents = 12
    full_latents = 18
    advance_frames = 24

    def __init__(self, vae, history_norm, *, readiness_agreement=None):
        self.vae = vae
        self.history_norm = history_norm
        self.readiness_agreement = readiness_agreement
        self._validate_owner()
        if readiness_agreement is not None and not callable(readiness_agreement):
            raise TypeError('readiness_agreement must be callable or None')
        self._state = 'idle'
        self._prepared = None
        self._buffered = None
        self._full_pixels = None
        self._request_id = None
        self._window_start = None
        self._deferred_start = None
        self._deferred_request_id = None
        self._metadata = {}

    def _validate_owner(self):
        if (self.vae.device.type != 'neuron'
                or self.vae.encode_chunk_frames != 4
                or self.vae.precision_recipe != 'source_fp16'
                or self.history_norm.vae is not self.vae):
            raise ValueError('Require the owned native source_fp16 group4 VAE')
        self.history_norm.assert_idle_owned(self.vae)

    @property
    def incoming_frames(self):
        """Number of newly arrived frames required by the next ingest call."""
        if self._state not in ('idle', 'deferred'):
            raise RuntimeError('Reset or defer the previous request before ingestion')
        return self.arrived_frames - (self.known_frames if self._state == 'deferred' else 0)

    def metadata(self):
        """Owned JSON-safe evidence; acquiring it performs no tensor work."""
        return deepcopy(self._metadata)

    def _pixels(self, pixels, frames):
        if (not isinstance(pixels, torch.Tensor) or pixels.ndim != 4
                or pixels.shape[0] != frames or pixels.requires_grad):
            raise ValueError(f'Expected {frames} normalized rank-local TCHW frames')
        window = FrameWindow((pixels,))
        self.vae._validate_pixels(window)
        return window

    def _agree(self, phase, local_ready):
        local_ready = bool(local_ready)
        agreed = (local_ready if self.readiness_agreement is None else
                  self.readiness_agreement(phase, local_ready))
        if type(agreed) is not bool or (agreed and not local_ready):
            raise RuntimeError('VAE agreement accepted a locally invalid prefix')
        return agreed

    @staticmethod
    def _request(request_id):
        if not isinstance(request_id, str) or not request_id:
            raise ValueError('Require a nonempty request_id string')

    def _bound(self, request_id, state):
        self._request(request_id)
        if request_id != self._request_id or self._state != state:
            raise RuntimeError(f'Expected this request in {state} state, got {self._state}')

    def _release(self):
        if self._prepared is not None:
            self._prepared.close()
        self._prepared = None
        self._buffered = None
        self._full_pixels = None

    def _fail(self):
        self._release()
        self._state = 'failed'
        self._metadata['state'] = self._state

    def reset(self):
        if self._state == 'closed':
            raise RuntimeError('A closed streaming VAE cannot be reset')
        self._release()
        self._state = 'idle'
        self._request_id = None
        self._window_start = None
        self._deferred_start = None
        self._deferred_request_id = None
        self._metadata = {}

    def close(self):
        self._release()
        self._state = 'closed'
        self._metadata['state'] = self._state

    def _packed_shape(self, value, frames):
        if (not isinstance(value, torch.Tensor)
                or tuple(value.shape) != (1, 192, frames, 8, 39)
                or value.dtype != torch.bfloat16 or value.device.type != 'cpu'
                or value.requires_grad):
            raise RuntimeError('VAE changed the packed CPU BF16 history contract')
        if not value.is_contiguous() or not bool(torch.isfinite(value).all()):
            raise RuntimeError('Published VAE latents must be finite and contiguous')

    def _snapshot_known45(self, prepared):
        if not prepared.is_ready(prefix_frames=65, total_frames=69):
            raise RuntimeError('Unexpected prepared65 cache layout')
        # Preserve the native host cache: complete() copies only the remaining
        # six latent slices, and rolling ingestion reuses its twelve host copies.
        value = prepared.snapshot_encoded_prefix(frames=self.known_frames)
        self._packed_shape(value, self.known_latents)
        return value

    @torch.no_grad()
    def ingest(self, incoming_device, *, total_frames=69, request_id,
               window_start=None):
        """Encode 68 fresh or 23 new frames; return the 45-frame CPU prefix.

        Sequential requests advance exactly 24 rows and consume the preceding
        deferred prefix. The final required frame is never supplied here.
        """
        self._request(request_id)
        incoming_count = self.incoming_frames
        if type(total_frames) is not int or total_frames != self.total_frames:
            raise ValueError('This response protocol requires 69-frame windows')
        rolling = self._state == 'deferred'
        if window_start is None:
            window_start = self._deferred_start if rolling else 0
        if type(window_start) is not int or window_start < 0:
            raise ValueError('window_start must be a nonnegative integer')
        if rolling and (window_start != self._deferred_start
                        or request_id == self._deferred_request_id):
            raise RuntimeError('Deferred VAE prefix belongs to a different next window')
        incoming = self._pixels(incoming_device, incoming_count)
        self._request_id = request_id
        self._window_start = window_start
        stop = window_start + self.total_frames
        self._metadata = dict(
            request_id=request_id, state='ingesting', window_rows=[window_start, stop],
            stop_exclusive=stop, final_required_row=stop - 1,
            ingest_rows=[window_start, stop - 1], ingest_frame_count=68,
            incoming_rows=[stop - 1 - incoming_count, stop - 1],
            incoming_frame_count=incoming_count,
            encoded_rows=[window_start, window_start + 65], encoded_frame_count=65,
            buffered_rows=[window_start + 65, stop - 1], buffered_frame_count=3,
            response_arrival_rows=[stop - 1, stop], response_arrival_frame_count=1,
            response_encoding_rows=[window_start + 65, stop],
            response_encoding_frame_count=4,
            known_prefix_rows=[window_start, window_start + 45],
            known_prefix_latent_count=12,
            reused_prefix_frame_count=45 if rolling else 0,
            ingest_new_encoded_frame_count=20 if rolling else 65,
            state_origin='deferred_prefix' if rolling else 'fresh_bootstrap',
            origin_request_id=self._deferred_request_id if rolling else None,
            deferred_next_window_rows=[window_start + 24, stop + 24],
            deferred_prefix_rows=[window_start + 24, stop],
            final_frame_seen_during_ingest=False,
            charged_work=dict(
                ingest=['input_metadata_validation', 'owned_prefix_rank_agreement',
                        'VAE_complete_groups', 'known45_CPU_copy_and_finite_validation'],
                complete=['final_input_metadata_validation', 'final4_device_concat',
                          'prefix_storage_identity_and_rank_agreement', 'final_VAE_group',
                          'remaining_latents_CPU_copy_and_finite_validation'],
                deferred=['retained45_frame_views', 'VAE_complete_groups',
                          'next45_CPU_copy_and_finite_validation'],
                caller=['prefix_and_final_pixel_uploads', 'pixel_normalization',
                        'phase_synchronizations', 'policy_prefill_setup_sample',
                        'output_conversion']),
            uncharged_model_or_context_work=[],
        )
        try:
            with native_compute_guard(), self.vae._lock:
                if rolling:
                    prepared = self._prepared
                    ready = (prepared is not None and prepared.is_ready(
                        prefix_frames=45, total_frames=69, published_frames=45))
                    if not self._agree('ingest_reuse', ready):
                        raise RuntimeError('Deferred 45 cache is missing or invalid on a rank')
                    with self.history_norm.history('history_resume'):
                        prepared.extend_prefix(incoming[:20])
                else:
                    if self._agree('ingest_reuse', False):
                        raise RuntimeError('Fresh bootstrap cannot accept deferred reuse')
                    with self.history_norm.history('history_fresh'):
                        self._prepared = self.vae.prepare(incoming[:65], total_frames=69)
                self._buffered = incoming.chunk(incoming_count - 3, incoming_count)
                known = self._snapshot_known45(self._prepared)
                self._state = 'ingested'
                self._metadata['state'] = self._state
                return known
        except BaseException:
            self._fail()
            raise

    @torch.no_grad()
    def complete(self, final_frame_device, *, request_id):
        """Consume the final normalized frame and return packed CPU latents."""
        self._bound(request_id, 'ingested')
        try:
            self._pixels(final_frame_device, 1)
            with native_compute_guard(), self.vae._lock:
                # _PreparedPrefix matches the original 65 frames by storage
                # identity. Only the final four frames need a device copy.
                final_group = torch.cat((self._buffered, final_frame_device), dim=0)
                self._full_pixels = self._prepared.window_with_suffix(FrameWindow((final_group,)))
                self._buffered = None

                def require_reuse(equal):
                    if not self._agree('complete_reuse', equal):
                        raise RuntimeError('Streaming completion cannot silently encode fresh history')
                    return True

                with self.history_norm.history('history_resume'):
                    value = self._prepared.complete(self._full_pixels, reuse_agreement=require_reuse)
                self._packed_shape(value, self.full_latents)
                if not self._prepared.reused:
                    raise RuntimeError('Streaming completion did not consume its prepared cache')
                self._prepared.close()
                self._prepared = None
                self._state = 'completed'
                self._metadata['state'] = self._state
                self._metadata['complete_reused'] = True
                self._metadata['complete_latent_count'] = self.full_latents
                return value
        except BaseException:
            self._fail()
            raise

    @torch.no_grad()
    def defer_next(self, *, request_id):
        """Prepare the current window's last 45 images for its successor."""
        self._bound(request_id, 'completed')
        try:
            with native_compute_guard(), self.vae._lock:
                with self.history_norm.history('prepare'):
                    self._prepared = self.vae.prepare(self._full_pixels[24:], total_frames=69)
                value = self._prepared.snapshot_prefix()
                self._packed_shape(value, self.known_latents)
                self._full_pixels = None
                self._deferred_start = self._window_start + self.advance_frames
                self._deferred_request_id = request_id
                self._state = 'deferred'
                self._metadata['state'] = self._state
                self._metadata['deferred_prepared_frame_count'] = 45
                self._metadata['deferred_prepared_latent_count'] = 12
                return value
        except BaseException:
            self._fail()
            raise
