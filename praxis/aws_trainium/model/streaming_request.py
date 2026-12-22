"""Measured streaming orchestration with injected clocks and device synchronization.

The benchmark owns model loading, distributed agreement and output validation.
This module owns the actual phase order and can run against CPU test doubles.
"""
from contextlib import contextmanager
import json
from pathlib import Path
import time

from praxis.aws_trainium.model import contract
from praxis.aws_trainium.model.streaming_protocol import PREPARATION_PHASES, WINDOW_FRAMES


def upload_pixels(frames, uploader):
    """Crop/copy raw uint8 TCHW pixels; normalization is charged separately."""
    import torch
    if (not isinstance(frames, torch.Tensor) or frames.device.type != 'cpu'
            or frames.dtype != torch.uint8 or frames.ndim != 4
            or tuple(frames.shape[1:]) != tuple(contract.FRAMES_SHAPE[1:])
            or frames.shape[0] < 1):
        raise ValueError('Expected nonempty owned CPU uint8 TCHW frames')
    begin, end = uploader.pixel_span
    return frames[..., begin:end].contiguous().to(uploader.device)


def normalize_pixels(pixels, uploader):
    """Run the baseline normalization graph within ingestion or response."""
    import torch
    if pixels.device != uploader.device or pixels.dtype != torch.uint8:
        raise ValueError('Expected uploaded rank-local uint8 pixels')
    normalized = uploader.normalize(pixels)
    if (normalized.device != pixels.device or normalized.dtype != torch.float32
            or normalized.shape != pixels.shape or not normalized.is_contiguous()):
        raise RuntimeError('Invalid normalized rank-local TCHW pixels')
    return normalized


class PhaseRecorder:
    def __init__(self, record, *, synchronize, clock=time.perf_counter_ns):
        self.record = record
        self.synchronize = synchronize
        self.clock = clock

    def measure(self, name, function, *, response_part=False, start_ns=None):
        event = dict(start_ns=start_ns, status='not_completed')
        bucket = 'response_components' if response_part else 'components'
        self.record[bucket][name] = event
        try:
            if start_ns is None:
                self.synchronize()
                start_ns = self.clock()
                event['start_ns'] = start_ns
            value = function()
            self.synchronize()
        except BaseException as error:
            event.update(end_ns=self.clock(), status='failed', synchronized=False,
                         error=f'{type(error).__name__}: {error}')
            event['wall_seconds'] = None if start_ns is None else (event['end_ns'] - start_ns) / 1e9
            raise
        event.update(end_ns=self.clock(), status='completed', synchronized=True)
        event['wall_seconds'] = (event['end_ns'] - start_ns) / 1e9
        return value


class ProfileWriter:
    """Persist each completed or failed request, outside its measured phases."""

    def __init__(self, directory, rank):
        self.path = Path(directory) / f'rank{rank:02d}.json'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rank = rank
        self.records = []

    def _save(self, record):
        self.records.append(record)
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(schema_version=1, rank=self.rank,
                                            requests=self.records),
                                        indent=2, allow_nan=False) + '\n')
        temporary.replace(self.path)

    @contextmanager
    def request(self, record):
        try:
            yield record
        except BaseException as error:
            record.update(status='failed', error=f'{type(error).__name__}: {error}')
            try:
                self._save(record)
            except BaseException as save_error:
                error.add_note(f'Failed to persist request profile: {save_error}')
            raise
        else:
            self._save(record)


def measure_request(*, request, item, context, policy, vae, uploader, device,
                    record, synchronize, compute_guard, clock=time.perf_counter_ns,
                    upload=upload_pixels, normalize=normalize_pixels):
    """Execute the production phase sequence and return output plus CPU history.

    Reset work precedes the worker span, as in the original benchmark.
    Input uploads and output conversion are reported but excluded from busy time.
    Response and deferred begin exactly at their preceding device-ready events.
    """
    policy.reset()
    if request['reset']:
        vae.reset()
    record.update(
        status='not_completed', components={}, response_components={},
        frame_device_dtype='torch.uint8', normalized_frame_dtype='torch.float32',
        frame_layout='TCHW', prefix_uploaded_frames=vae.incoming_frames,
        final_observed_row=item['final_observed_row'], observed_rows=item['observed_rows'])
    record['worker_start_ns'] = clock()
    timer = PhaseRecorder(record, synchronize=synchronize, clock=clock)
    timed = timer.measure
    response_values = {}
    try:
        with compute_guard() as guard:
            prefix = timed('prefix_upload', lambda: upload(
                item['window'][-(vae.incoming_frames + 1):-1], uploader))
            known = timed('ingestion', lambda: vae.ingest(
                normalize(prefix, uploader), total_frames=WINDOW_FRAMES,
                request_id=request['request_id'], window_start=item['observed_rows'][0]))
            timed('prefill', lambda: policy.prefill(known, context))
            staged = timed('early_setup', lambda: dict(
                boundary_poses=item['boundary_poses'].numpy().copy(),
                final_frame=item['window'][-1:]))
            final = timed('final_upload', lambda: upload(staged['final_frame'], uploader))
            record['final_frame_input_ready_ns'] = record['components']['final_upload']['end_ns']

            def response():
                normalized = timed('frame_normalization',
                                   lambda: normalize(final, uploader), response_part=True)
                history = timed('vae_final_update',
                                lambda: vae.complete(normalized, request_id=request['request_id']),
                                response_part=True)
                response_values['history'] = history
                timed('proprio_setup', lambda: policy.setup(staged['boundary_poses'], context),
                      response_part=True)
                return timed('policy_sample', lambda: policy.sample(history, context),
                             response_part=True)

            actions = timed('response', response, start_ns=record['final_frame_input_ready_ns'])
            record['actions_ready_ns'] = record['components']['response']['end_ns']
            record['actions_device'] = str(actions.device)
            if actions.device != device:
                raise RuntimeError('Response endpoint requires device-resident actions')
            record['device_actions_handoff_ns'] = record['actions_ready_ns']
            timed('deferred', lambda: vae.defer_next(request_id=request['request_id']),
                  start_ns=record['device_actions_handoff_ns'])
            record['vae_metadata'] = vae.metadata()
            result = timed('output_conversion', lambda: policy.convert(actions))
            result.update(schema_version=1, session_id=request['session_id'],
                          sequence_id=request['chunk'])
        record['guard'] = dict(synchronized=guard['synchronized'],
                               fallback_ops=guard['fallback_ops'],
                               executed_op_count=len(guard['executed_ops']))
        record['worker_end_ns'] = clock()
        components = record['components']
        record['preparation_wall_seconds'] = sum(components[name]['wall_seconds']
                                                 for name in PREPARATION_PHASES)
        record['robot_idle_compute_lower_bound_seconds'] = components['response']['wall_seconds']
        record['total_busy_wall_seconds'] = (
            record['preparation_wall_seconds'] + components['response']['wall_seconds']
            + components['deferred']['wall_seconds'])
        record['status'] = 'completed'
        return result, response_values['history']
    except BaseException as error:
        record.update(status='failed', worker_end_ns=clock(),
                      error=f'{type(error).__name__}: {error}')
        raise
