from contextlib import contextmanager
from math import prod
import multiprocessing as mp
import time
import torch
from .contract import FRAMES_SHAPE, WORLD_SIZE, POLICY_WORKERS

FRAME_BYTES_LENGTH = prod(FRAMES_SHAPE)


@contextmanager
def locked(lock):
    if not lock.acquire(timeout=30):
        raise TimeoutError('Frame-slot lock timed out')
    try:
        yield
    finally:
        lock.release()


class FrameSlotOwner:
    def __init__(self, *, workers=WORLD_SIZE):
        if type(workers) is not int or not 1 <= workers <= WORLD_SIZE:
            raise ValueError('Invalid frame reader count')
        context = mp.get_context('spawn')
        self.config = (context.RawArray('B', FRAME_BYTES_LENGTH), context.RawValue('q', 0),
                       context.RawArray('q', workers), context.Lock())
        self.closed = self.failed = self.inflight = False

    @contextmanager
    def request(self, payload):
        data, generation, acks, lock = self.config
        if self.closed or self.failed or self.inflight:
            raise RuntimeError('Frame slot is closed or failed')
        self.inflight = True
        try:
            with locked(lock):
                if any(ack != generation.value for ack in acks):
                    raise RuntimeError('Previous frame snapshots are not acknowledged')
                torch.frombuffer(data, dtype=torch.uint8).reshape(FRAMES_SHAPE).copy_(payload['frames'])
                generation.value += 1
                current = generation.value
            yield {**payload, 'frames': current}
            deadline = time.monotonic() + 30
            while True:
                with locked(lock):
                    if generation.value != current or any(ack > current for ack in acks):
                        raise RuntimeError('Frame-slot generation changed unexpectedly')
                    if all(ack == current for ack in acks):
                        break
                if time.monotonic() >= deadline:
                    raise TimeoutError('Missing owned-frame acknowledgement')
                time.sleep(.001)
        except BaseException:
            self.failed = True
            raise
        finally:
            self.inflight = False

    def close(self, *, workers_stopped):
        if workers_stopped is not True or self.inflight:
            raise RuntimeError('Stop workers before releasing frame storage')
        self.closed = True
        self.config = None


class FrameSlotReader:
    def __init__(self, config, *, rank, needs_frames=None):
        if type(rank) is not int or rank not in range(len(config[2])):
            raise ValueError('Invalid frame reader rank')
        if needs_frames is not None and type(needs_frames) is not bool:
            raise ValueError('needs_frames must be a boolean')
        self.needs_frames = rank >= POLICY_WORKERS if needs_frames is None else needs_frames
        self.config, self.rank, self.last = config, rank, 0

    def snapshot_owned_frames(self, request):
        data, generation, acks, lock = self.config
        current = request['frames']
        with locked(lock):
            if type(current) is not int or current != generation.value or current != self.last + 1 or acks[self.rank] == current:
                raise RuntimeError('Stale frame publication')
            if not self.needs_frames:
                acks[self.rank] = current
                self.last = current
                return None
        # The producer cannot overwrite until all VAE readers own their copies.
        snapshot = torch.frombuffer(data, dtype=torch.uint8).reshape(FRAMES_SHAPE).clone()
        with locked(lock):
            if generation.value != current or acks[self.rank] == current:
                raise RuntimeError('Frame publication changed during snapshot')
            acks[self.rank] = current
        self.last = current
        return snapshot

    def close(self):
        self.config = None
