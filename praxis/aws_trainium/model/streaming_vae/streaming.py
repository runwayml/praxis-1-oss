"""Replay received JPEG rows on an absolute clock, including preparation overrun.

This is the local frame-stream boundary, before JPEG decode. Transport and text
encoding are outside it. Arrival times are scheduled independently of inference;
a busy worker cannot move the final frame or request timestamp to hide its work.
"""
from dataclasses import dataclass
import math
import time


@dataclass(frozen=True)
class ReplaySchedule:
    rows: tuple[int, ...]
    boundary_row: int
    rate_hz: float
    start_at: float
    history_dispatch_delay: float = 0.

    def __post_init__(self):
        if (not self.rows or len(self.rows) not in (1, 21, 45, 69)
                or any(type(row) is not int or row < 0 for row in self.rows)
                or any(b != a + 1 for a, b in zip(self.rows, self.rows[1:]))
                or type(self.boundary_row) is not int
                or self.boundary_row != self.rows[-1] + (len(self.rows) != 1)
                or not math.isfinite(self.rate_hz) or self.rate_hz <= 0
                or not math.isfinite(self.start_at)
                or not math.isfinite(self.history_dispatch_delay) or self.history_dispatch_delay < 0):
            raise ValueError('Invalid contiguous policy receive schedule')

    def captured(self, row):
        return self.start_at + (row - self.rows[0]) / self.rate_hz

    def arrival(self, row):
        delay = self.history_dispatch_delay if len(self.rows) > 1 else 0.
        return self.captured(row) + delay

    @property
    def final_frame_at(self):
        return self.arrival(self.rows[-1])

    @property
    def request_at(self):
        return self.captured(self.boundary_row)


def replay_received_frames(schedule, *, jpeg_row, decode, ingest, complete,
                           prepare, respond, preparation_mode='streamed',
                           clock=time.monotonic, sleep=time.sleep, discard=lambda plan: None):
    """Execute one single-use window, releasing late pose only through respond().

    ``ingest`` and ``complete`` must synchronize their pixel-dependent work.
    ``prepare`` returns only after both trunk contexts are ready. ``respond``
    reads the current pose, normalizes it, executes the expert, and builds CPU
    commands. Callers publish those commands immediately and time receipt too.
    No stored latent is an argument to this interface.

    ``at_request`` uses the identical callbacks and fixed arrival clock, but
    queues all JPEG rows until the request. It measures the same pipeline
    without idle preparation, including the resulting decode/VAE backlog.
    """
    if preparation_mode not in ('streamed', 'at_request'):
        raise ValueError('Expected streamed or at_request preparation')

    def wait_until(target):
        while (remaining := target - clock()) > 0:
            sleep(remaining)

    if preparation_mode == 'at_request':
        wait_until(schedule.request_at)
    prefix = []
    for row in schedule.rows[:-1]:
        due = schedule.arrival(row)
        wait_until(due)
        begin = clock()
        pixels = decode(jpeg_row(row))
        decoded = clock()
        ingest(pixels)
        end = clock()
        prefix.append(dict(row=row, scheduled_at=due, started_at=begin,
                           decoded_at=decoded, completed_at=end))
    wait_until(schedule.final_frame_at)
    final_started = clock()
    pixels = decode(jpeg_row(schedule.rows[-1]))
    final_decoded = clock()
    latents = complete(pixels)
    vae_ready = clock()
    plan = prepare(latents)
    plan_ready = clock()
    wait_until(schedule.request_at)
    expert_started = clock()
    try:
        commands = respond(plan)
        commands_ready = clock()
    finally:
        discard(plan)
    def hidden(begin, end):
        return max(0., min(end, schedule.request_at) - max(begin, schedule.final_frame_at))

    hidden_after_final = sum(hidden(p['started_at'], p['completed_at']) for p in prefix)
    hidden_after_final += hidden(final_started, plan_ready)
    evidence = dict(
        rows=list(schedule.rows), boundary_row=schedule.boundary_row,
        rate_hz=schedule.rate_hz, history_dispatch_delay=schedule.history_dispatch_delay,
        final_capture_at=schedule.captured(schedule.rows[-1]),
        timing_model="controlled local replay; no network",
        preparation_mode=preparation_mode, prefix=prefix,
        first_frame_at=schedule.arrival(schedule.rows[0]), first_capture_at=schedule.start_at,
        final_frame_at=schedule.final_frame_at,
        request_at=schedule.request_at, final_started_at=final_started,
        final_decoded_at=final_decoded, vae_ready_at=vae_ready,
        plan_ready_at=plan_ready, expert_started_at=expert_started,
        commands_ready_at=commands_ready,
        prefix_work_seconds=sum(p['completed_at'] - p['started_at'] for p in prefix),
        final_frame_queue_seconds=final_started - schedule.final_frame_at,
        final_decode_seconds=final_decoded - final_started,
        final_vae_seconds=vae_ready - final_decoded,
        trunk_seconds=plan_ready - vae_ready,
        preparation_overrun_seconds=max(0., plan_ready - schedule.request_at),
        available_lead_seconds=schedule.request_at - schedule.final_frame_at,
        preparation_hidden_after_final_frame_seconds=hidden_after_final,
        expert_and_commands_seconds=commands_ready - expert_started,
        frame_to_commands_seconds=commands_ready - schedule.final_frame_at,
        request_to_commands_seconds=commands_ready - schedule.request_at,
    )
    return commands, evidence
