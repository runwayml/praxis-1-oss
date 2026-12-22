"""Timestamped spans of the Trainium server, for the timeline of a benchmark.

Set ``PRAXIS_TRN_TRACE=1`` (or ``PRAXIS_TRN_PHASE_TIMING=1``) to record them.
A span is ``{"n": name, "l": lane, "t0": start, "t1": end}`` plus optional
attributes. The times are ``time.monotonic()`` seconds. On Linux it reads
``CLOCK_MONOTONIC``, one clock for every process of the host, so the spans of
the server, of the Neuron workers and of a client on the same host line up.

The lanes:

- ``server``: the event loop of the server (receive, decode, reply).
- ``infer``: the inference thread (the policy call, the precompute, the
  calls to the workers).
- ``neuron``: the operations of the worker of rank 0. With
  ``PRAXIS_TRN_PHASE_TIMING=1`` also the phases inside them (VAE groups,
  trunk passes, expert steps), each one after a device synchronization.

Without ``PRAXIS_TRN_PHASE_TIMING`` the workers do not synchronize inside an
operation, so the end of an operation that does not synchronize itself
(``stream_ingest``) is the end of its dispatch, not of its device work.

The server drains the recorded spans into the ``server_timing`` block of each
answer (``events``). A span recorded after an answer goes with the next one.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Generator

TRACE_ENV = "PRAXIS_TRN_TRACE"
PHASE_TIMING_ENV = "PRAXIS_TRN_PHASE_TIMING"
#: The spans kept between two drains. Older spans are dropped past it.
MAX_EVENTS = 4096


def enabled() -> bool:
    """Return True when the spans are recorded (``PRAXIS_TRN_TRACE`` or phase timing)."""
    return os.environ.get(TRACE_ENV) == "1" or os.environ.get(PHASE_TIMING_ENV) == "1"


def span_dict(name: str, lane: str, t0: float, t1: float, **attrs) -> dict:
    """Return one span, with the times rounded to the microsecond."""
    return {"n": name, "l": lane, "t0": round(t0, 6), "t1": round(t1, 6), **attrs}


class Recorder:
    """The spans of one process until the next :meth:`drain`. Thread safe."""

    def __init__(self, on: bool | None = None) -> None:
        self.on = enabled() if on is None else bool(on)
        self._lock = threading.Lock()
        self._events: list[dict] = []

    def add(self, name: str, lane: str, t0: float, t1: float, **attrs) -> None:
        if not self.on:
            return
        with self._lock:
            self._events.append(span_dict(name, lane, t0, t1, **attrs))
            if len(self._events) > MAX_EVENTS:
                del self._events[:-MAX_EVENTS]

    def extend(self, events: list[dict] | None) -> None:
        """Add spans recorded in another process (a worker answer)."""
        if not self.on or not events:
            return
        with self._lock:
            self._events.extend(events)
            if len(self._events) > MAX_EVENTS:
                del self._events[:-MAX_EVENTS]

    @contextlib.contextmanager
    def span(self, name: str, lane: str = "infer", **attrs) -> Generator[None]:
        """Record the span of the ``with`` block (also when it raises)."""
        if not self.on:
            yield
            return
        t0 = time.monotonic()
        try:
            yield
        finally:
            self.add(name, lane, t0, time.monotonic(), **attrs)

    def drain(self) -> list[dict]:
        """Return the spans recorded since the last drain and forget them."""
        with self._lock:
            events, self._events = self._events, []
        return events


#: The spans of this process.
RECORDER = Recorder()


def span(name: str, lane: str = "infer", **attrs):
    """:meth:`Recorder.span` of the recorder of this process."""
    return RECORDER.span(name, lane, **attrs)
