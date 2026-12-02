# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Deadlines, bounded AWS clients and step timing for deploy.py and undeploy.py.

* :class:`Deadline` - a whole-run budget (``--deadline-min``). Every wait asks it for
  ``bound(step_timeout, what)``: the smaller of the step's own timeout and the time
  left, or :class:`DeadlineExceeded` naming what was being waited for once it is
  spent.
* :class:`BoundedSession` - wraps a boto3 Session so every client gets explicit
  connect/read timeouts and a bounded number of retries (:data:`BOTO_CONFIG`). A
  dead connection then fails a call within about a minute instead of holding a wait.
* :class:`StepClock` - records each step's start time, duration and outcome for the
  final summary.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, List, Optional

from botocore.config import Config as _BotoConfig

CONNECT_TIMEOUT_S = 10
READ_TIMEOUT_S = 60
MAX_ATTEMPTS = 4

BOTO_CONFIG = _BotoConfig(connect_timeout=CONNECT_TIMEOUT_S, read_timeout=READ_TIMEOUT_S,
                          retries={"max_attempts": MAX_ATTEMPTS, "mode": "standard"})


class DeadlineExceeded(RuntimeError):
    """The whole-run deadline was reached."""


class Deadline:
    """A fixed end time on a monotonic clock."""

    def __init__(self, seconds: float, clock: Optional[Callable[[], float]] = None,
                 label: str = "run"):
        self.seconds = float(seconds)
        self.label = label
        self._clock = clock
        self._end = self._now() + self.seconds

    def _now(self) -> float:
        return self._clock() if self._clock is not None else time.monotonic()

    def remaining(self) -> float:
        return self._end - self._now()

    def expired(self) -> bool:
        return self.remaining() <= 0

    def bound(self, timeout: float, what: str) -> float:
        """``min(timeout, remaining)``; raises once the deadline has passed."""
        left = self.remaining()
        if left <= 0:
            raise DeadlineExceeded(
                f"the {self.label} deadline of {self.seconds / 60:.0f} min was reached "
                f"before {what}")
        return max(1.0, min(float(timeout), left))


class _Unbounded(Deadline):
    def __init__(self):
        super().__init__(float("inf"), label="run")

    def remaining(self) -> float:
        return float("inf")


UNBOUNDED = _Unbounded()


class BoundedSession:
    """A boto3 Session whose clients all use :data:`BOTO_CONFIG`."""

    def __init__(self, session, config=None):
        self._session = session
        self._config = config if config is not None else BOTO_CONFIG

    def client(self, service_name, *args, **kwargs):
        if self._config is not None:
            given = kwargs.get("config")
            kwargs["config"] = self._config.merge(given) if given is not None else self._config
        return self._session.client(service_name, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._session, name)


@dataclass
class StepRecord:
    index: str
    title: str
    started: datetime
    seconds: float = 0.0
    status: str = "running"
    t0: float = 0.0


@dataclass
class StepClock:
    """Start time, duration and outcome of every step of one run."""

    records: List[StepRecord] = field(default_factory=list)
    clock: Optional[Callable[[], float]] = None

    def _now(self) -> float:
        return self.clock() if self.clock is not None else time.monotonic()

    def start(self, index, title: str) -> StepRecord:
        record = StepRecord(index=str(index), title=title,
                            started=datetime.now().astimezone(), t0=self._now())
        self.records.append(record)
        return record

    def finish(self, record: StepRecord, status: str) -> float:
        record.seconds = self._now() - record.t0
        record.status = status
        return record.seconds

    def summary_lines(self, slow_after_s: float = 600.0) -> List[str]:
        """One line per step: index, start time, duration, outcome; slow steps marked."""
        lines = []
        total = 0.0
        for rec in self.records:
            total += rec.seconds
            mark = "  <- slow" if rec.seconds >= slow_after_s else ""
            lines.append(f"  [{rec.index:>3}] {rec.started.strftime('%H:%M:%S')}  "
                         f"{format_duration(rec.seconds):>8}  {rec.status:<7} {rec.title}{mark}")
        lines.append(f"  total {format_duration(total)}")
        return lines


def format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def waiter_config(timeout: float, delay: int = 15) -> dict:
    """A boto3 WaiterConfig that gives up after ``timeout`` seconds."""
    delay = max(1, int(delay))
    return {"Delay": delay, "MaxAttempts": max(1, int(timeout // delay))}


def remaining_or(deadline: Optional[Deadline]) -> Deadline:
    return deadline if deadline is not None else UNBOUNDED
