#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""PII Firewall - the progress of an upload job as a stage and a percentage.

The job status reports ``stage`` (one of :data:`STAGES`) and ``progress`` (an integer
from 0 to 100). Each stage has a fixed share of the 100 (:data:`WEIGHTS`); inside a
stage the share moves per unit of work: a page for ``text`` and ``pictures``, a text
chunk or a page image for ``checks``. The text and picture work of a document runs at
the same time, so the reported stage is the first one in :data:`STAGES` that is not
finished yet.

The percentage never decreases and stays below 100 until :meth:`UploadProgress.complete`
is called; a failed job keeps the last stage and percentage it reported. Only stage
names and counts pass through here: no document text, file name or value.
"""
from __future__ import annotations

import logging
import threading
from typing import Callable, Dict

logger = logging.getLogger("pii_firewall.upload_progress")

READING = "reading"
TEXT = "text"
PICTURES = "pictures"
CHECKS = "checks"
PUBLISHING = "publishing"

STAGES = (READING, TEXT, PICTURES, CHECKS, PUBLISHING)
WEIGHTS: Dict[str, int] = {READING: 5, TEXT: 35, PICTURES: 35, CHECKS: 20, PUBLISHING: 5}

# What a job reports before its first unit of work.
INITIAL_STAGE = READING
INITIAL_PROGRESS = 0

# ``(stage, done, total)``: ``done`` of ``total`` units of ``stage`` are finished.
ProgressCallback = Callable[[str, int, int], None]


def notify(callback: "ProgressCallback | None", stage: str, done: int, total: int) -> None:
    """Call ``callback(stage, done, total)``; an error it raises is logged by class name.

    Progress is information for the user. A callback that raises must not end the
    work it reports on, so every error type is caught here.
    """
    if callback is None:
        return
    try:
        callback(stage, done, total)
    except Exception as exc:  # any error: progress never ends the job
        logger.warning("Upload progress callback raised; progress not updated (%s).",
                       type(exc).__name__)


class UploadProgress:
    """Turns ``(stage, done, total)`` reports into one stage and one percentage.

    ``sink(stage, progress)`` is called whenever either value changes, with the lock
    held, so the values reach the sink in the order they were computed. Safe to call
    from several threads (the picture work of a page finishes on a worker thread).
    """

    def __init__(self, sink: Callable[[str, int], None]) -> None:
        self._sink = sink
        self._lock = threading.Lock()
        self._fractions: Dict[str, float] = {stage: 0.0 for stage in STAGES}
        self._stage = INITIAL_STAGE
        self._progress = INITIAL_PROGRESS
        self._complete = False

    @property
    def stage(self) -> str:
        return self._stage

    @property
    def progress(self) -> int:
        return self._progress

    def report(self, stage: str, done: int, total: int) -> None:
        """``done`` of ``total`` units of ``stage`` are finished (``total`` 0: all)."""
        if stage not in WEIGHTS:
            return
        fraction = 1.0 if total <= 0 else min(1.0, max(0.0, done / total))
        with self._lock:
            if self._complete:
                return
            self._fractions[stage] = max(self._fractions[stage], fraction)
            percent = int(sum(WEIGHTS[s] * self._fractions[s] for s in STAGES))
            percent = max(self._progress, min(99, percent))
            current = next((s for s in STAGES if self._fractions[s] < 1.0), PUBLISHING)
            if STAGES.index(current) < STAGES.index(self._stage):
                current = self._stage
            self._set(current, percent)

    def finish(self, stage: str) -> None:
        """Every unit of ``stage`` is finished."""
        self.report(stage, 1, 1)

    def complete(self) -> None:
        """The job is complete: 100, stage ``publishing``. Later reports are ignored."""
        with self._lock:
            self._complete = True
            self._set(PUBLISHING, 100)

    def _set(self, stage: str, percent: int) -> None:
        if (stage, percent) == (self._stage, self._progress):
            return
        self._stage, self._progress = stage, percent
        notify(lambda s, p, _t: self._sink(s, p), stage, percent, 100)
