# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Bounded database start-up for the Backend.

Opening the PostgreSQL pools and creating the schema needs a Vault-issued
credential and a reachable database. Neither is guaranteed when the Backend starts
(Vault's database engine not configured yet, the Vault host restarting, a network
problem), and every pool connection attempt waits for its own timeout. Run inline,
those waits add up to minutes, uvicorn does not answer ``/health`` until they end,
and a release check gives up on the start.

:class:`DatabaseStartup` runs the start-up work (``init``) in a background thread.
The app waits for the first attempt for at most ``wait_s`` seconds
(``DB_STARTUP_WAIT_S``, default 20), then serves with the database marked
``unavailable`` while the thread retries with a growing pause. Requests that need
the database fail closed (503) on their own until it is reachable; this module only
decides how long start-up waits and what ``/health`` reports.

States: ``disabled`` (no database URL: in-memory dev stores), ``starting`` (first
attempt running, within the bound), ``ok``, ``unavailable``.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Callable, Optional

from db_connection import DB_ERRORS

logger = logging.getLogger("pii_firewall.db_startup")

DEFAULT_WAIT_S = 20.0
DEFAULT_RETRY_S = 5.0
DEFAULT_RETRY_MAX_S = 60.0

DISABLED = "disabled"
STARTING = "starting"
OK = "ok"
UNAVAILABLE = "unavailable"


def wait_from_env(environ: Optional[dict] = None, default: float = DEFAULT_WAIT_S) -> float:
    """``DB_STARTUP_WAIT_S`` as a positive number of seconds (default 20)."""
    env = os.environ if environ is None else environ
    raw = (env.get("DB_STARTUP_WAIT_S") or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("DB_STARTUP_WAIT_S is not a number; using %s.", default)
        return default
    if value <= 0:
        logger.warning("DB_STARTUP_WAIT_S must be positive; using %s.", default)
        return default
    return value


class DatabaseStartup:
    """Runs ``init`` until it returns True, in a daemon thread.

    ``init`` does the start-up work (connection check, schema) and returns True when
    the database was reachable, False (or raises) when it was not. It must be safe
    to run again after a failure.
    """

    def __init__(self, init: Callable[[], bool], *, enabled: bool,
                 wait_s: float = DEFAULT_WAIT_S, retry_s: float = DEFAULT_RETRY_S,
                 retry_max_s: float = DEFAULT_RETRY_MAX_S) -> None:
        self._init = init
        self.enabled = bool(enabled)
        self.wait_s = float(wait_s)
        self.retry_s = float(retry_s)
        self.retry_max_s = float(retry_max_s)
        self._lock = threading.Lock()
        self._state = STARTING if self.enabled else DISABLED
        self._first_attempt = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.attempts = 0

    # -- state ---------------------------------------------------------------
    def status(self) -> str:
        with self._lock:
            return self._state

    def _set(self, state: str) -> None:
        with self._lock:
            self._state = state

    # -- lifecycle -----------------------------------------------------------
    def start(self) -> None:
        """Start the background attempts (no-op when disabled or already started)."""
        if not self.enabled or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="db-startup", daemon=True)
        self._thread.start()

    def wait(self) -> str:
        """Block until the first attempt ends or ``wait_s`` passes; return the state.

        When the bound passes first, the database is marked ``unavailable`` and the
        attempt carries on in the background.
        """
        if not self.enabled:
            return DISABLED
        started = time.monotonic()
        finished = self._first_attempt.wait(self.wait_s)
        if not finished:
            with self._lock:
                if self._state == STARTING:
                    self._state = UNAVAILABLE
            logger.error(
                "The database did not answer within DB_STARTUP_WAIT_S=%.0fs; serving "
                "with the database unavailable (requests that need it answer 503) and "
                "retrying in the background.", self.wait_s)
        logger.info("Database start-up wait ended after %.1fs: %s.",
                    time.monotonic() - started, self.status())
        return self.status()

    def stop(self) -> None:
        """Stop retrying (shutdown). Does not wait for an attempt in progress."""
        self._stop.set()

    # -- the background thread -------------------------------------------------
    def _attempt(self) -> bool:
        self.attempts += 1
        try:
            return bool(self._init())
        except DB_ERRORS as exc:  # a database failure means "try again later"
            logger.error("Database start-up attempt %d failed (%s).", self.attempts,
                         type(exc).__name__)
            return False

    def _run(self) -> None:
        # An error of a type _attempt does not list ends this thread. The finally
        # clause then marks the database unavailable and releases wait(), so the app
        # serves with the database marked unavailable (requests that need it get 503).
        settled = False
        try:
            self._retry_loop()
            settled = True
        finally:
            if not settled:
                self._set(UNAVAILABLE)
                self._first_attempt.set()

    def _retry_loop(self) -> None:
        pause = self.retry_s
        while not self._stop.is_set():
            if self._attempt():
                self._set(OK)
                self._first_attempt.set()
                if self.attempts > 1:
                    logger.info("Database reachable after %d start-up attempts.",
                                self.attempts)
                return
            self._set(UNAVAILABLE)
            self._first_attempt.set()
            logger.warning("Database unavailable; next start-up attempt in %.0fs.", pause)
            if self._stop.wait(pause):
                return
            pause = min(pause * 2, self.retry_max_s)
