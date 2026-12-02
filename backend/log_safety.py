#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""PII Firewall - log records and responses without exception text or tracebacks.

A database error message can hold the parameter values of the failed statement and an
HTTP or model client error can hold a request or response body; in this service those
values can be the personal data it protects. This code logs exception class names
only, but a server framework (uvicorn, Starlette, ``socketserver``) logs an error that
escapes a request with its traceback. :class:`ExceptionTextFilter` keeps such a record
and replaces its traceback with the exception class name: ``exc_info``, ``exc_text``
and ``stack_info`` are cleared and `` (<ClassName>)`` is appended to the message.
Records without ``exc_info`` pass unchanged.

:class:`PublicError` marks the errors whose message may be logged or returned to a
caller: ``public_message`` is fixed text written in this code base (string literals
plus ints, class names and module constants), never another exception's text and
never request data. tests/unit/test_no_exception_text_in_logs.py checks every
constructor call.

Used by the Backend (``orchestrator.app``), the inference auth proxy
(``auth_middleware.py``) and the OCR service (``ocr_service.py``); it ships next to
each of them.
"""
from __future__ import annotations

import logging
import threading
from typing import Iterable


class PublicError(Exception):
    """An error whose ``public_message`` is a fixed text written in this code base."""

    def __init__(self, public_message: str, *args: object) -> None:
        super().__init__(public_message, *args)
        self.public_message = public_message


class AdminInputError(PublicError, ValueError):
    """An admin request value is not acceptable; ``public_message`` says why."""


# Loggers the Backend's server stack writes to (uvicorn, Starlette).
SERVER_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access", "starlette")


class ExceptionTextFilter(logging.Filter):
    """Replace a record's traceback with the exception class name."""

    def filter(self, record: logging.LogRecord) -> bool:
        exc_info = record.exc_info
        if not exc_info:
            return True
        error = exc_info[1] if isinstance(exc_info, tuple) else None
        name = type(error).__name__ if error is not None else "unknown error"
        record.msg = f"{record.getMessage()} ({name})"
        record.args = None
        record.exc_info = None
        record.exc_text = None
        record.stack_info = None
        return True


_FILTER = ExceptionTextFilter()
_THREAD_LOG = logging.getLogger("pii_firewall.threads")


def thread_excepthook(args: threading.ExceptHookArgs) -> None:
    """``threading.excepthook`` that logs an error ending a thread by class name.

    The default hook prints the traceback and the message to stderr."""
    if issubclass(args.exc_type, SystemExit):
        return
    name = args.thread.name if args.thread is not None else "unknown"
    _THREAD_LOG.error("Unhandled error ended thread %s (%s).", name, args.exc_type.__name__)


def install(logger_names: Iterable[str] = ()) -> ExceptionTextFilter:
    """Attach the filter to the root logger, each named logger and every handler
    either one has now, and set :func:`thread_excepthook`. Idempotent."""
    threading.excepthook = thread_excepthook
    for logger in (logging.getLogger(), *(logging.getLogger(n) for n in logger_names)):
        if _FILTER not in logger.filters:
            logger.addFilter(_FILTER)
        for handler in logger.handlers:
            if _FILTER not in handler.filters:
                handler.addFilter(_FILTER)
    return _FILTER
