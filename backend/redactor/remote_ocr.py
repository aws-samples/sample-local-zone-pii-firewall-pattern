# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Remote OCR client: the Backend's OCR engine, served by the PII-Detection host.

``RemoteOcrEngine`` has the :data:`redactor.redact.OcrEngine` contract (a page image
in, ``(text, bbox, confidence)`` fragments out), so the redactor and ``_words_from_ocr``
read the same shape whether the words come from this service or a local engine.

Each call encodes the page as PNG and POSTs it to ``<OCR_SERVICE_URL>/ocr`` on the
PII-Detection host's auth middleware with ``Authorization: Bearer <M2M token>`` (scope
``pii-firewall/inference``, minted by the Backend from the configured IdP; Cognito or
Keycloak). The middleware proxies the request to the OCR service on 127.0.0.1:8002.

Fail closed. Every failure raises :class:`redactor.redact.OcrUnavailable`, which the
redactor turns into :class:`redactor.redact.PageUnverifiable` for that page:

* no token, a timeout, a connection error, any non-200 status (a 302/401 means the
  token was refused), a body that is not the documented shape;
* an image over the byte or pixel limit, refused BEFORE it is sent;
* no free slot within the timeout (the bounded concurrency below).

Exception messages name the failure only; they never contain page content.

Configuration (environment, read at construction)
-------------------------------------------------
OCR_SERVICE_URL              base URL, e.g. http://10.0.2.17:8000 (no path). Required.
OCR_SERVICE_TIMEOUT          read timeout in seconds per page (default 60).
OCR_SERVICE_CONNECT_TIMEOUT  connect timeout in seconds (default 5).
OCR_SERVICE_MAX_CONCURRENCY  pages in flight from this process (default 2). The
                             service reads one page at a time; a second request
                             waits there instead of here.
OCR_SERVICE_MAX_IMAGE_BYTES  PNG size limit (default 16 MiB, the service's limit).
OCR_SERVICE_MAX_PIXELS       width x height limit (default 40 million, the service's).
"""
from __future__ import annotations

import io
import logging
import os
import sys
import threading
import time
from typing import Any, Callable, List, Optional
from urllib.parse import urlparse

from log_safety import PublicError

from .ocr_wire import OcrWireError, words_to_fragments
from .redact import OcrFragment, OcrUnavailable

logger = logging.getLogger(__name__)

# Shared with the service (backend/ocr_service.py), which enforces the same limits.
DEFAULT_MAX_IMAGE_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_PIXELS = 40_000_000
DEFAULT_TIMEOUT = 60.0
DEFAULT_CONNECT_TIMEOUT = 5.0
DEFAULT_MAX_CONCURRENCY = 2


# What the M2M token provider can raise: the IdP call (a RuntimeError), the network
# (OSError) and a malformed answer (ValueError, TypeError, KeyError).
_TOKEN_ERRORS = (RuntimeError, OSError, ValueError, TypeError, KeyError)


class OcrConfigError(PublicError, ValueError):
    """The OCR service client settings are unusable; ``public_message`` says which."""


def _env_number(name: str, default, cast):
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        logger.warning("%s=%r is not a number; using %s.", name, raw, default)
        return default


def _encode_png(page_image) -> bytes:
    buf = io.BytesIO()
    page_image.save(buf, format="PNG")
    return buf.getvalue()


class RemoteOcrEngine:
    """OCR over HTTP, fail-closed. See the module docstring."""

    remote = True

    def __init__(
        self,
        base_url: str,
        *,
        token_provider: Callable[[], Optional[str]],
        timeout: Optional[float] = None,
        connect_timeout: Optional[float] = None,
        max_concurrency: Optional[int] = None,
        max_image_bytes: Optional[int] = None,
        max_pixels: Optional[int] = None,
        post_fn: Optional[Callable[..., Any]] = None,
        encode_fn: Optional[Callable[[Any], bytes]] = None,
    ) -> None:
        raw = (base_url or "").strip().rstrip("/")
        parsed = urlparse(raw)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise OcrConfigError("OCR_SERVICE_URL must be an http:// or https:// base URL.")
        if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
            raise OcrConfigError("OCR_SERVICE_URL must be a base URL with no path or query.")
        self.ocr_url = f"{raw}/ocr"
        self.timeout = float(timeout if timeout is not None else _env_number(
            "OCR_SERVICE_TIMEOUT", DEFAULT_TIMEOUT, float))
        self.connect_timeout = float(connect_timeout if connect_timeout is not None
                                     else _env_number("OCR_SERVICE_CONNECT_TIMEOUT",
                                                      DEFAULT_CONNECT_TIMEOUT, float))
        self.max_concurrency = int(max_concurrency if max_concurrency is not None
                                   else _env_number("OCR_SERVICE_MAX_CONCURRENCY",
                                                    DEFAULT_MAX_CONCURRENCY, int))
        self.max_image_bytes = int(max_image_bytes if max_image_bytes is not None
                                   else _env_number("OCR_SERVICE_MAX_IMAGE_BYTES",
                                                    DEFAULT_MAX_IMAGE_BYTES, int))
        self.max_pixels = int(max_pixels if max_pixels is not None else _env_number(
            "OCR_SERVICE_MAX_PIXELS", DEFAULT_MAX_PIXELS, int))
        if self.timeout <= 0 or self.connect_timeout <= 0:
            raise OcrConfigError("OCR service timeouts must be positive.")
        if self.max_concurrency < 1:
            raise OcrConfigError("OCR_SERVICE_MAX_CONCURRENCY must be at least 1.")
        if self.max_image_bytes <= 0 or self.max_pixels <= 0:
            raise OcrConfigError("OCR service size limits must be positive.")
        self._token_provider = token_provider
        if post_fn is None:
            import requests

            post_fn = requests.post
        self._post = post_fn
        self._encode = encode_fn or _encode_png
        self._slots = threading.BoundedSemaphore(self.max_concurrency)

    def describe(self) -> dict:
        """Configuration for a log line (contains no credential)."""
        return {"url": self.ocr_url, "timeout": self.timeout,
                "max_concurrency": self.max_concurrency,
                "max_image_bytes": self.max_image_bytes, "max_pixels": self.max_pixels}

    # -- the OcrEngine contract ------------------------------------------------
    def __call__(self, page_image) -> List[OcrFragment]:
        width, height = int(page_image.width), int(page_image.height)
        if width <= 0 or height <= 0:
            raise OcrUnavailable("the page image is empty")
        if width * height > self.max_pixels:
            raise OcrUnavailable(f"the page image has {width * height} pixels; the OCR "
                                 f"limit is {self.max_pixels} (not sent)")
        data = self._encode(page_image)
        if len(data) > self.max_image_bytes:
            raise OcrUnavailable(f"the page image is {len(data)} bytes; the OCR limit is "
                                 f"{self.max_image_bytes} (not sent)")
        credential = self._credential()
        if not self._slots.acquire(timeout=self.timeout):
            raise OcrUnavailable("no free OCR slot within the timeout")
        started = time.monotonic()
        try:
            body = self._request(data, credential)
        finally:
            self._slots.release()
        try:
            fragments = words_to_fragments(body, width=width, height=height)
        except OcrWireError as exc:
            raise OcrUnavailable(f"the OCR response is malformed ({exc})") from exc
        logger.info("Remote OCR: %dx%d page, %d bytes -> %d word(s) in %.0f ms.",
                    width, height, len(data), len(fragments),
                    (time.monotonic() - started) * 1000)
        return fragments

    # -- internals -------------------------------------------------------------
    def _credential(self) -> str:
        # Any token failure fails closed: a listed error by the except clause, any
        # other type by the finally clause.
        handled = False
        try:
            value = self._token_provider()
            handled = True
        except _TOKEN_ERRORS as exc:
            handled = True
            raise OcrUnavailable(f"no M2M token for the OCR service "
                                 f"({type(exc).__name__})") from exc
        finally:
            if not handled:
                error = sys.exc_info()[1]
                raise OcrUnavailable(f"no M2M token for the OCR service "
                                     f"({type(error).__name__})") from error
        if not value or not isinstance(value, str):
            raise OcrUnavailable("no M2M token for the OCR service")
        safe = value.replace("\r", "").replace("\n", "").replace("\x00", "").strip()
        if not safe:
            raise OcrUnavailable("no M2M token for the OCR service")
        return safe

    def _request(self, data: bytes, credential: str) -> Any:
        import requests

        url = self.ocr_url
        if urlparse(url).scheme not in ("http", "https"):
            raise OcrUnavailable("the OCR service URL has an unsupported scheme")
        headers = {"Authorization": f"Bearer {credential}", "Content-Type": "image/png"}
        try:
            resp = self._post(url, data=data, headers=headers,
                              timeout=(self.connect_timeout, self.timeout),
                              # A 302 from the middleware means the token was refused;
                              # following it would fetch the login page.
                              allow_redirects=False)
        except requests.Timeout as exc:
            raise OcrUnavailable(f"the OCR service timed out after "
                                 f"{self.timeout:g}s") from exc
        except (requests.RequestException, OSError) as exc:
            raise OcrUnavailable(f"the OCR service is unreachable "
                                 f"({type(exc).__name__})") from exc
        status = getattr(resp, "status_code", 0)
        if status != 200:
            if 300 <= status < 400 or status == 401:
                raise OcrUnavailable(f"the OCR service refused the M2M token (HTTP {status})")
            raise OcrUnavailable(f"the OCR service returned HTTP {status}")
        # Any parse failure fails closed (ValueError covers JSONDecodeError; any other
        # error type is turned into OcrUnavailable by the finally clause).
        parsed = False
        try:
            body = resp.json()
            parsed = True
            return body
        except ValueError as exc:
            parsed = True
            raise OcrUnavailable("the OCR response is not JSON") from exc
        finally:
            if not parsed:
                error = sys.exc_info()[1]
                raise OcrUnavailable(
                    f"the OCR response could not be read ({type(error).__name__})"
                ) from error
