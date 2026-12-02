#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""PII Firewall - OCR service on the PII-Detection host (PaddleOCR, lang='tr').

Tier 2 of the document text path: the Backend sends page images that have no PDF text
layer here and gets back the words on the page with their pixel boxes. It binds
127.0.0.1 only (default port 8002), next to GLiNER on 127.0.0.1:8001, and is reached
only through the host's auth middleware on :8000 (``backend/auth_middleware.py``),
which routes ``/ocr`` here and accepts only the Backend's M2M access token with the
``pii-firewall/inference`` scope on that path.

    Backend --(Bearer M2M token)--> :8000 auth middleware --/ocr--> 127.0.0.1:8002 (this)
                                                          --else--> 127.0.0.1:8001 GLiNER

Engine: :func:`redactor.redact.paddleocr_engine`, the function and settings the
Backend's local OCR mode uses (PP-OCRv6, ``lang='tr'``, oneDNN on, no orientation or
unwarping sub-models, the copy for recognition downscaled to 1600 px on the long edge
and the boxes scaled back). Words are split out of recognised lines with the
redactor's own splitter (:mod:`redactor.ocr_wire`, which also documents the response).
oneDNN is enabled; it is supported with paddlepaddle 3.2.2, which this service pins
(``scripts/pii-detect/ocr-requirements.txt``). OCR takes about 3 s per page on the
c7i.2xlarge (measured, 4 CPU threads).

Threads: the HTTP server handles each connection on its own short-lived thread, and
the auth middleware opens a new connection per proxied request, so consecutive pages
arrive on different threads. With oneDNN on, Paddle Inference keeps per-thread oneDNN
state, and a predictor called from a series of short-lived threads can fail on
alternate calls (https://github.com/PaddlePaddle/Paddle/issues/33831 shows this with
a threaded Flask server). :class:`OcrRunner` therefore owns ONE long-lived worker
thread: it builds the pipeline and runs every predict, and request threads hand pages
to it through a one-thread executor and wait for the result. One page is read at
a time.

Startup self-check: after the pipeline loads, a small synthetic image (no customer
data) is read twice before the port is served, the way requests arrive: PNG bytes
through the request decoder, each read submitted from its own new thread (not the
thread that loaded the pipeline). Both reads must succeed and return the same words.
If either fails, the service logs one line and exits non-zero instead of serving, so
``/health`` never answers and the deploy's checks fail visibly. It does not switch
oneDNN off on its own.

Failure log: a failed page is logged with its size, the exception type, the innermost
frame (file:line) and, when present, Paddle's error class or the oneDNN status phrase,
each taken from a fixed list. No exception message text is logged, so nothing the
engine might echo from its input reaches the journal.

API
---
``POST /ocr``    body: ONE page image, PNG or JPEG bytes (``Content-Type`` image/png
                 or image/jpeg; the bytes are checked, not the header). 200 with the
                 JSON in :mod:`redactor.ocr_wire`; 411 without Content-Length; 413
                 over the byte or pixel limit (the body is not read); 415 not a
                 PNG/JPEG; 400 undecodable; 500 OCR failed (no detail).
``GET /health``  ``{"status": "ok", "engine": "paddleocr", "lang": "tr", "loaded": bool}``

Data handling: the image is decoded in memory and never written to disk; nothing on a
page (text or pixels) is logged, only sizes, counts and timings.

Configuration (environment, see /etc/pii-detect-ocr.env)
--------------------------------------------------------
OCR_LISTEN_HOST      bind address; must be a loopback address (default 127.0.0.1).
OCR_LISTEN_PORT      default 8002.
OCR_LANG             PaddleOCR language (default tr).
OCR_MAX_EDGE_PX      long edge of the recognition copy (default 1600).
OCR_MIN_CONFIDENCE   drop fragments below this (default 0.0 = keep all).
OCR_CPU_THREADS      PaddleOCR CPU threads (default 0 = paddle decides; the host env
                     sets 4, which leaves half of the c7i.2xlarge's 8 vCPUs to GLiNER).
OCR_ENABLE_MKLDNN    PaddleOCR oneDNN (default 1 = on; 0 = off).
OCR_MAX_IMAGE_BYTES  request body limit (default 16 MiB).
OCR_MAX_PIXELS       decoded width x height limit (default 40 million).
OCR_PRELOAD          1 = build the pipeline (and fetch weights) and run the self-check
                     at start (default 1). 0 builds it on the first page, without the
                     self-check (local development only).
OCR_STDOUT_FILTER    1 = drop paddle's oneDNN capability-check lines from stdout
                     (default 1; see :func:`install_stdout_filter`).
PADDLE_PDX_CACHE_HOME  where PaddleX keeps the model weights (set by the unit).
"""
from __future__ import annotations

import importlib.metadata
import io
import json
import logging
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional

import log_safety

LOG = logging.getLogger("pii_firewall.ocr_service")

# What reading a page can raise: the engine and its native code (RuntimeError,
# SystemError, ImportError for a broken install), image and file I/O (OSError), a bad
# setting or input (ValueError, TypeError) and converting its output (KeyError,
# IndexError). Any other type escapes the request handler and is logged by class
# name by _Server.handle_error; no OCR result is returned.
_ENGINE_ERRORS = (RuntimeError, SystemError, ImportError, OSError, ValueError, TypeError,
                  KeyError, IndexError)

DEFAULT_PORT = 8002
DEFAULT_MAX_IMAGE_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_PIXELS = 40_000_000
_LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"


def _env(name: str, default: str) -> str:
    return (os.environ.get(name) or default).strip()


class Config:
    def __init__(self) -> None:
        self.listen_host = _env("OCR_LISTEN_HOST", "127.0.0.1")
        self.listen_port = int(_env("OCR_LISTEN_PORT", str(DEFAULT_PORT)))
        self.lang = _env("OCR_LANG", "tr")
        self.max_edge_px = int(_env("OCR_MAX_EDGE_PX", "1600"))
        self.min_confidence = float(_env("OCR_MIN_CONFIDENCE", "0"))
        self.cpu_threads = int(_env("OCR_CPU_THREADS", "0"))
        self.enable_mkldnn = _env("OCR_ENABLE_MKLDNN", "1").lower() not in (
            "0", "false", "no", "off")
        self.max_image_bytes = int(_env("OCR_MAX_IMAGE_BYTES", str(DEFAULT_MAX_IMAGE_BYTES)))
        self.max_pixels = int(_env("OCR_MAX_PIXELS", str(DEFAULT_MAX_PIXELS)))
        self.preload = _env("OCR_PRELOAD", "1").lower() in ("1", "true", "yes")
        self.stdout_filter = _env("OCR_STDOUT_FILTER", "1").lower() in ("1", "true", "yes")

    def redacted(self) -> dict:
        return dict(vars(self))


class OcrRunner:
    """Owns the engine and the one thread that builds and runs it.

    Every engine call (pipeline build and predict) runs on the ``ocr-predict`` worker
    thread of a one-thread executor, started on first use; callers on any thread hand
    work to it and wait for the future. Pages are read one at a time, in arrival
    order. An exception from the engine is raised in the caller by
    ``Future.result()``, with its original traceback.
    """

    WORKER_NAME = "ocr-predict"

    def __init__(self, cfg: Config, engine: Optional[Callable] = None) -> None:
        self.cfg = cfg
        self._engine = engine
        self.loaded = engine is not None
        self._start_lock = threading.Lock()
        self._executor: Optional[ThreadPoolExecutor] = None
        self._worker_ident: Optional[int] = None

    # -- the worker thread ------------------------------------------------------
    @property
    def worker_ident(self) -> Optional[int]:
        """``threading.get_ident()`` of the predict thread, once it has started."""
        return self._worker_ident

    def _mark_worker(self) -> None:
        self._worker_ident = threading.get_ident()

    def _submit(self, fn: Callable):
        with self._start_lock:
            if self._executor is None:
                # One worker thread: the predictor is only ever called from it.
                self._executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix=self.WORKER_NAME,
                    initializer=self._mark_worker)
        if threading.get_ident() == self._worker_ident:
            return fn()
        return self._executor.submit(fn).result()

    # -- engine calls (run on the worker) --------------------------------------
    def _build(self) -> Callable:
        from redactor import redact

        # Build the pipeline now (it loads, and on a blank host downloads, the
        # weights), so the first page does not pay for it.
        redact.paddleocr_reader([self.cfg.lang], cpu_threads=self.cfg.cpu_threads,
                                enable_mkldnn=self.cfg.enable_mkldnn)
        return redact.paddleocr_engine([self.cfg.lang], max_edge_px=self.cfg.max_edge_px,
                                       min_confidence=self.cfg.min_confidence,
                                       cpu_threads=self.cfg.cpu_threads,
                                       enable_mkldnn=self.cfg.enable_mkldnn)

    def _engine_here(self) -> Callable:
        if self._engine is None:
            self._engine = self._build()
        self.loaded = True
        return self._engine

    def load(self) -> None:
        self._submit(self._engine_here)

    def read(self, image) -> list:
        return self._submit(lambda: list(self._engine_here()(image)))


def _decode(data: bytes, max_pixels: int):
    """PIL image from PNG/JPEG bytes, or (status, error) for the client."""
    if data.startswith(_PNG_MAGIC):
        kind = "png"
    elif data.startswith(_JPEG_MAGIC):
        kind = "jpeg"
    else:
        return None, (415, "the body is not a PNG or JPEG image")
    from PIL import Image

    # Image.open reads only the header; the size check below refuses anything over
    # the limit before a pixel is decoded. Pillow's own bomb guard stays at its default.
    try:
        image = Image.open(io.BytesIO(data))
        width, height = image.size
        if width <= 0 or height <= 0:
            return None, (400, "the image has no pixels")
        if width * height > max_pixels:
            return None, (413, f"the image has {width * height} pixels; the limit is "
                               f"{max_pixels}")
        if (image.format or "").lower() != kind:
            return None, (415, "the image format does not match its bytes")
        image.load()
        return image.convert("RGB"), None
    except Image.DecompressionBombError:
        return None, (413, "the image has too many pixels")
    except (OSError, ValueError, TypeError, SyntaxError, EOFError):
        # A decoder failure is the client's input (PIL raises OSError, including
        # UnidentifiedImageError, ValueError and, for some broken headers,
        # SyntaxError).
        return None, (400, "the image could not be decoded")


class OcrHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "pii-firewall-ocr/1.0"

    cfg: Config
    runner: OcrRunner

    def _json(self, status: int, payload: dict, close: bool = False) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _path(self) -> str:
        return self.path.split("?", 1)[0]

    def do_GET(self) -> None:
        if self._path() == "/health":
            self._json(200, {"status": "ok", "engine": "paddleocr", "lang": self.cfg.lang,
                             "loaded": bool(self.runner.loaded)})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self._path() != "/ocr":
            self._json(404, {"error": "not found"}, close=True)
            return
        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length) if raw_length is not None else -1
        except ValueError:
            length = -1
        if length < 0:
            self._json(411, {"error": "Content-Length is required"}, close=True)
            return
        if length > self.cfg.max_image_bytes:
            # The body is not read; close so it cannot be taken as the next request.
            self._json(413, {"error": f"the image is {length} bytes; the limit is "
                                       f"{self.cfg.max_image_bytes}"}, close=True)
            return
        data = self.rfile.read(length) if length else b""
        image, problem = _decode(data, self.cfg.max_pixels)
        if problem:
            self._json(problem[0], {"error": problem[1]})
            return
        started = time.monotonic()
        try:
            words = fragments_to_words(self.runner.read(image))
        except _ENGINE_ERRORS as exc:  # never leak a trace or page content
            LOG.error("OCR failed on a %dx%d page (%s).", image.width, image.height,
                      describe_failure(exc))
            self._json(500, {"error": "ocr failed"})
            return
        elapsed = int((time.monotonic() - started) * 1000)
        LOG.info("OCR: %dx%d page, %d bytes -> %d word(s) in %d ms.", image.width,
                 image.height, length, len(words), elapsed)
        self._json(200, {"engine": "paddleocr", "lang": self.cfg.lang,
                         "width": image.width, "height": image.height,
                         "elapsed_ms": elapsed, "words": words})

    def log_message(self, fmt: str, *args) -> None:
        LOG.debug("%s - %s", self.address_string(), fmt % args)


def fragments_to_words(fragments) -> list:
    """Word entries for the response (:func:`redactor.ocr_wire.fragments_to_words`)."""
    from redactor.ocr_wire import fragments_to_words as convert

    return convert(fragments)


# --------------------------------------------------------------------------- #
# Startup self-check
# --------------------------------------------------------------------------- #
SELF_CHECK_TEXT = "OCR 2026"


def _self_check_image():
    """A small white image with one printed line. Synthetic: no customer data."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (320, 96), "white")
    try:
        font = ImageFont.load_default(size=40)
    except (TypeError, OSError):
        font = ImageFont.load_default()
    ImageDraw.Draw(image).text((16, 24), SELF_CHECK_TEXT, fill="black", font=font)
    return image


def paddle_version() -> str:
    """Installed paddlepaddle version, read from package metadata (no import)."""
    try:
        return importlib.metadata.version("paddlepaddle")
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


# Paddle's C++ error classes (paddle/common/errors.h), as they appear in its messages,
# for example "(PreconditionNotMet) ..." or "InvalidArgumentError: ...".
PADDLE_ERROR_CLASSES = (
    "InvalidArgument", "NotFound", "OutOfRange", "AlreadyExists", "ResourceExhausted",
    "PreconditionNotMet", "PermissionDenied", "ExecutionTimeout", "Unimplemented",
    "Unavailable", "Fatal", "External",
)
# oneDNN's own status phrases (dnnl::error), fixed strings with no input in them.
ONEDNN_PHRASES = (
    "could not create a primitive descriptor", "could not create a primitive",
    "could not execute a primitive", "could not create a memory object",
    "could not get a primitive descriptor",
)
_PADDLE_CLASSES = "|".join(PADDLE_ERROR_CLASSES)
_PADDLE_CLASS_RE = re.compile(r"\((" + _PADDLE_CLASSES + r")\)|\b(" + _PADDLE_CLASSES
                              + r")Error\b")


def _innermost_frame(exc: BaseException) -> str:
    frames = traceback.extract_tb(exc.__traceback__) if exc.__traceback__ else []
    if not frames:
        return "no frame"
    frame = frames[-1]
    path = frame.filename.replace("\\", "/")
    if "site-packages/" in path:
        path = path.rsplit("site-packages/", 1)[1]
    else:
        path = os.path.basename(path)
    return f"{path}:{frame.lineno}"


def describe_failure(exc: BaseException) -> str:
    """A log-safe description of an engine failure.

    The exception type, the innermost Python frame as ``file:line``, and, when the
    message contains them, Paddle's error class and the oneDNN status phrase. Both
    come from the fixed lists above; nothing else from the message is used, so text
    the engine might echo from its input never reaches the log.
    """
    parts = [f"{type(exc).__name__} at {_innermost_frame(exc)}"]
    try:
        message = str(exc)
    except (ValueError, TypeError, RuntimeError):  # a message that cannot render
        message = ""
    match = _PADDLE_CLASS_RE.search(message)
    if match:
        parts.append(f"paddle {match.group(1) or match.group(2)}")
    lowered = message.lower()
    phrase = next((p for p in ONEDNN_PHRASES if p in lowered), None)
    if phrase:
        parts.append(f"oneDNN '{phrase}'")
    return ", ".join(parts)


SELF_CHECK_READS = 2
SELF_CHECK_TIMEOUT_S = 600.0


def _png(image) -> bytes:
    """PNG bytes of ``image``, encoded the way the Backend's client encodes a page."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _self_check_request(cfg: Config, runner: OcrRunner, data: bytes) -> tuple:
    """One self-check request: decode the PNG bytes, read them, convert to words.
    Returns ``(words, ms)``."""
    started = time.monotonic()
    image, problem = _decode(data, cfg.max_pixels)
    if problem:
        raise RuntimeError(f"the self-check image was refused ({problem[0]})")
    words = fragments_to_words(runner.read(image))
    return [w["text"] for w in words], int((time.monotonic() - started) * 1000)


def _self_check_reads(cfg: Config, runner: OcrRunner) -> list:
    """Read the synthetic image SELF_CHECK_READS times, as requests arrive.

    Each read decodes the PNG bytes with the request decoder and is submitted from a
    new thread that ends afterwards, like a request thread of the HTTP server.
    Returns ``[(word_count, ms), ...]``; raises the first failure.
    """
    data = _png(_self_check_image())
    results: list = []
    for _ in range(SELF_CHECK_READS):
        # A new one-thread pool per read: its thread ends when the pool shuts down,
        # like a request thread. Future.result() re-raises a failure here.
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr-self-check")
        timed_out = False
        try:
            future = pool.submit(_self_check_request, cfg, runner, data)
            try:
                results.append(future.result(timeout=SELF_CHECK_TIMEOUT_S))
            except FutureTimeoutError as exc:
                timed_out = True
                raise TimeoutError(
                    f"a self-check read took over {SELF_CHECK_TIMEOUT_S:g}s") from exc
        finally:
            pool.shutdown(wait=not timed_out)
    texts = [r[0] for r in results]
    if not texts[0]:
        raise RuntimeError("the self-check read no words")
    if any(t != texts[0] for t in texts[1:]):
        raise RuntimeError("the self-check reads returned different words")
    return [(len(t), ms) for t, ms in results]


def start_pipeline(cfg: Config, runner: OcrRunner) -> bool:
    """Load the pipeline and run the startup self-check (see the module docstring).

    Returns False when either step fails: the caller then refuses to start. A failure
    is logged as one line with the settings and :func:`describe_failure`.
    """
    settings = (f"oneDNN {'on' if cfg.enable_mkldnn else 'off'}, cpu_threads "
                f"{cfg.cpu_threads}, paddlepaddle {paddle_version()}")
    started = time.monotonic()
    try:
        runner.load()
        loaded_s = time.monotonic() - started
        reads = _self_check_reads(cfg, runner)
    except _ENGINE_ERRORS as exc:  # a failure here means do not serve
        LOG.error("OCR self-check failed (%s): %s. Not starting.", settings,
                  describe_failure(exc))
        return False
    LOG.info("PaddleOCR pipeline ready in %.1fs; self-check read %d word(s) %d times "
             "in %s ms, each from a new request thread, all on the %s thread (%s).",
             loaded_s, reads[0][0], len(reads), "/".join(str(ms) for _, ms in reads),
             runner.WORKER_NAME, settings)
    return True


# --------------------------------------------------------------------------- #
# stdout filter
# --------------------------------------------------------------------------- #
# With oneDNN on, paddlepaddle's native code prints a capability-check line
# ("ReduceMeanCheckIfOneDNNSupport ...") to stdout for each matching operator on every
# page. It is informational and would fill the journal, so the service reads its own
# stdout through a pipe and drops only lines that contain these markers. Everything
# else on stdout passes through unchanged; logging goes to stderr and is not filtered.
STDOUT_DROP_MARKERS = (b"ReduceMeanCheckIfOneDNNSupport",)


class LineFilter:
    """Byte-stream filter: drops whole lines containing a marker.

    A line longer than ``max_line`` without a newline is passed through as is, so a
    writer can never make the buffer grow without bound.
    """

    def __init__(self, markers=STDOUT_DROP_MARKERS, max_line: int = 65536) -> None:
        self.markers = tuple(markers)
        self.max_line = max_line
        self.dropped = 0
        self._buf = b""

    def _keep(self, line: bytes) -> bool:
        if any(marker in line for marker in self.markers):
            self.dropped += 1
            return False
        return True

    def feed(self, data: bytes) -> bytes:
        self._buf += data
        *lines, self._buf = self._buf.split(b"\n")
        out = b"".join(line + b"\n" for line in lines if self._keep(line))
        if len(self._buf) > self.max_line:
            out, self._buf = out + self._buf, b""
        return out

    def flush(self) -> bytes:
        rest, self._buf = self._buf, b""
        return rest if rest and self._keep(rest) else b""


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def install_stdout_filter(markers=STDOUT_DROP_MARKERS) -> bool:
    """Route file descriptor 1 through :class:`LineFilter` (native writers included).

    If the reader thread stops for any reason, fd 1 is pointed back at the original
    stdout so no writer blocks on a full pipe.
    """
    try:
        sys.stdout.flush()
        original = os.dup(1)
        read_fd, write_fd = os.pipe()
        os.dup2(write_fd, 1)
        os.close(write_fd)
    except OSError as exc:
        LOG.warning("stdout filter not installed (%s); paddle's oneDNN check lines "
                    "will reach the journal.", type(exc).__name__)
        return False
    line_filter = LineFilter(markers)

    def pump() -> None:
        try:
            while True:
                data = os.read(read_fd, 65536)
                if not data:
                    break
                out = line_filter.feed(data)
                if out:
                    _write_all(original, out)
            tail = line_filter.flush()
            if tail:
                _write_all(original, tail)
        finally:
            # The reader stopped (an error of any type, or end of input): point fd 1
            # back at the original stdout so no writer blocks on a full pipe.
            try:
                os.dup2(original, 1)
            except OSError as exc:
                LOG.debug("stdout could not be restored (%s).", type(exc).__name__)

    threading.Thread(target=pump, name="stdout-filter", daemon=True).start()
    return True


class OcrServiceConfigError(log_safety.PublicError, ValueError):
    """The OCR service settings are unusable; it refuses to start."""


class _Server(ThreadingHTTPServer):
    """``ThreadingHTTPServer`` whose unhandled request errors are logged by class
    name. The default ``handle_error`` prints the traceback to stderr."""

    def handle_error(self, request, client_address) -> None:
        error = sys.exc_info()[1]
        LOG.error("Unhandled error while serving a request (%s).", type(error).__name__)


def build_server(cfg: Optional[Config] = None, runner: Optional[OcrRunner] = None
                 ) -> ThreadingHTTPServer:
    cfg = cfg or Config()
    if cfg.listen_host not in _LOOPBACK:
        raise OcrServiceConfigError("OCR_LISTEN_HOST must be a loopback address: the "
                                    "auth middleware is the only network path to this "
                                    "service.")
    OcrHandler.cfg = cfg
    OcrHandler.runner = runner or OcrRunner(cfg)
    httpd = _Server((cfg.listen_host, cfg.listen_port), OcrHandler)
    httpd.daemon_threads = True
    return httpd


def main() -> int:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO").upper(),
                        format="%(asctime)s %(levelname)s [ocr] %(message)s")
    log_safety.install()
    app_dir = os.path.dirname(os.path.abspath(__file__))
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    cfg = Config()
    try:
        httpd = build_server(cfg)
    except OcrServiceConfigError as exc:
        LOG.error("Refusing to start: %s (%s)", exc.public_message, type(exc).__name__)
        return 2
    except ValueError as exc:
        LOG.error("Refusing to start: the configuration is invalid (%s).",
                  type(exc).__name__)
        return 2
    LOG.info("OCR service config: %s", json.dumps(cfg.redacted()))
    if cfg.stdout_filter:
        install_stdout_filter()
    if cfg.preload:
        if not start_pipeline(cfg, OcrHandler.runner):
            httpd.server_close()
            return 3
    else:
        LOG.warning("OCR_PRELOAD=0: the pipeline loads on the first page and the "
                    "startup self-check does not run.")
    LOG.info("listening on %s:%s", cfg.listen_host, cfg.listen_port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
