# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Layer 1 text PII detection: the in-zone GLiNER host.

Every chat message and every page of text extracted from an upload (PDF text layer
or OCR) is sent to the GLiNER model on the PII-Detect instance in the Local Zone,
and nowhere else, BEFORE any tokenization. Nothing in this module talks to Amazon
Bedrock.

Wire format
-----------
``POST {PII_DETECT_URL}/detect`` with ``{"text", "labels", "threshold"}`` returns
``{"entities": [{"type", "text", "start", "end", "score"}]}``. The host's
``auth_middleware.py`` on :8000 accepts only a Cognito M2M access token with scope
``pii-firewall/inference`` and answers anything else with a 302 to the hosted UI,
so a redirect here means "the credential was refused", never "follow it".

Windowing
---------
GLiNER's ``predict_entities`` silently truncates its input at the model's maximum
length (about 384 words). The server does not split long text, so this client does:

* Text is cut into windows of about ``GLINER_WINDOW_CHARS`` characters. A cut is
  moved back to the nearest whitespace in the second half of the window, so a word
  is not split unless it is longer than half a window.
* Consecutive windows overlap by about ``GLINER_WINDOW_OVERLAP`` characters, and each
  window after the first starts at a word boundary. Any entity shorter than the
  overlap therefore appears whole in at least one window.
* Each window's offsets are shifted back into the original text and checked against
  it character for character.

De-duplication
--------------
An entity in an overlap region is reported twice, and an entity that straddles a cut
can be reported once whole and once as a fragment. After offset mapping:

1. Spans of the same canonical type that overlap or touch are merged into one span
   covering their union, with the highest score.
2. Spans of different types that still overlap are merged into one span covering
   their union, typed by the highest-scoring span. Within one window GLiNER already
   returns a non-overlapping set chosen by score; this applies the same rule across
   windows, and taking the union means no fragment is left uncovered downstream.
3. A span from a deterministic rule (a Turkish pattern, ``raw_type`` ``TR_PATTERN:*``,
   or an administrator's custom pattern, ``CUSTOM_PATTERN:*``) wins any overlap with
   a model span whatever the scores: the merged span keeps the rule's type, its
   ``raw_type`` and its score. Between two rule spans the score decides as above.
   The same merge serves ``layer1_rules.merge_detections`` for chat and document
   text, so a rule span keeps its certainty and is never sent to the low-confidence
   checker (``orchestrator.span_guard``).

Fail closed
-----------
Any failure raises :class:`DetectionUnavailable`: no M2M token, a connection error or
timeout, any status other than 200 (including a 302 from the middleware), a body that
is not the expected JSON, or offsets that do not match the text that was sent. The
detector never returns ``[]`` to mean "something went wrong"; callers must refuse the
request instead. Text above ``GLINER_MAX_TOTAL_CHARS`` raises
:class:`DetectionInputTooLarge` (a subclass) rather than being truncated.

Exception messages never contain the text under inspection or the response body, so
they are safe to log and to store in an audit row.

Configuration (environment)
---------------------------
PII_DETECT_URL           Base URL of the PII-Detect middleware, e.g.
                         ``http://10.0.2.17:8000`` (no path). Required.
GLINER_TIMEOUT           Per-request timeout in seconds (default 20).
GLINER_WINDOW_CHARS      Window size in characters (default 1000).
GLINER_WINDOW_OVERLAP    Overlap between windows in characters (default 150).
GLINER_THRESHOLD         Optional score threshold sent to the server; when unset the
                         server's own default applies.
GLINER_MAX_TOTAL_CHARS   Hard cap on input length (default 500000).
PII_DETECT_MODEL_ID      Model id serving on the host (written by scripts/deploy.py).
PII_DETECT_RUNTIME       Runtime serving on the host: torch | onnx-fp32 | onnx-fp16
                         (written by scripts/deploy.py from the host's deploy-time
                         decision). Both are part of the detection-cache key; when a
                         /detect response reports different values, the response wins.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import requests

from orchestrator.cognito_m2m import SCOPE_INFERENCE, get_token
from orchestrator.entity_policy import normalize_type
from orchestrator.span_guard import from_deterministic_detector

# What the M2M token provider can raise: the IdP call (M2MTokenError and the other
# token errors are RuntimeErrors), the network (OSError, which includes requests'
# errors) and a malformed answer (ValueError, TypeError, KeyError).
_TOKEN_ERRORS = (RuntimeError, OSError, ValueError, TypeError, KeyError)

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 20.0
DEFAULT_WINDOW_CHARS = 1000
DEFAULT_WINDOW_OVERLAP = 150
DEFAULT_MAX_TOTAL_CHARS = 500_000
# Below this a window cannot hold a useful amount of context for the model.
_MIN_WINDOW_CHARS = 100

UNAVAILABLE_DETAIL = "PII detection is unavailable; the request was not sent to the model."


class DetectionUnavailable(RuntimeError):
    """Layer 1 detection could not produce a trustworthy result. Fail closed."""


class DetectionInputTooLarge(DetectionUnavailable):
    """The text exceeds ``GLINER_MAX_TOTAL_CHARS``; it is refused, never truncated."""


def _env_float(name: str, default: Optional[float]) -> Optional[float]:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Ignoring non-numeric %s; using %s.", name, default)
        return default


def _env_int(name: str, default: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Ignoring non-integer %s; using %s.", name, default)
        return default


_IDENTITY_RE = re.compile(r"\A[A-Za-z0-9._:/@+-]{1,128}\Z")


def _identity(value: Any) -> Optional[str]:
    """A model id or runtime name, or None when absent or not a plain token."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if _IDENTITY_RE.match(value) else None


def split_windows(text: str, size: int, overlap: int) -> List[Tuple[int, int]]:
    """``(start, end)`` character windows covering ``text`` with overlap.

    Every character of ``text`` is inside at least one window. See the module
    docstring for the boundary rules.
    """
    n = len(text)
    if n <= size:
        return [(0, n)]
    windows: List[Tuple[int, int]] = []
    start = 0
    while True:
        end = min(start + size, n)
        if end < n:
            # Cut at the last whitespace in the second half of the window. text[end]
            # exists here (end < n), so a cut exactly at the window edge is allowed.
            low = start + size // 2
            for i in range(end, low - 1, -1):
                if text[i].isspace():
                    end = i
                    break
        windows.append((start, end))
        if end >= n:
            return windows
        nxt = end - overlap
        # Start the next window at a word boundary unless it already is one.
        if nxt > 0 and not text[nxt - 1].isspace():
            for i in range(nxt, end):
                if text[i].isspace():
                    nxt = i + 1
                    break
        # overlap < size // 2 and end >= start + size // 2 guarantee progress; the
        # max() is a backstop against an infinite loop if that ever stops holding.
        start = max(nxt, start + 1)


def _merge_spans(spans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collapse duplicate and overlapping spans (see "De-duplication" above)."""

    def better(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
        rule_a, rule_b = from_deterministic_detector(a), from_deterministic_detector(b)
        if rule_a != rule_b:
            return a if rule_a else b
        sa = a["score"] if a["score"] is not None else -1.0
        sb = b["score"] if b["score"] is not None else -1.0
        if sa != sb:
            return a if sa > sb else b
        return a if (a["end"] - a["start"]) >= (b["end"] - b["start"]) else b

    def union(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
        winner = better(a, b)
        if from_deterministic_detector(winner):
            score = winner["score"]  # the rule's certainty, not the model's
        else:
            scores = [s for s in (a["score"], b["score"]) if s is not None]
            score = max(scores) if scores else None
        return {
            "type": winner["type"],
            "raw_type": winner["raw_type"],
            "start": min(a["start"], b["start"]),
            "end": max(a["end"], b["end"]),
            "score": score,
        }

    # 1) Same type: merge overlapping or touching spans.
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for span in spans:
        by_type.setdefault(span["type"], []).append(span)
    same_merged: List[Dict[str, Any]] = []
    for group in by_type.values():
        group.sort(key=lambda s: (s["start"], -s["end"]))
        current = dict(group[0])
        for span in group[1:]:
            if span["start"] <= current["end"]:
                current = union(current, span)
            else:
                same_merged.append(current)
                current = dict(span)
        same_merged.append(current)

    # 2) Different types: merge whatever still overlaps (strictly).
    same_merged.sort(key=lambda s: (s["start"], -s["end"]))
    out: List[Dict[str, Any]] = []
    for span in same_merged:
        if out and span["start"] < out[-1]["end"]:
            out[-1] = union(out[-1], span)
        else:
            out.append(dict(span))
    return out


class GlinerDetector:
    """Calls the in-zone GLiNER host. ``detect(text)`` has the Layer 1 contract:

    a list of ``{"type", "text", "start", "end", "score", "raw_type"}`` sorted by
    ``start``, with offsets into ``text`` and ``type`` folded to its canonical
    policy key by :func:`orchestrator.entity_policy.normalize_type`.
    """

    configured = True

    def __init__(
        self,
        base_url: Optional[str] = None,
        *,
        timeout: Optional[float] = None,
        window_chars: Optional[int] = None,
        window_overlap: Optional[int] = None,
        threshold: Optional[float] = None,
        max_total_chars: Optional[int] = None,
        labels: Optional[Sequence[str]] = None,
        token_provider: Optional[Callable[[], Optional[str]]] = None,
        post_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        raw_url = (base_url if base_url is not None else os.environ.get("PII_DETECT_URL", ""))
        raw_url = (raw_url or "").strip().rstrip("/")
        parsed = urlparse(raw_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("PII_DETECT_URL must be an http:// or https:// base URL.")
        if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
            raise ValueError("PII_DETECT_URL must be a base URL with no path or query.")
        self.base_url = raw_url
        self.detect_url = f"{raw_url}/detect"

        self.timeout = float(
            timeout if timeout is not None else _env_float("GLINER_TIMEOUT", DEFAULT_TIMEOUT)
        )
        self.window_chars = int(
            window_chars if window_chars is not None
            else _env_int("GLINER_WINDOW_CHARS", DEFAULT_WINDOW_CHARS)
        )
        self.window_overlap = int(
            window_overlap if window_overlap is not None
            else _env_int("GLINER_WINDOW_OVERLAP", DEFAULT_WINDOW_OVERLAP)
        )
        self.threshold = threshold if threshold is not None else _env_float("GLINER_THRESHOLD", None)
        self.max_total_chars = int(
            max_total_chars if max_total_chars is not None
            else _env_int("GLINER_MAX_TOTAL_CHARS", DEFAULT_MAX_TOTAL_CHARS)
        )
        if self.timeout <= 0:
            raise ValueError("GLINER_TIMEOUT must be positive.")
        if self.window_chars < _MIN_WINDOW_CHARS:
            raise ValueError(f"GLINER_WINDOW_CHARS must be at least {_MIN_WINDOW_CHARS}.")
        if not 0 <= self.window_overlap < self.window_chars // 2:
            raise ValueError("GLINER_WINDOW_OVERLAP must be >= 0 and below half the window.")
        if self.max_total_chars <= 0:
            raise ValueError("GLINER_MAX_TOTAL_CHARS must be positive.")
        self.labels = list(labels) if labels else None
        # What serves on the host. Public strings; part of the detection-cache key.
        self.model_id = _identity(os.environ.get("PII_DETECT_MODEL_ID"))
        self.runtime = _identity(os.environ.get("PII_DETECT_RUNTIME"))
        self._token_provider = token_provider or (lambda: get_token(SCOPE_INFERENCE))
        self._post = post_fn if post_fn is not None else requests.post

    def describe(self) -> Dict[str, Any]:
        """Configuration for a startup log line (contains no credential)."""
        return {
            "url": self.detect_url,
            "timeout": self.timeout,
            "window_chars": self.window_chars,
            "window_overlap": self.window_overlap,
            "threshold": self.threshold,
            "max_total_chars": self.max_total_chars,
            "model_id": self.model_id,
            "runtime": self.runtime,
        }

    # -- public ---------------------------------------------------------------
    def detect(self, text: str) -> List[Dict[str, Any]]:
        if not isinstance(text, str):
            raise DetectionUnavailable("Detector input must be a string.")
        if not text.strip():
            return []
        if len(text) > self.max_total_chars:
            raise DetectionInputTooLarge(
                f"Input is {len(text)} characters; the detection limit is "
                f"{self.max_total_chars}. It was not examined or forwarded."
            )

        started = time.monotonic()
        credential = self._credential()
        windows = split_windows(text, self.window_chars, self.window_overlap)
        spans: List[Dict[str, Any]] = []
        for index, (w_start, w_end) in enumerate(windows):
            chunk = text[w_start:w_end]
            if not chunk.strip():
                continue
            for entity in self._detect_window(chunk, credential, index):
                spans.append({
                    "type": entity["type"],
                    "raw_type": entity["raw_type"],
                    "start": entity["start"] + w_start,
                    "end": entity["end"] + w_start,
                    "score": entity["score"],
                })

        merged = _merge_spans(spans) if spans else []
        result = []
        for span in merged:
            item = {
                "type": span["type"],
                "text": text[span["start"]:span["end"]],
                "start": span["start"],
                "end": span["end"],
                "raw_type": span["raw_type"],
            }
            if span["score"] is not None:
                item["score"] = span["score"]
            result.append(item)
        result.sort(key=lambda e: e["start"])
        logger.info(
            "GLiNER detection: %d chars in %d window(s) -> %d span(s) in %.0f ms.",
            len(text), len(windows), len(result), (time.monotonic() - started) * 1000,
        )
        return result

    # -- internals ------------------------------------------------------------
    def _credential(self) -> str:
        # Any token failure fails closed: a listed error (the IdP call, the network,
        # a malformed answer) is turned into DetectionUnavailable by the except
        # clause, and an error of any other type by the finally clause.
        handled = False
        try:
            value = self._token_provider()
            handled = True
        except _TOKEN_ERRORS as exc:
            handled = True
            raise DetectionUnavailable(
                f"No Cognito M2M token for {SCOPE_INFERENCE} ({type(exc).__name__})."
            ) from exc
        finally:
            if not handled:
                error = sys.exc_info()[1]
                raise DetectionUnavailable(
                    f"No Cognito M2M token for {SCOPE_INFERENCE} ({type(error).__name__})."
                ) from error
        if not value or not isinstance(value, str):
            raise DetectionUnavailable(f"No Cognito M2M token for {SCOPE_INFERENCE}.")
        return value

    def _detect_window(self, chunk: str, credential: str, index: int) -> List[Dict[str, Any]]:
        url = self.detect_url
        if urlparse(url).scheme not in ("http", "https"):
            raise DetectionUnavailable("PII detection URL has an unsupported scheme.")
        safe = credential.replace("\r", "").replace("\n", "").replace("\x00", "").strip()
        if not safe:
            raise DetectionUnavailable(f"No Cognito M2M token for {SCOPE_INFERENCE}.")
        headers = {"Authorization": f"Bearer {safe}", "Content-Type": "application/json"}
        payload = {"text": chunk, "labels": self.labels, "threshold": self.threshold}
        try:
            resp = self._post(
                url,
                json=payload,
                headers=headers,
                timeout=self.timeout,
                # A 302 from the middleware means the token was refused; following it
                # would fetch the Cognito login page and look like a 200.
                allow_redirects=False,
            )
        except requests.Timeout as exc:
            raise DetectionUnavailable(
                f"GLiNER call timed out after {self.timeout:g}s (window {index})."
            ) from exc
        except (requests.RequestException, OSError) as exc:
            raise DetectionUnavailable(
                f"GLiNER host unreachable ({type(exc).__name__}, window {index})."
            ) from exc

        status = getattr(resp, "status_code", 0)
        if status != 200:
            if 300 <= status < 400:
                raise DetectionUnavailable(
                    f"GLiNER middleware redirected (HTTP {status}): the M2M token was refused."
                )
            raise DetectionUnavailable(f"GLiNER returned HTTP {status} (window {index}).")
        # Any parse failure fails closed (ValueError covers JSONDecodeError; any other
        # error type is turned into DetectionUnavailable by the finally clause).
        parsed = False
        try:
            body = resp.json()
            parsed = True
        except ValueError as exc:
            parsed = True
            raise DetectionUnavailable(f"GLiNER response was not JSON (window {index}).") from exc
        finally:
            if not parsed:
                error = sys.exc_info()[1]
                raise DetectionUnavailable(
                    f"GLiNER response could not be read (window {index}).") from error
        if not isinstance(body, dict) or not isinstance(body.get("entities"), list):
            raise DetectionUnavailable(
                f"GLiNER response has no 'entities' list (window {index})."
            )
        self._observe_serving(body)
        return [self._validate(item, chunk, index) for item in body["entities"]]

    def _observe_serving(self, body: Dict[str, Any]) -> None:
        """Adopt the model id / runtime the host reports for this response."""
        for attr, key in (("model_id", "model"), ("runtime", "runtime")):
            reported = _identity(body.get(key))
            if reported and reported != getattr(self, attr):
                logger.warning("GLiNER host reports %s=%s (was %s); detection-cache "
                               "keys follow it.", attr, reported, getattr(self, attr))
                setattr(self, attr, reported)

    @staticmethod
    def _validate(item: Any, chunk: str, index: int) -> Dict[str, Any]:
        if not isinstance(item, dict):
            raise DetectionUnavailable(f"GLiNER entity is not an object (window {index}).")
        raw_type = item.get("type")
        start, end = item.get("start"), item.get("end")
        if not isinstance(raw_type, str) or not raw_type.strip():
            raise DetectionUnavailable(f"GLiNER entity has no type (window {index}).")
        if (not isinstance(start, int) or not isinstance(end, int)
                or isinstance(start, bool) or isinstance(end, bool)
                or not 0 <= start < end <= len(chunk)):
            raise DetectionUnavailable(
                f"GLiNER entity offsets are outside the text (window {index})."
            )
        reported = item.get("text")
        if reported is not None and reported != chunk[start:end]:
            raise DetectionUnavailable(
                f"GLiNER entity text does not match its offsets (window {index})."
            )
        score = item.get("score")
        if score is not None:
            try:
                score = float(score)
            except (TypeError, ValueError) as exc:
                raise DetectionUnavailable(
                    f"GLiNER entity score is not a number (window {index})."
                ) from exc
        return {
            "type": normalize_type(raw_type),
            "raw_type": raw_type.strip().upper(),
            "start": start,
            "end": end,
            "score": score,
        }


class UnconfiguredDetector:
    """Stands in when ``PII_DETECT_URL`` is missing or invalid. Every call raises.

    There is deliberately no fallback detector: without the in-zone GLiNER host the
    only way to "detect" would be to send raw text somewhere else.
    """

    configured = False

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def describe(self) -> Dict[str, Any]:
        return {"configured": False, "reason": self.reason}

    def detect(self, text: str) -> List[Dict[str, Any]]:
        raise DetectionUnavailable(self.reason)


def detector_from_env():
    """The Layer 1 detector for this process: GLiNER, or one that always refuses."""
    url = (os.environ.get("PII_DETECT_URL") or "").strip()
    if not url:
        return UnconfiguredDetector(
            "PII_DETECT_URL is not set, so there is no Layer 1 detector."
        )
    try:
        return GlinerDetector(url)
    except ValueError as exc:
        return UnconfiguredDetector(f"Layer 1 detector configuration is invalid: {exc}")
