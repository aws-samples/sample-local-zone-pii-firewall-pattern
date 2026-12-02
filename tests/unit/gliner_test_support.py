# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""A stand-in for the GLiNER host's HTTP API, for GlinerDetector tests.

``FakeGlinerTransport`` has the call signature of ``requests.post`` and answers like
``POST /detect`` would: it finds a fixed list of person names and Turkish-style phone
numbers in the window text it is sent, with character offsets into THAT window. Phone
numbers are matched greedily, so a number cut off at the end of a window is reported
as a fragment, the way a real model reports a partial span.
"""
from __future__ import annotations

import re
import secrets
from typing import Any, Dict, List, Optional

NAMES = ("Martha Rivera", "Ali Yilmaz", "Ayse Demir")
_PHONE = re.compile(r"\+90(?: \d+)+")


def throwaway_credential() -> str:
    """A random bearer value generated at runtime (never a literal in the tests)."""
    return secrets.token_urlsafe(24)


class FakeResponse:
    def __init__(self, status_code: int = 200, body: Any = None, raise_json: bool = False):
        self.status_code = status_code
        self._body = body
        self._raise_json = raise_json

    def json(self):
        if self._raise_json:
            raise ValueError("not json")
        return self._body


def find_entities(text: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for name in NAMES:
        for match in re.finditer(re.escape(name), text):
            out.append({"type": "PERSON", "text": match.group(0), "start": match.start(),
                        "end": match.end(), "score": 0.93})
    for match in _PHONE.finditer(text):
        out.append({"type": "PHONE_NUMBER", "text": match.group(0), "start": match.start(),
                    "end": match.end(), "score": 0.88})
    out.sort(key=lambda e: e["start"])
    return out


class FakeGlinerTransport:
    """Records every call; answers with :func:`find_entities` unless overridden."""

    def __init__(self, responder=None):
        self.calls: List[Dict[str, Any]] = []
        self._responder = responder

    def __call__(self, url, json=None, headers=None, timeout=None, allow_redirects=True,
                 **kwargs):
        self.calls.append({"url": url, "json": json, "headers": dict(headers or {}),
                           "timeout": timeout, "allow_redirects": allow_redirects})
        if self._responder is not None:
            return self._responder(json["text"])
        return FakeResponse(200, {"entities": find_entities(json["text"])})

    @property
    def texts(self) -> List[str]:
        return [c["json"]["text"] for c in self.calls]


def make_detector(transport: Optional[FakeGlinerTransport] = None, **kwargs):
    from orchestrator.gliner_detector import GlinerDetector

    transport = transport or FakeGlinerTransport()
    bearer = kwargs.pop("bearer", None) or throwaway_credential()
    detector = GlinerDetector(
        "http://10.0.2.17:8000",
        token_provider=kwargs.pop("token_provider", lambda: bearer),
        post_fn=transport,
        **kwargs,
    )
    return detector, transport, bearer
