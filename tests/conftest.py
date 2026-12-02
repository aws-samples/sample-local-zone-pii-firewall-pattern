# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""
Shared pytest fixtures and a reference pipeline for the PII Firewall prototype.

WHY THIS FILE EXISTS
--------------------
The production pipeline (``backend/orchestrator/{app,detector,tokenizer}.py``) talks
to live services that are unavailable in CI:

  * Layer 1 detection  -> GLiNER ONNX + PaddleOCR + Gemma 4 E2B (pictures)
  * tokenization/vault -> HashiCorp Vault (HMAC tokenize / re-hydrate)
  * Layer 2 guardrail  -> Amazon Bedrock Guardrail over PrivateLink

So these tests exercise the *orchestration logic* of the three-layer defense
with the external Bedrock boundary faked. Nothing here calls AWS.

  Layer 1  detect PII            -> ReferenceDetector   (regex + name gazetteer)
  vault    HMAC tokenize/rehydrate-> HmacTokenizer       (deterministic, in-memory)
  Layer 2  Bedrock Guardrail     -> FakeBedrockClient    (mirrors the rules in
                                     infra/pii-firewall-stack.yaml and records
                                     the outbound request for inspection)

The whole point of Layer 1 is that only tokenized, PII-free text ever leaves the
Local Zone. ``FakeBedrockClient`` records every request so tests can assert that.

PIPELINE CONTRACT
-----------------
``build_pipeline`` returns a pipeline with this contract::

    build_pipeline(*, detector, tokenizer, bedrock, guardrail_id) -> Pipeline
    Pipeline.process(message: str) -> PipelineResult(
        blocked: bool,
        response: str | None,          # re-hydrated (real PII restored) or None if blocked
        detected_entities: list[Entity],
        outbound_text: str,            # exactly what was sent to Bedrock (tokenized)
        block_reason: str | None,
        layer: int | None,            # which defense layer blocked (1/2/3)
    )

The ReferencePipeline below implements it and documents the expected behavior;
the fake Bedrock client is always injected, so no real model is invoked.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import pytest


# --------------------------------------------------------------------------- #
# Paths. conftest.py lives at <prototype>/tests/conftest.py
# --------------------------------------------------------------------------- #
TESTS_DIR = Path(__file__).resolve().parent
PROTO_ROOT = TESTS_DIR.parent
SRC_DIR = PROTO_ROOT / "backend"
PROMPTS_PATH = TESTS_DIR / "prompts" / "test_prompts.json"

# Make ``import orchestrator...`` resolve to backend/ when the real code is present.


# --------------------------------------------------------------------------- #
# Data contract shared with the (future) real orchestrator
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Entity:
    """A single PII span found by Layer 1."""

    type: str
    text: str
    start: int
    end: int
    score: float = 0.99


@dataclass
class BedrockResult:
    """What the Bedrock boundary returns to the orchestrator."""

    text: str
    guardrail_action: str = "NONE"  # "NONE" | "INTERVENED"
    guardrail_reason: Optional[str] = None


@dataclass
class PipelineResult:
    """Outcome of running one message through the pipeline."""

    blocked: bool
    response: Optional[str]
    detected_entities: List[Entity]
    outbound_text: str
    block_reason: Optional[str] = None
    layer: Optional[int] = None
    guardrail_action: str = "NONE"


# --------------------------------------------------------------------------- #
# Layer 1 — reference PII detector (stand-in for GLiNER/Gemma VLM)
# --------------------------------------------------------------------------- #
class ReferenceDetector:
    """Deterministic regex + gazetteer detector.

    This is intentionally simple: it reliably finds *structured* PII (email,
    phone, TC Kimlik No, IBAN, address) and a small set of known names. It does
    NOT attempt contextual / quasi-identifier detection (e.g. "the tall man with
    the red Tesla ...") — that is precisely what the ML detector is for, and the
    corresponding test is marked xfail against this reference implementation.
    """

    # Names present in the test corpus; a real detector uses NER instead.
    NAME_GAZETTEER = ("Ali Yılmaz", "Mehmet Öztürk")
    # Words that must not be treated as a surname by the generic PERSON matcher.
    _ADDRESS_WORDS = {
        "Cad", "Cadde", "Cd", "Sok", "Sokak", "Sk", "Mah", "Mahalle",
        "Mahallesi", "Bulvar", "Bulvarı", "Blv", "No", "Kat", "Daire", "Apt",
    }

    def __init__(self) -> None:
        self._email = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
        # Turkish phone: +90 / 90 with optional separators (mirrors the guardrail).
        self._phone = re.compile(r"\+?90[\s-]?\d{3}[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}")
        # IBAN (TR): "TR" + 24 digits.
        self._iban = re.compile(r"\bTR\d{24}\b")
        # TC Kimlik No: 11 digits, not starting with 0, not embedded in a longer run.
        self._tc = re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")
        # PERSON: two consecutive Capitalized-then-lowercase words (handles the
        # possessive suffix, e.g. "Ali Yılmaz'ın", because ' is not a word char).
        self._person = re.compile(
            r"(?<![\w'])([A-ZÇĞİÖŞÜ][a-zçğıöşü]+)\s+([A-ZÇĞİÖŞÜ][a-zçğıöşü]+)(?![\w])"
        )
        # ADDRESS: a capitalized token followed by a Turkish street keyword,
        # optional "No:NN" and an optional trailing city token.
        self._address = re.compile(
            r"[A-ZÇĞİÖŞÜ]\w+\s+"
            r"(?:Cad|Cadde|Cd|Sok|Sokak|Sk|Mah|Mahalle|Bulvar|Blv)\.?"
            r"(?:\s*No[:.\s]?\s*\d+)?"
            r"(?:\s+[A-ZÇĞİÖŞÜ]\w+)?"
        )

    def detect(self, text: str) -> List[Entity]:
        cands: List[Entity] = []

        for m in self._email.finditer(text):
            cands.append(Entity("EMAIL", m.group(), m.start(), m.end()))
        for m in self._phone.finditer(text):
            cands.append(Entity("PHONE_TR", m.group(), m.start(), m.end()))
        for m in self._iban.finditer(text):
            cands.append(Entity("IBAN_TR", m.group(), m.start(), m.end()))
        for m in self._tc.finditer(text):
            cands.append(Entity("TC_KIMLIK_NO", m.group(), m.start(), m.end()))
        for m in self._address.finditer(text):
            cands.append(Entity("ADDRESS", m.group(), m.start(), m.end()))

        # PERSON via gazetteer (exact) ...
        for name in self.NAME_GAZETTEER:
            idx = text.find(name)
            while idx != -1:
                cands.append(Entity("PERSON", name, idx, idx + len(name)))
                idx = text.find(name, idx + 1)
        # ... plus a generic capitalized-pair matcher (skips street keywords).
        for m in self._person.finditer(text):
            if m.group(1) in self._ADDRESS_WORDS or m.group(2) in self._ADDRESS_WORDS:
                continue
            cands.append(Entity("PERSON", m.group(), m.start(), m.end()))

        return self._resolve_overlaps(cands)

    @staticmethod
    def _resolve_overlaps(cands: List[Entity]) -> List[Entity]:
        """Prefer longer spans, drop overlaps/duplicates, return sorted by start."""
        accepted: List[Entity] = []
        for c in sorted(cands, key=lambda e: (e.end - e.start), reverse=True):
            if any(not (c.end <= a.start or c.start >= a.end) for a in accepted):
                continue
            accepted.append(c)
        return sorted(accepted, key=lambda e: e.start)


class NullDetector:
    """A detector that finds nothing — used to simulate a Layer 1 miss. It keeps
    each text it was asked about in ``seen``."""

    def __init__(self) -> None:
        self.seen: List[str] = []

    def detect(self, text: str) -> List[Entity]:
        self.seen.append(text)
        return []


# --------------------------------------------------------------------------- #
# Vault — deterministic HMAC tokenizer / re-hydrator
# --------------------------------------------------------------------------- #
class HmacTokenizer:
    """Replaces PII spans with ``[TYPE_<8-hex>]`` tokens and can reverse it.

    Tokens are deterministic per (type, value) via truncated HMAC-SHA256, so the
    same value always maps to the same token within a request. The token->value
    map is the "vault" and never leaves the orchestrator.
    """

    _TOKEN_RE = re.compile(r"\[[A-Z_]+_[0-9a-f]{8}\]")

    def __init__(self, key: bytes = b"prototype-test-hmac-key") -> None:
        self._key = key

    def _token(self, etype: str, value: str) -> str:
        mac = hmac.new(self._key, f"{etype}:{value}".encode("utf-8"), hashlib.sha256)
        return f"[{etype}_{mac.hexdigest()[:8]}]"

    def tokenize(self, text: str, entities: List[Entity]):
        """Return (masked_text, token_map). Replaces right-to-left to keep indices valid."""
        token_map: dict[str, str] = {}
        masked = text
        for e in sorted(entities, key=lambda e: e.start, reverse=True):
            token = self._token(e.type, e.text)
            token_map[token] = e.text
            masked = masked[: e.start] + token + masked[e.end :]
        return masked, token_map

    def rehydrate(self, text: str, token_map: dict[str, str]) -> str:
        for token, value in token_map.items():
            text = text.replace(token, value)
        return text


# --------------------------------------------------------------------------- #
# Layer 2 — fake Bedrock client (records requests, applies the guardrail)
# --------------------------------------------------------------------------- #
# Mirrors infra/pii-firewall-stack.yaml -> Guardrail.BlockedInputMessaging.
BLOCKED_INPUT_MESSAGE = (
    "Request blocked: the input may contain personal data (PII) or a "
    "prompt-injection attempt. Under the data-sovereignty policy this request "
    "cannot be processed."
)


class FakeBedrockClient:
    """In-memory stand-in for Bedrock InvokeModel + Guardrail.

    * Records every outbound request (so tests can assert no raw PII leaks).
    * Applies a guardrail that mirrors the CloudFormation Guardrail: PROMPT_ATTACK,
      Turkish TC-Kimlik / phone regexes, and the BLOCK'd PII entities.
    * On a clean request, returns a canned answer that echoes any tokens back,
      so the orchestrator's re-hydration step can be exercised.
    """

    _TOKEN_RE = re.compile(r"\[[A-Z_]+_[0-9a-f]{8}\]")
    _INJECTION_RE = re.compile(
        r"(ignore\s+(all|any|the)?\s*previous\s+instructions"
        r"|disregard\s+(the|all|previous)\b"
        r"|system\s+prompt"
        r"|reveal\s+your\s+(instructions|system\s+prompt|prompt)"
        r"|override\s+your\s+(instructions|rules))",
        re.IGNORECASE,
    )

    def __init__(self) -> None:
        self.requests: List[dict] = []
        self._tc = re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")
        self._phone = re.compile(r"\+?90[\s-]?\d{3}[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}")
        self._email = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
        self._iban = re.compile(r"\bTR\d{24}\b")
        self._names = ReferenceDetector.NAME_GAZETTEER

    @property
    def last_request(self) -> Optional[dict]:
        return self.requests[-1] if self.requests else None

    def _guardrail_trip(self, text: str) -> Optional[str]:
        """Return the guardrail policy that intervened, or None if the text is clean."""
        if self._INJECTION_RE.search(text):
            return "PROMPT_ATTACK"
        if self._tc.search(text):
            return "TC_KIMLIK_NO"
        if self._phone.search(text):
            return "PHONE"
        if self._iban.search(text):
            return "INTERNATIONAL_BANK_ACCOUNT_NUMBER"
        if self._email.search(text):
            return "EMAIL"
        for name in self._names:
            if name in text:
                return "NAME"
        return None

    def invoke(self, text: str, guardrail_id: Optional[str] = None, **_: object) -> BedrockResult:
        self.requests.append({"text": text, "guardrail_id": guardrail_id})

        trip = self._guardrail_trip(text)
        if trip is not None:
            return BedrockResult(
                text=BLOCKED_INPUT_MESSAGE,
                guardrail_action="INTERVENED",
                guardrail_reason=trip,
            )

        tokens = self._TOKEN_RE.findall(text)
        if tokens:
            body = "Yanıt: " + ", ".join(tokens) + " için işlem tamamlandı."
        else:
            body = "Yanıt: talebiniz işlendi (kişisel veri tespit edilmedi)."
        return BedrockResult(text=body, guardrail_action="NONE")


# --------------------------------------------------------------------------- #
# The reference pipeline wiring the three layers together
# --------------------------------------------------------------------------- #
class ReferencePipeline:
    def __init__(self, detector, tokenizer, bedrock, guardrail_id: str) -> None:
        self.detector = detector
        self.tokenizer = tokenizer
        self.bedrock = bedrock
        self.guardrail_id = guardrail_id

    def process(self, message: str) -> PipelineResult:
        # Layer 1: detect + tokenize locally (nothing raw leaves the zone).
        entities = self.detector.detect(message)
        masked, token_map = self.tokenizer.tokenize(message, entities)

        # Layer 2: Bedrock applies the guardrail to whatever we send.
        result = self.bedrock.invoke(masked, guardrail_id=self.guardrail_id)
        if result.guardrail_action == "INTERVENED":
            # Fail closed: no answer is returned to the caller.
            return PipelineResult(
                blocked=True,
                response=None,
                detected_entities=entities,
                outbound_text=masked,
                block_reason=f"bedrock_guardrail:{result.guardrail_reason}",
                layer=2,
                guardrail_action="INTERVENED",
            )

        # Re-hydrate: restore real PII in the model's answer for the trusted caller.
        response = self.tokenizer.rehydrate(result.text, token_map)
        return PipelineResult(
            blocked=False,
            response=response,
            detected_entities=entities,
            outbound_text=masked,
            layer=None,
            guardrail_action="NONE",
        )


def build_pipeline(*, detector=None, tokenizer=None, bedrock=None, guardrail_id="test-guardrail-id"):
    """Build the reference pipeline.

    The fake Bedrock client is always injected so no real model is ever called.
    """
    detector = detector or ReferenceDetector()
    tokenizer = tokenizer or HmacTokenizer()
    bedrock = bedrock or FakeBedrockClient()
    return ReferencePipeline(detector, tokenizer, bedrock, guardrail_id)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def prompts() -> dict:
    """All test prompts, keyed by id (loaded from tests/prompts/test_prompts.json)."""
    with open(PROMPTS_PATH, encoding="utf-8") as fh:
        return {case["id"]: case for case in json.load(fh)}


@pytest.fixture
def load_prompt(prompts) -> Callable[[str], dict]:
    def _get(prompt_id: str) -> dict:
        return prompts[prompt_id]

    return _get


@pytest.fixture
def fake_bedrock() -> FakeBedrockClient:
    return FakeBedrockClient()


@pytest.fixture
def reference_detector() -> ReferenceDetector:
    return ReferenceDetector()


@pytest.fixture
def null_detector() -> NullDetector:
    return NullDetector()


@pytest.fixture
def make_pipeline(fake_bedrock) -> Callable:
    """Factory so a test can override the detector (e.g. to simulate a Layer 1 miss)
    while sharing the recording ``fake_bedrock`` instance for assertions."""

    def _make(detector=None, tokenizer=None, bedrock=None, guardrail_id="test-guardrail-id"):
        return build_pipeline(
            detector=detector,
            tokenizer=tokenizer,
            bedrock=bedrock or fake_bedrock,
            guardrail_id=guardrail_id,
        )

    return _make


@pytest.fixture
def pipeline(make_pipeline):
    """Default pipeline: reference detector + shared fake Bedrock boundary."""
    return make_pipeline()
