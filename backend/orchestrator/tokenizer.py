# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""HMAC-based deterministic PII tokenization and re-hydration (Layer 1).

The tokenizer replaces detected PII spans with opaque, deterministic tokens of
the form ``<PII:TYPE:HASH>`` before any payload leaves the sovereign boundary,
and re-hydrates (detokenizes) trusted model output for the authorized recipient.

Determinism
-----------
A token is ``HMAC-SHA256(secret, TYPE || value)`` truncated to ``token_length``
hex chars (64 by default), with every run of more than :data:`MAX_DIGIT_RUN` digits
broken by a letter. The same (type, value) under the same secret therefore always
maps to the same token, so repeated mentions collapse to one stable placeholder.

Why 64 characters and no long digit run
---------------------------------------
Bedrock Guardrails read the hash of a token as personal data often enough to block
a clean document. Across the sample documents, with 12 to 20 random keys each, a
16-character hash was flagged in 49 of 156 trials (as EMAIL, USERNAME, PHONE,
PASSWORD or MAC_ADDRESS), a 64-character hash in 2 of 260, both times a run of 13
digits read as a card number, and a 64-character hash without a run of four or more
digits in 0 of 260. Hyphen-grouped hashes were flagged more often, not less.

Re-hydration store
-------------------
HMAC is one-way, so the original value cannot be derived from the token. The
durable, session-scoped ``token -> original`` map lives in HashiCorp Vault
(``orchestrator/token_vault.py``); the orchestrator reverses tokens with
:meth:`PIITokenizer.detokenize_with` and a map read from there. The in-process
dict below only backs :meth:`detokenize` and the collision check.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from orchestrator.entity_policy import normalize_type

# Wire format: <PII:TYPE:HASH>  e.g. <PII:EMAIL:a1b2c3d4e5f6a7b8> (8-64 hex chars;
# minted at :data:`DEFAULT_TOKEN_LENGTH`).
# TYPE may contain A-Z, 0-9 and underscores (e.g. CREDIT_DEBIT_CARD_NUMBER),
# so a colon (never present in TYPE or the hex hash) delimits the fields.
_TOKEN_RE = re.compile(r"<PII:([A-Z0-9_]+):([0-9a-f]{8,64})>")
# Public alias: the token store (orchestrator/token_vault.py) validates and parses
# tokens with the same pattern the tokenizer mints them with.
TOKEN_RE = _TOKEN_RE
DEFAULT_TOKEN_LENGTH = 64
# Longest run of digits a hash may contain: a longer run reads as a card or phone
# number to the guardrail.
MAX_DIGIT_RUN = 3
_HEX_LETTERS = "abcdef"


def find_tokens(*texts: Optional[str]) -> List[str]:
    """Every distinct ``<PII:TYPE:HASH>`` token in ``texts``, in first-seen order."""
    seen: dict = {}
    for text in texts:
        for match in _TOKEN_RE.finditer(text or ""):
            seen.setdefault(match.group(0), None)
    return list(seen)

# Non-printable unit separator between type and value in the HMAC message so that
# ("AB", "C") and ("A", "BC") cannot produce the same digest input.
_FIELD_SEP = "\x1f"


@lru_cache(maxsize=2048)
def boundary_pattern(value: str) -> "re.Pattern[str]":
    """Compile a regex that matches ``value`` but not inside a larger word.

    A ``\\w`` boundary lookaround is added only to an end that is alphanumeric or
    underscore. So an alpha value like ``"Ali"`` will not match inside ``"Alice"``,
    while punctuation-bounded values (emails, ``+90`` phone numbers) still match
    wherever they occur. Used to find *every* occurrence of a detected value so
    repeated PII cannot slip through a single-offset detection.
    """
    escaped = re.escape(value)
    prefix = r"(?<!\w)" if (value[:1].isalnum() or value[:1] == "_") else ""
    suffix = r"(?!\w)" if (value[-1:].isalnum() or value[-1:] == "_") else ""
    return re.compile(prefix + escaped + suffix)


def break_digit_runs(digest: str, limit: int = MAX_DIGIT_RUN) -> str:
    """``digest`` with each digit that would extend a run past ``limit`` replaced by
    a letter ``a``-``f`` chosen by that digit. Deterministic; the result is still
    lowercase hex."""
    out, run = [], 0
    for char in digest:
        if char.isdigit():
            run += 1
            if run > limit:
                char, run = _HEX_LETTERS[int(char) % len(_HEX_LETTERS)], 0
        else:
            run = 0
        out.append(char)
    return "".join(out)


@dataclass(frozen=True)
class Entity:
    """A detected PII span within a source string."""

    type: str
    text: str
    start: int
    end: int


# An entity may be supplied as an :class:`Entity` or a plain dict with at least a
# ``type`` and ``text``/``value`` (``start``/``end`` optional).
EntityLike = Union[Entity, dict]


class PIITokenizer:
    """Deterministic, reversible PII tokenizer.

    Parameters
    ----------
    secret_key:
        HMAC key. If ``None``, the ``HMAC_SECRET`` environment variable is used.
        Raises ``ValueError`` if neither is provided.
    token_length:
        Number of hex characters of the HMAC digest to keep (8-64, default 64; see
        "Why 64 characters" above). Collisions between distinct values are
        negligible at any length used here and are detected in :meth:`token_for`.
    """

    def __init__(
        self,
        secret_key: Optional[Union[str, bytes]] = None,
        token_length: int = DEFAULT_TOKEN_LENGTH,
    ) -> None:
        secret = secret_key if secret_key is not None else os.environ.get("HMAC_SECRET")
        if not secret:
            raise ValueError(
                "HMAC secret is required: pass secret_key or set the HMAC_SECRET env var."
            )
        if not (8 <= token_length <= 64):
            raise ValueError("token_length must be between 8 and 64 hex characters.")

        self._secret: bytes = secret.encode("utf-8") if isinstance(secret, str) else secret
        self._token_length = token_length
        # token string -> original value. In-process stand-in for the Vault token map.
        self._reverse: dict[str, str] = {}
        self._lock = threading.Lock()

    # -- public API --------------------------------------------------------

    def tokenize(self, text: str, entities: Sequence[EntityLike]) -> str:
        """Replace every occurrence of each detected PII value in ``text``.

        Entities with explicit ``start``/``end`` offsets pin authoritative
        positions; then every detected value is additionally swept (word-boundary
        aware) so repeated PII cannot slip through a single-offset detection.
        Replacements are applied right-to-left so earlier offsets stay valid.
        """
        if not text or not entities:
            return text

        spans = self._resolve_spans(text, entities)
        out = text
        for start, end, etype, value in sorted(spans, key=lambda s: s[0], reverse=True):
            token = self.token_for(etype, value)
            out = out[:start] + token + out[end:]
        return out

    def detokenize(self, text: str) -> str:
        """Replace known ``<PII:TYPE:HASH>`` tokens with their original values.

        Unknown tokens (e.g. from a prior process before the Vault swap) are left
        untouched so nothing is silently corrupted.
        """
        if not text:
            return text

        def _replace(match: "re.Match[str]") -> str:
            token = match.group(0)
            with self._lock:
                return self._reverse.get(token, token)

        return _TOKEN_RE.sub(_replace, text)

    def detokenize_with(self, text: str, mapping: Mapping[str, str]) -> str:
        """Detokenize using an EXTERNAL ``token -> original`` map (session-scoped).

        Identical to :meth:`detokenize` but reverses tokens from the supplied
        ``mapping`` instead of this tokenizer's in-process store. This is what the
        orchestrator uses so re-hydration is (a) durable -- it survives a restart
        because the map is read from the session's token map in HashiCorp Vault -- and
        (b) session-scoped -- only tokens minted in THIS conversation are reversed,
        so a token can never be re-hydrated with another session's value. Unknown
        tokens are left untouched.
        """
        if not text or not mapping:
            return text

        def _replace(match: "re.Match[str]") -> str:
            token = match.group(0)
            return mapping.get(token, token)

        return _TOKEN_RE.sub(_replace, text)

    def tokenize_capturing(
        self, text: str, entities: Sequence[EntityLike]
    ) -> Tuple[str, List[Tuple[str, str, str]]]:
        """Tokenize EVERY detected span and also RETURN the mappings it minted.

        Like :meth:`tokenize`, but returns ``(tokenized_text, [(token, TYPE,
        value), ...])`` so a caller can persist the token -> original mappings to a
        session-scoped vault for durable, cross-turn de-hydration. Every detected
        value is tokenized regardless of any per-type policy, so the returned text
        is fully PII-free -- suitable for safely storing a message whose PII was
        (for example) BLOCK-configured and therefore never got a policy token.
        """
        if not text or not entities:
            return text, []
        spans = self._resolve_spans(text, entities)
        out = text
        mappings: List[Tuple[str, str, str]] = []
        for start, end, etype, value in sorted(spans, key=lambda s: s[0], reverse=True):
            token = self.token_for(etype, value)
            out = out[:start] + token + out[end:]
            mappings.append((token, self._normalize_type(etype), value))
        return out, mappings

    def resolve_spans(
        self, text: str, entities: Sequence[EntityLike]
    ) -> List[Tuple[int, int, str, str]]:
        """Return non-overlapping ``(start, end, type, value)`` spans to transform.

        Exposes the same span resolution :meth:`tokenize` uses -- authoritative
        offsets first, then a word-boundary-aware sweep for every repeated value
        -- so a caller can apply a DIFFERENT action per span (e.g. tokenize some,
        mask others) in a single right-to-left pass while keeping the guarantee
        that every occurrence of a detected value is covered. Returns an empty
        list when there is nothing to do.
        """
        if not text or not entities:
            return []
        return self._resolve_spans(text, entities)

    def token_for(self, entity_type: str, value: str) -> str:
        """Return (and register) the deterministic token for ``value``."""
        etype = self._normalize_type(entity_type)
        token = f"<PII:{etype}:{self._digest(etype, value)}>"
        with self._lock:
            existing = self._reverse.get(token)
            if existing is not None and existing != value:
                # Truncated-hash collision between two distinct values. Negligible at
                # the default length, but fail loudly rather than corrupt data.
                raise RuntimeError(
                    "Token collision detected; increase PIITokenizer.token_length."
                )
            self._reverse[token] = value
        return token

    # -- prototype helpers -------------------------------------------------

    def mapping_size(self) -> int:
        """Number of registered token mappings (observability aid)."""
        with self._lock:
            return len(self._reverse)

    def clear(self) -> None:
        """Drop all mappings (tests and dev mode; the Vault token map has its own lifecycle)."""
        with self._lock:
            self._reverse.clear()

    # -- internals ---------------------------------------------------------

    def _digest(self, entity_type: str, value: str) -> str:
        message = f"{entity_type}{_FIELD_SEP}{value}".encode("utf-8")
        digest = hmac.new(self._secret, message, hashlib.sha256).hexdigest()
        return break_digit_runs(digest[: self._token_length])

    @staticmethod
    def _normalize_type(entity_type: Optional[str]) -> str:
        """The type a token is minted under: the CANONICAL entry
        (``entity_policy.normalize_type``), so ``CREDIT_DEBIT_CARD_NUMBER`` and a lone
        "first name" mint ``<PII:CREDIT_CARD:...>`` and ``<PII:NAME:...>``. Tokens
        minted under a raw label still re-hydrate: detokenization looks the whole
        token up in its mapping and accepts any TYPE."""
        if not (entity_type or "").strip():
            return "PII"
        normalized = re.sub(r"[^A-Za-z0-9_]", "_", normalize_type(entity_type)).upper()
        return normalized or "PII"

    def _resolve_spans(
        self, text: str, entities: Sequence[EntityLike]
    ) -> List[Tuple[int, int, str, str]]:
        spans: List[Tuple[int, int, str, str]] = []
        used: List[Tuple[int, int]] = []

        explicit: List[Tuple[int, int, str, str]] = []
        value_types: dict = {}  # value -> type (first occurrence wins)
        for entity in entities:
            etype, value, start, end = self._unpack(entity)
            if not value:
                continue
            value_types.setdefault(value, etype)
            if start is not None and end is not None and 0 <= start < end <= len(text):
                explicit.append((start, end, etype, value))

        # 1) Honor authoritative, explicit offsets first.
        for start, end, etype, value in sorted(explicit, key=lambda s: s[0]):
            if all(end <= us or start >= ue for us, ue in used):
                spans.append((start, end, etype, value))
                used.append((start, end))

        # 2) Sweep every detected value for remaining (non-overlapping)
        #    occurrences, longest first, so repeated PII fails closed.
        for value in sorted(value_types, key=len, reverse=True):
            etype = value_types[value]
            for match in boundary_pattern(value).finditer(text):
                s, e = match.start(), match.end()
                if all(e <= us or s >= ue for us, ue in used):
                    spans.append((s, e, etype, value))
                    used.append((s, e))

        return self._dedupe_overlaps(spans)

    @staticmethod
    def _unpack(entity: EntityLike) -> Tuple[str, str, Optional[int], Optional[int]]:
        if isinstance(entity, Entity):
            return entity.type, entity.text, entity.start, entity.end
        if isinstance(entity, dict):
            return (
                entity.get("type", "PII"),
                entity.get("text", entity.get("value", "")),
                entity.get("start"),
                entity.get("end"),
            )
        raise TypeError(f"Unsupported entity type: {type(entity)!r}")

    @staticmethod
    def _dedupe_overlaps(
        spans: Iterable[Tuple[int, int, str, str]]
    ) -> List[Tuple[int, int, str, str]]:
        # Prefer earliest start, then the longest span, then drop anything that
        # overlaps an already-accepted span.
        ordered = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
        result: List[Tuple[int, int, str, str]] = []
        last_end = -1
        for span in ordered:
            if span[0] >= last_end:
                result.append(span)
                last_end = span[1]
        return result
