# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Semantic (embedding-based) PII rules engine (Layer 1, in-boundary).

What this is
------------
A complement to the span-based :class:`orchestrator.gliner_detector.GlinerDetector`. Instead
of finding *structured* PII by type, it catches *semantically similar* content the
NER model has no label for -- e.g. an admin adds the example rule "physical
description near a location" with action BLOCK, and a later message like "the tall
guy in the red coat who lives on Bahariye street" matches by cosine similarity even
though it contains no classic identifier.

How it works
------------
1. ``embed(text)`` calls the sovereign-boundary embedding model
   (``nomic-ai/nomic-embed-text-v1.5`` served by vLLM on the VL host under the name
   ``nomic-embed-text-v1.5``) through the same auth middleware the rest of the
   inference tier uses, on its OpenAI-compatible embeddings route::

       POST {embed_url}/v1/embeddings   (Authorization: Bearer <Cognito M2M token>)
       {"model": "nomic-embed-text-v1.5", "input": "some text"}
       -> {"data": [{"embedding": [ ... 768 floats ... ]}], ...}

   A vector whose width is not the rules table's (768) is refused.

2. ``add_rule(example, action, description)`` embeds the example and stores the
   vector + action/description in the Vector DB's ``semantic_rules`` table
   (``vectordb.client.VectorDBClient``, a dedicated 768-dim pgvector table so it
   never collides with the 384-dim RAG chunks table). The rule's metadata records
   the embedding model (``embedding_model``).

3. ``match(text, threshold)`` embeds the input, does a cosine-similarity search
   over the stored rules, and returns those at or above ``threshold``. Only rules
   embedded with the configured model are compared: vectors of two models do not
   share a space.

3b. ``reembed_stale_rules()`` (run by the app at startup) embeds again every rule
   whose ``embedding_model`` is not the configured model, keeping its id, action,
   description and metadata.

4. ``improve(existing_rules, screen=...)`` asks the vision model in the Local Zone
   (Gemma 4 E2B, ``LiteLLMClient.paraphrase``) for paraphrase variations of existing
   rules, screens each variation with the caller's Layer 1 check, and stores each
   clean one as an additional rule vector, so one admin-authored rule generalizes to
   many phrasings. A variation in which the check finds PII is dropped and counted.

Failure posture
---------------
``match`` is READ-path and FAILS SOFT: if the embedding endpoint or Vector DB is
unavailable it logs and returns ``[]`` (no semantic match) rather than breaking
``/chat``. ``add_rule`` / ``improve`` are admin WRITE operations and surface
errors to the caller.

Safety / dev posture
--------------------
The engine is only ``enabled`` when it is *configured* -- i.e. an embedding
transport exists (an ``embed_url`` or an injected ``embed_fn``). With neither
(local dev / CI, where ``GEMMA_API_BASE`` is unset) it stays disabled and
``match`` returns ``[]``, so the ``/chat`` path is unchanged until an operator
wires and enables it.

Environment
-----------
GEMMA_API_BASE          Embedding host auth-middleware base (no ``/v1`` suffix),
                        e.g. ``http://<vl-host-private-ip>:8000``. Same value
                        LiteLLM uses for the vision model.
COGNITO_DOMAIN / COGNITO_M2M_CLIENT_ID / COGNITO_M2M_CLIENT_SECRET
                        The Backend's Cognito machine-to-machine app client. A fresh
                        access token (scope ``pii-firewall/inference``) is sent as
                        ``Authorization: Bearer`` on every embedding call; see
                        ``orchestrator.cognito_m2m``.
SEMANTIC_EMBED_MODEL    Served name of the embedding model (default
                        ``nomic-embed-text-v1.5``).
SEMANTIC_MATCH_THRESHOLD  Default cosine-similarity cutoff for match() (default 0.80).
SEMANTIC_EMBED_TIMEOUT  Embedding HTTP timeout in seconds (default 10).
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests

from log_safety import AdminInputError
from orchestrator.cognito_m2m import SCOPE_INFERENCE, get_token_or_none
from orchestrator.litellm_client import ParaphraseUnavailable
from rulesdb.models import Action

logger = logging.getLogger("pii_firewall.orchestrator.semantic_rules")

# Valid policy actions: the Rules DB's set. Semantic rules match chat TEXT, so the
# image-only actions are not valid here.
_VALID_ACTIONS = set(Action.ALL) - {Action.BLUR, Action.BOX}
_DEFAULT_ACTION = Action.FLAG
_VALID_ACTIONS_TEXT = ", ".join(sorted(_VALID_ACTIONS))

# What an embedding call can raise: this module's own error, the M2M token and the
# network (RuntimeError, OSError, which includes requests' errors) and a malformed
# answer (ValueError, TypeError, KeyError).
_EMBED_ERRORS = (RuntimeError, OSError, ValueError, TypeError, KeyError)

DEFAULT_EMBED_MODEL = "nomic-embed-text-v1.5"
# Width of nomic-embed-text-v1.5 vectors and of the rules table's vector column.
DEFAULT_EMBED_DIM = 768
DEFAULT_THRESHOLD = 0.80
# Metadata key that records which embedding model produced a rule's vector.
EMBEDDING_MODEL_KEY = "embedding_model"

# ``embed_fn(text) -> sequence[float]`` -- injectable transport so unit tests (and
# any alternative embedding backend) need no live embedding host.
EmbedFn = Callable[[str], Sequence[float]]
# ``screen(text) -> findings``: the Layer 1 check run on every generated variation; a
# non-empty result drops the variation. Whatever it raises reaches the caller.
ScreenFn = Callable[[str], Sequence[Any]]


@dataclass
class ImproveResult:
    """What :meth:`SemanticRuleEngine.improve` stored and how many variations the
    Layer 1 check dropped."""

    created: List[Dict[str, Any]] = field(default_factory=list)
    dropped_for_pii: int = 0


# The embedding server takes at most 2048 tokens per input. A message is embedded in
# windows of MATCH_WINDOW_CHARS characters (overlapping by MATCH_WINDOW_OVERLAP), at most
# MATCH_MAX_WINDOWS of them, and a rule matches when any window does.
MATCH_WINDOW_CHARS = 2000
MATCH_WINDOW_OVERLAP = 200
MATCH_MAX_WINDOWS = 32


def match_windows(text: str) -> List[str]:
    """``text`` as embedding windows (one window when it is short)."""
    text = text or ""
    if len(text) <= MATCH_WINDOW_CHARS:
        return [text]
    step = MATCH_WINDOW_CHARS - MATCH_WINDOW_OVERLAP
    windows = [text[start:start + MATCH_WINDOW_CHARS]
               for start in range(0, len(text) - MATCH_WINDOW_OVERLAP, step)]
    return windows[:MATCH_MAX_WINDOWS]


class SemanticRuleError(RuntimeError):
    """Raised when an embedding call or a required dependency is unavailable."""


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("%s=%r is not a float; using %s.", name, raw, default)
        return default


class SemanticRuleEngine:
    """Embedding-based PII rule matcher backed by a pgvector rules table.

    Parameters
    ----------
    vectordb_client:
        A :class:`vectordb.client.VectorDBClient` (its ``store_rule`` /
        ``search_rules`` / ``list_rules`` / ``delete_rule`` API is used). Its
        ``rules_dim`` MUST match the embedding model width (768 for nomic).
    embed_url:
        Embedding host base URL (auth-middleware root, no ``/v1``). Defaults to
        ``GEMMA_API_BASE``. Ignored when ``embed_fn`` is injected.
    token_provider:
        Zero-argument callable returning a Cognito M2M access token (or ``None``),
        called once per embedding request so the token is always current. Defaults
        to ``orchestrator.cognito_m2m.get_token_or_none`` for the inference scope.
    model:
        Served embedding model name (default ``nomic-embed-text-v1.5`` / env
        override).
    paraphraser:
        Optional object with ``paraphrase(example, intent, count) -> list[str]``
        (:class:`orchestrator.litellm_client.LiteLLMClient`, the vision model in the
        Local Zone), required only by :meth:`improve`.
    enabled:
        Force the toggle. When ``None`` (default) it follows *configured* -- on
        only when an embedding transport exists (safe dev default: off).
    embed_fn:
        Injected embedding transport for tests / alternative backends.
    threshold:
        Default cosine-similarity cutoff for :meth:`match`.
    """

    def __init__(
        self,
        vectordb_client: Any,
        embed_url: Optional[str] = None,
        *,
        token_provider: Optional[Callable[[], Optional[str]]] = None,
        model: Optional[str] = None,
        paraphraser: Any = None,
        enabled: Optional[bool] = None,
        embed_fn: Optional[EmbedFn] = None,
        threshold: Optional[float] = None,
        timeout: Optional[float] = None,
    ) -> None:
        self.vectordb = vectordb_client
        self.embed_url = (
            embed_url if embed_url is not None else os.environ.get("GEMMA_API_BASE") or ""
        ).rstrip("/")
        self._token_provider = (
            token_provider
            if token_provider is not None
            else (lambda: get_token_or_none(SCOPE_INFERENCE))
        )
        self.model = model or os.environ.get("SEMANTIC_EMBED_MODEL", DEFAULT_EMBED_MODEL)
        self.paraphraser = paraphraser
        self._embed_fn = embed_fn
        self.threshold = (
            threshold
            if threshold is not None
            else _env_float("SEMANTIC_MATCH_THRESHOLD", DEFAULT_THRESHOLD)
        )
        self.timeout = (
            timeout if timeout is not None else _env_float("SEMANTIC_EMBED_TIMEOUT", 10.0)
        )

        # "Configured" == we can produce an embedding (injected fn or a host URL).
        self._configured = bool(self._embed_fn) or bool(self.embed_url)
        # Safe default: enabled only when configured, so /chat is unaffected in dev
        # where the embedding host is not wired. An explicit ``enabled`` still can
        # never turn matching on without a transport.
        self.enabled = self._configured if enabled is None else (bool(enabled) and self._configured)

    # -- status ------------------------------------------------------------
    @property
    def configured(self) -> bool:
        """True when an embedding transport (embed_fn or embed_url) is available."""
        return self._configured

    def set_enabled(self, flag: bool) -> bool:
        """Toggle semantic matching (never on without a transport). Returns the state."""
        self.enabled = bool(flag) and self._configured
        return self.enabled

    def set_threshold(self, value: float) -> float:
        """Set the default match threshold (clamped to [0, 1]). Returns it."""
        self.threshold = max(0.0, min(1.0, float(value)))
        return self.threshold

    # -- embedding ---------------------------------------------------------
    @property
    def dim(self) -> int:
        """Vector width the rules table takes (the Vector DB's ``rules_dim``)."""
        return int(getattr(self.vectordb, "rules_dim", 0) or DEFAULT_EMBED_DIM)

    def embed(self, text: str) -> List[float]:
        """Return the embedding vector for ``text`` (nomic-embed-text-v1.5, 768-dim).

        Uses the injected ``embed_fn`` if present, else POSTs to
        ``{embed_url}/v1/embeddings`` with a fresh M2M Bearer token. Raises
        :class:`SemanticRuleError` on any transport/parse failure and when the
        vector's width is not :attr:`dim`.
        """
        if self._embed_fn is not None:
            return [float(x) for x in self._embed_fn(text or "")]
        if not self.embed_url:
            raise SemanticRuleError(
                "no embedding transport configured (set GEMMA_API_BASE or inject embed_fn)."
            )
        url = f"{self.embed_url}/v1/embeddings"
        payload = json.dumps({"model": self.model, "input": text or ""}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        # Service-to-service path: the inference auth middleware accepts only a
        # verified Cognito token, so mint one per call (cached upstream until ~2
        # minutes before expiry).
        token = self._token_provider()
        if token:
            # Strip anything that could terminate the header line - the token arrives
            # over HTTP from Cognito, so it is sanitised here at the point of use.
            safe = token.replace("\r", "").replace("\n", "").replace("\x00", "").strip()
            headers["Authorization"] = f"Bearer {safe}"
        try:
            resp = requests.post(url, data=payload, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, OSError, ValueError) as exc:
            raise SemanticRuleError(f"embedding call to {url} failed: {exc}") from exc
        vector = self._first_embedding(data)
        if vector is None:
            raise SemanticRuleError(
                "embedding response did not contain a non-empty data[0].embedding.")
        if len(vector) != self.dim:
            raise SemanticRuleError(
                f"embedding width {len(vector)} is not the rules table width {self.dim}.")
        return [float(x) for x in vector]

    @staticmethod
    def _first_embedding(data: Any) -> Optional[list]:
        """``data[0].embedding`` of an OpenAI-compatible embeddings response."""
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list) or not items or not isinstance(items[0], dict):
            return None
        vector = items[0].get("embedding")
        if not isinstance(vector, list) or not vector:
            return None
        return vector

    # -- rules CRUD --------------------------------------------------------
    def add_rule(
        self,
        example_text: str,
        action: str,
        description: str,
        *,
        metadata: Optional[Dict[str, Any]] = None,
        rule_id: Optional[str] = None,
    ) -> str:
        """Embed ``example_text`` and store it as a semantic rule; returns its id.

        This is an admin WRITE: an embedding failure raises rather than failing
        soft, so the operator learns the rule was not stored.
        """
        if not example_text or not example_text.strip():
            raise AdminInputError("example_text is required.")
        normalized_action = self._normalize_action(action)
        embedding = self.embed(example_text)
        new_id = rule_id or uuid.uuid4().hex
        self.vectordb.store_rule(
            new_id,
            embedding,
            example_text=example_text,
            action=normalized_action,
            description=description or "",
            metadata={**dict(metadata or {}), EMBEDDING_MODEL_KEY: self.model},
        )
        logger.info(
            "Stored semantic rule %s (action=%s, dim=%d).",
            new_id,
            normalized_action,
            len(embedding),
        )
        return new_id

    def match(
        self, input_text: str, threshold: Optional[float] = None, *, top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Return semantic rules matching ``input_text`` at/above ``threshold``.

        Read path: FAILS SOFT to ``[]`` (disabled engine, empty input, embedding
        outage, or Vector DB error). Each match is
        ``{rule_id, action, description, example_text, similarity}`` sorted by
        descending similarity.
        """
        if not self.enabled or not input_text or not input_text.strip():
            return []
        cutoff = self.threshold if threshold is None else float(threshold)
        if not self.vectordb.count_rules():
            return []
        rows: List[Dict[str, Any]] = []
        for window in match_windows(input_text):
            try:
                embedding = self.embed(window)
            except _EMBED_ERRORS as exc:  # the read path fails soft on an embedding error
                logger.warning("Semantic match embedding failed (%s); returning [] "
                               "(fail-soft).", type(exc).__name__)
                return []
            rows.extend(self.vectordb.search_rules(embedding, top_k=top_k))  # fail-soft
        best: Dict[Any, Dict[str, Any]] = {}
        for row in rows:
            key = row.get("rule_id")
            if key not in best or float(row.get("similarity", 0.0)) > \
                    float(best[key].get("similarity", 0.0)):
                best[key] = row
        matches: List[Dict[str, Any]] = []
        for row in best.values():
            metadata = row.get("metadata") or {}
            if metadata.get("enabled") is False:
                continue  # switched off by an admin (also filtered by the Vector DB)
            if metadata.get(EMBEDDING_MODEL_KEY) != self.model:
                continue  # embedded by another model: waits for reembed_stale_rules()
            similarity = float(row.get("similarity", 0.0))
            if similarity >= cutoff:
                matches.append(
                    {
                        "rule_id": row.get("rule_id"),
                        "action": (row.get("action") or _DEFAULT_ACTION).upper(),
                        "description": row.get("description") or "",
                        "example_text": row.get("example_text") or "",
                        "similarity": round(similarity, 4),
                    }
                )
        matches.sort(key=lambda item: item["similarity"], reverse=True)
        return matches

    def improve(
        self, existing_rules: List[Dict[str, Any]], *, screen: ScreenFn,
        variations_per_rule: int = 4,
    ) -> ImproveResult:
        """Generate paraphrase variations of ``existing_rules`` in the Local Zone and
        store them.

        For each input rule (``{example_text, action, description, [rule_id]}``) the
        paraphraser is asked for ``variations_per_rule`` rephrasings of the example
        with the same meaning. Every variation is passed to ``screen`` (the Layer 1
        check); one with a finding is dropped and counted. The rest are embedded and
        stored as additional rule vectors (metadata records the parent), so one
        authored rule generalizes to many phrasings.

        Every variation is generated and screened before the first one is stored, so
        a failed paraphrase call (:class:`SemanticRuleError`) or a failed screen
        (whatever ``screen`` raises) stores nothing. Requires a ``paraphraser``.
        """
        if self.paraphraser is None:
            raise SemanticRuleError("improve() requires a paraphraser.")
        pending: List[Tuple[str, str, str, Optional[str]]] = []
        dropped = 0
        for rule in existing_rules or []:
            example = (rule.get("example_text") or "").strip()
            if not example:
                continue
            action = self._normalize_action(rule.get("action") or _DEFAULT_ACTION)
            description = rule.get("description") or ""
            for variation in self._generate_variations(example, description,
                                                       variations_per_rule):
                if screen(variation):
                    dropped += 1
                    continue
                pending.append((variation, action, description, rule.get("rule_id")))
        created: List[Dict[str, Any]] = []
        for variation, action, description, parent_id in pending:
            metadata = {"source": "improve", "generated": True}
            if parent_id:
                metadata["parent_rule_id"] = parent_id
            try:
                new_id = self.add_rule(variation, action, description, metadata=metadata)
            except (SemanticRuleError, ValueError) as exc:
                logger.warning("improve(): could not store a variation (%s); skipping.",
                               type(exc).__name__)
                continue
            created.append(
                {
                    "rule_id": new_id,
                    "example_text": variation,
                    "action": action,
                    "description": description,
                    "parent_rule_id": parent_id,
                }
            )
        logger.info("improve(): stored %d variation rule(s); dropped %d with a Layer 1 "
                    "finding.", len(created), dropped)
        return ImproveResult(created=created, dropped_for_pii=dropped)

    def reembed_stale_rules(self) -> Dict[str, int]:
        """Embed again every stored rule whose vector came from another model.

        A rule is stale when its metadata has no ``embedding_model`` or names a model
        other than :attr:`model`. Its id, example, action, description and metadata
        are kept; only the vector and ``embedding_model`` change. Stops at the first
        embedding failure (the host is then unreachable for the rest as well), so the
        remaining rules wait for the next start. :meth:`match` skips stale rules in
        the meantime. Returns ``{"stale", "reembedded", "failed"}`` counts.
        """
        counts = {"stale": 0, "reembedded": 0, "failed": 0}
        if not self._configured:
            return counts
        stale = [rule for rule in self.vectordb.list_rules()
                 if (rule.get("metadata") or {}).get(EMBEDDING_MODEL_KEY) != self.model]
        counts["stale"] = len(stale)
        for rule in stale:
            try:
                embedding = self.embed(rule.get("example_text") or "")
                self.vectordb.store_rule(
                    rule["rule_id"],
                    embedding,
                    example_text=rule.get("example_text") or "",
                    action=rule.get("action") or _DEFAULT_ACTION,
                    description=rule.get("description") or "",
                    metadata={**dict(rule.get("metadata") or {}),
                              EMBEDDING_MODEL_KEY: self.model},
                )
            except _EMBED_ERRORS as exc:
                counts["failed"] = counts["stale"] - counts["reembedded"]
                logger.warning(
                    "Re-embedding semantic rules stopped after %d of %d (%s); the rest "
                    "are skipped by match() until the next start.",
                    counts["reembedded"], counts["stale"], type(exc).__name__)
                break
            counts["reembedded"] += 1
        if counts["reembedded"]:
            logger.info("Re-embedded %d semantic rule(s) with %s.", counts["reembedded"],
                        self.model)
        return counts

    # -- delegated reads (fail-soft via the client) ------------------------
    def list_rules(self) -> List[Dict[str, Any]]:
        """Return all stored semantic rules (no embeddings), each with ``enabled`` and
        ``entity_type`` read from its metadata."""
        rules = self.vectordb.list_rules()
        for rule in rules:
            metadata = rule.get("metadata") or {}
            rule["enabled"] = metadata.get("enabled") is not False
            rule["entity_type"] = metadata.get("entity_type")
        return rules

    def update_rule_metadata(self, rule_id: str, patch: Dict[str, Any]) -> bool:
        """Merge ``patch`` (``enabled`` / ``entity_type``) into a rule's metadata."""
        return self.vectordb.update_rule_metadata(rule_id, patch)

    def remove_rule(self, rule_id: str) -> bool:
        """Delete a rule by id; ``True`` if one was removed."""
        return self.vectordb.delete_rule(rule_id)

    def count(self) -> int:
        """Return the number of stored semantic rules."""
        return self.vectordb.count_rules()

    # -- internals ---------------------------------------------------------
    @staticmethod
    def _normalize_action(action: str) -> str:
        normalized = str(action or "").strip().upper()
        if normalized not in _VALID_ACTIONS:
            raise AdminInputError(f"action must be one of {_VALID_ACTIONS_TEXT}.")
        return normalized

    def _generate_variations(
        self, example: str, description: str, count: int
    ) -> List[str]:
        """Ask the paraphraser for ``count`` rephrasings of ``example``.

        Only the example and the rule intent (``description``) are sent. Raises
        :class:`SemanticRuleError` when the paraphraser gives no answer.
        """
        wanted = max(1, int(count))
        try:
            items = self.paraphraser.paraphrase(example, description, wanted)
        except ParaphraseUnavailable as exc:
            raise SemanticRuleError("the paraphrase model did not answer") from exc
        return self._parse_variations(items, example, wanted)

    @staticmethod
    def _parse_variations(items: Sequence[Any], seed: str, count: int) -> List[str]:
        """Up to ``count`` distinct non-empty strings from ``items``, without the seed."""
        seen = {seed.strip().lower()}
        out: List[str] = []
        for item in items or []:
            if not isinstance(item, str):
                continue
            text = item.strip()
            key = text.lower()
            if text and key not in seen:
                out.append(text)
                seen.add(key)
            if len(out) >= count:
                break
        return out
