# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Text embeddings for the RAG Vector DB (Layer 1, sovereign boundary).

What this produces
------------------
Dense vector embeddings of **already-tokenized (PII-free)** text so the Vector DB
can do semantic retrieval without any raw PII ever being embedded or stored. The
orchestrator tokenizes text (``orchestrator/tokenizer.py``) BEFORE it is chunked
and embedded here, so every vector represents ``<PII:TYPE:HASH>``-masked content.

Model choice
------------
Default: ``sentence-transformers/all-MiniLM-L6-v2`` -- small, fast, CPU-friendly,
and the model called out in the design. It emits **384-dim** vectors (NOT 768;
384 is this model's native width). The GLiNER detector's mDeBERTa-v3-base backbone
is 768-dim; to reuse it (or any other model) set ``EMBEDDING_MODEL`` or inject an
``encode_fn`` -- the embedding width then follows the chosen model and the Vector
DB column dimension follows :func:`default_dim` (see ``vectordb/client.py``).

IMPORTANT: pgvector sets a column's dimension at ``CREATE TABLE`` time, so the
embedding model and the Vector DB schema dimension MUST agree. Changing the model
to one with a different width requires recreating (or migrating) the vector table.

Fallback (dev / CI)
-------------------
``sentence-transformers`` pulls in torch and is heavy. It is imported lazily and,
if unavailable (or if a model fails to load), a deterministic hashing embedder is
used instead. That fallback is **not semantic** -- it exists only so the module
imports, unit tests run, and the pipeline is exercisable without the ML stack. A
loud warning is logged when it engages; production installs sentence-transformers.

Environment
-----------
EMBEDDING_MODEL   sentence-transformers model id (default all-MiniLM-L6-v2).
EMBEDDING_DIM     Override the vector width. Normally derived from the model; set
                  this only when injecting a custom ``encode_fn`` whose width is
                  not otherwise known.
EMBEDDING_NORMALIZE  "1"/"true" (default) to L2-normalize vectors so a cosine
                  distance search behaves well; "0" to disable.

Contract
--------
``embed_text(text) -> list[float]`` returns one vector.
``embed_texts(texts) -> list[list[float]]`` returns one vector per input.
Both always return Python floats (never numpy) so results bind cleanly to psycopg.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import threading
from typing import Callable, List, Optional, Sequence

logger = logging.getLogger("pii_firewall.vectordb.embeddings")

# What sentence-transformers / torch can raise when loading or running a model: a
# download or file error (OSError, which includes huggingface_hub's HTTP errors), a
# bad configuration or input (ValueError, TypeError, KeyError) and a runtime failure
# (RuntimeError).
_MODEL_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError)

# Small map of known sentence-transformers output widths so the Vector DB schema
# dimension can be resolved WITHOUT importing torch just to read it. Anything not
# listed is discovered from the loaded model via get_sentence_embedding_dimension.
_KNOWN_MODEL_DIMS = {
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "sentence-transformers/all-MiniLM-L12-v2": 384,
    # Multilingual options (better for Turkish content than the English MiniLM):
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 384,
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": 768,
    "sentence-transformers/all-mpnet-base-v2": 768,
    # mDeBERTa-v3-base (the GLiNER backbone) hidden size, if wired via encode_fn.
    "microsoft/mdeberta-v3-base": 768,
}

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_FALLBACK_DIM = 384  # matches the default model, so schema stays valid in dev.

# ``encode_fn(list[str]) -> list[list[float]]`` -- injectable transport so tests
# (and a future "call the GLiNER host's mDeBERTa backbone" wiring) need no torch.
EncodeFn = Callable[[Sequence[str]], Sequence[Sequence[float]]]


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _resolve_configured_dim(model_name: str) -> Optional[int]:
    """Best-effort dimension from env or the known-widths map (no model load)."""
    env_dim = os.environ.get("EMBEDDING_DIM")
    if env_dim:
        try:
            value = int(env_dim)
            if value > 0:
                return value
        except ValueError:
            logger.warning("EMBEDDING_DIM=%r is not a positive int; ignoring.", env_dim)
    return _KNOWN_MODEL_DIMS.get(model_name)


def default_dim() -> int:
    """Vector width the Vector DB schema should use for the configured model.

    Resolved without importing torch: ``EMBEDDING_DIM`` if set, else the known
    width of ``EMBEDDING_MODEL``, else the fallback (384, the default model's
    width). ``vectordb/client.py`` calls this to size the ``vector(N)`` column.
    """
    model_name = os.environ.get("EMBEDDING_MODEL", DEFAULT_MODEL)
    return _resolve_configured_dim(model_name) or _FALLBACK_DIM


# --------------------------------------------------------------------------
# Chunking (RAG storage helper)
# --------------------------------------------------------------------------
def chunk_text(
    text: str, *, max_chars: int = 1000, overlap: int = 150
) -> List[str]:
    """Split ``text`` into overlapping, word-aware chunks for embedding.

    Whitespace is collapsed and whole words are greedily packed up to roughly
    ``max_chars`` characters; consecutive chunks overlap by the trailing words
    that fit within ``overlap`` characters, so context that straddles a boundary
    stays retrievable. Chunks never begin or end mid-token (a single word longer
    than ``max_chars`` is emitted alone). The caller is responsible for passing
    TOKENIZED (PII-free) text.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be in the range [0, max_chars).")

    normalized = " ".join((text or "").split())  # collapse all whitespace runs
    if not normalized:
        return []
    if len(normalized) <= max_chars:
        return [normalized]

    words = normalized.split(" ")
    chunks: List[str] = []
    count = len(words)
    index = 0
    while index < count:
        # Greedily pack whole words until the next one would exceed max_chars.
        current: List[str] = []
        current_len = 0
        cursor = index
        while cursor < count:
            addition = len(words[cursor]) + (1 if current else 0)
            if current and current_len + addition > max_chars:
                break
            current.append(words[cursor])
            current_len += addition
            cursor += 1
        if not current:  # a single word wider than max_chars -> emit it alone
            current = [words[index]]
            cursor = index + 1

        chunks.append(" ".join(current))
        if cursor >= count:
            break

        # Re-seed the next chunk with the trailing words that fit in `overlap`.
        overlap_words = 0
        overlap_len = 0
        back = len(current) - 1
        while back >= 0:
            addition = len(current[back]) + (1 if overlap_words else 0)
            if overlap_len + addition > overlap:
                break
            overlap_len += addition
            overlap_words += 1
            back -= 1

        next_index = cursor - overlap_words
        if next_index <= index:  # guarantee forward progress
            next_index = index + 1
        index = next_index
    return chunks


# --------------------------------------------------------------------------
# Deterministic, non-semantic fallback (dev / CI only)
# --------------------------------------------------------------------------
def _hash_embed(text: str, dim: int) -> List[float]:
    """Stable hashing bag-of-words vector, L2-normalized.

    Deterministic across processes (uses hashlib, not Python's salted ``hash``),
    so identical text always maps to the same vector and overlapping text yields
    non-trivial cosine similarity -- enough to exercise retrieval logic in tests.
    """
    vec = [0.0] * dim
    tokens = re.findall(r"\w+", text.lower()) if text else []
    if not tokens:
        tokens = ["\x00"]  # keep a stable, non-zero vector for empty/symbol text
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) else -1.0
        vec[index] += sign
    norm = math.sqrt(sum(value * value for value in vec))
    if norm > 0.0:
        vec = [value / norm for value in vec]
    return vec


# --------------------------------------------------------------------------
# Embedder
# --------------------------------------------------------------------------
class Embedder:
    """Produces embeddings via sentence-transformers, an injected ``encode_fn``,
    or a deterministic hashing fallback.

    Parameters
    ----------
    model_name:
        sentence-transformers model id. Defaults to ``EMBEDDING_MODEL`` or
        :data:`DEFAULT_MODEL`.
    dim:
        Force the vector width. Normally derived from the model / env; required
        only for a custom ``encode_fn`` whose width is otherwise unknown.
    encode_fn:
        Injected ``list[str] -> list[list[float]]`` transport. When provided, no
        model is loaded (used by tests and to reuse a remote backbone).
    normalize:
        L2-normalize output vectors (default from ``EMBEDDING_NORMALIZE``, True).
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        *,
        dim: Optional[int] = None,
        encode_fn: Optional[EncodeFn] = None,
        normalize: Optional[bool] = None,
    ) -> None:
        self.model_name = model_name or os.environ.get("EMBEDDING_MODEL", DEFAULT_MODEL)
        self.normalize = _env_flag("EMBEDDING_NORMALIZE", True) if normalize is None else normalize
        self._encode_fn = encode_fn
        self._model = None  # lazily loaded SentenceTransformer (if used)
        self._using_fallback = False
        self._lock = threading.Lock()
        # Provisional dimension; finalized once a backend (model/encode_fn) runs.
        self._dim = dim or _resolve_configured_dim(self.model_name) or _FALLBACK_DIM

    # -- public API --------------------------------------------------------
    @property
    def dim(self) -> int:
        """Vector width. Accurate after the first embedding call for injected/
        loaded backends; before that it is the env/known-map/fallback estimate."""
        return self._dim

    @property
    def using_fallback(self) -> bool:
        """True once the non-semantic hashing fallback has been engaged."""
        return self._using_fallback

    def embed_text(self, text: str) -> List[float]:
        """Return a single embedding vector for ``text``."""
        return self.embed_texts([text or ""])[0]

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """Return one embedding vector per input string."""
        items = [t if isinstance(t, str) else str(t) for t in texts]
        if not items:
            return []

        if self._encode_fn is not None:
            vectors = self._as_float_matrix(self._encode_fn(items))
            self._finalize_dim(vectors)
            return vectors

        model = self._ensure_model()
        if model is not None:
            try:
                raw = model.encode(
                    items,
                    normalize_embeddings=self.normalize,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                vectors = [[float(x) for x in row] for row in raw]
                self._finalize_dim(vectors)
                return vectors
            except _MODEL_ERRORS as exc:  # degrade to the deterministic path
                logger.error(
                    "sentence-transformers encode failed; using hashing fallback (%s).",
                    type(exc).__name__
                )
                self._engage_fallback()

        return [_hash_embed(text, self._dim) for text in items]

    # -- internals ---------------------------------------------------------
    def _ensure_model(self):
        if self._using_fallback:
            return None
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            if self._using_fallback:
                return None
            try:
                from sentence_transformers import SentenceTransformer  # heavy: torch
            except (ImportError, OSError):  # missing, or a native library that fails to load
                logger.warning(
                    "sentence-transformers is unavailable; embeddings will use a "
                    "NON-SEMANTIC hashing fallback (dev/CI only). Install "
                    "sentence-transformers for real embeddings."
                )
                self._engage_fallback()
                return None
            try:
                logger.info("Loading embedding model %s ...", self.model_name)
                self._model = SentenceTransformer(self.model_name)
                loaded_dim = self._model.get_sentence_embedding_dimension()
                if loaded_dim:
                    self._dim = int(loaded_dim)
                logger.info(
                    "Embedding model %s loaded (dim=%d).", self.model_name, self._dim
                )
                return self._model
            except _MODEL_ERRORS as exc:  # model download/load failure
                logger.error(
                    "Failed to load embedding model %s; using hashing fallback (%s).",
                    self.model_name, type(exc).__name__,
                )
                self._engage_fallback()
                return None

    def _engage_fallback(self) -> None:
        self._using_fallback = True
        self._model = None

    def _finalize_dim(self, vectors: List[List[float]]) -> None:
        if vectors and vectors[0]:
            self._dim = len(vectors[0])

    @staticmethod
    def _as_float_matrix(rows: Sequence[Sequence[float]]) -> List[List[float]]:
        return [[float(x) for x in row] for row in rows]


# --------------------------------------------------------------------------
# Module-level default embedder + convenience functions (the spec's simple API)
# --------------------------------------------------------------------------
_default_embedder: Optional[Embedder] = None
_default_lock = threading.Lock()


def get_default_embedder() -> Embedder:
    """Return a lazily-created process-wide default :class:`Embedder`."""
    global _default_embedder
    if _default_embedder is not None:
        return _default_embedder
    with _default_lock:
        if _default_embedder is None:
            _default_embedder = Embedder()
    return _default_embedder


def embed_text(text: str) -> List[float]:
    """Embed a single string using the default embedder (see module docstring)."""
    return get_default_embedder().embed_text(text)


def embed_texts(texts: Sequence[str]) -> List[List[float]]:
    """Embed many strings using the default embedder."""
    return get_default_embedder().embed_texts(texts)
