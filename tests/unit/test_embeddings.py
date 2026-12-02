# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for vectordb.embeddings (pure; no torch/network).

These exercise the chunker, the deterministic hashing fallback, and the injected
``encode_fn`` path. The module-level ``embed_text`` default embedder is NOT called
here because, with sentence-transformers installed, it would try to download a
model over the network.
"""
from __future__ import annotations

import math

from vectordb.embeddings import Embedder, _hash_embed, chunk_text, default_dim


# --------------------------------------------------------------------------
# chunk_text
# --------------------------------------------------------------------------
def test_chunk_text_short_returns_single_chunk():
    assert chunk_text("a short line") == ["a short line"]


def test_chunk_text_empty_returns_empty():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_chunk_text_splits_with_overlap_on_word_boundaries():
    words = " ".join(f"word{i:03d}" for i in range(200))  # ~1400 chars
    chunks = chunk_text(words, max_chars=200, overlap=40)
    assert len(chunks) > 1
    # No chunk exceeds the window, and none splits a token (no leading/trailing
    # partial "word" fragments -> every token is a full "wordNNN").
    for chunk in chunks:
        assert len(chunk) <= 200
        for token in chunk.split():
            assert token.startswith("word") and token[4:].isdigit()


def test_chunk_text_rejects_bad_overlap():
    for bad in (200, 300, -1):
        try:
            chunk_text("x" * 500, max_chars=200, overlap=bad)
        except ValueError:
            continue
        raise AssertionError(f"overlap={bad} should have raised ValueError")


# --------------------------------------------------------------------------
# deterministic hashing fallback
# --------------------------------------------------------------------------
def test_hash_embed_dimension_and_determinism():
    a = _hash_embed("Ali Yılmaz IBAN", 64)
    b = _hash_embed("Ali Yılmaz IBAN", 64)
    assert len(a) == 64
    assert a == b  # deterministic across calls (hashlib, not salted hash())


def test_hash_embed_is_l2_normalized():
    vec = _hash_embed("alpha beta gamma delta", 64)
    norm = math.sqrt(sum(v * v for v in vec))
    assert abs(norm - 1.0) < 1e-9


def test_hash_embed_differs_for_different_text():
    assert _hash_embed("alpha beta", 64) != _hash_embed("gamma delta", 64)


def test_hash_embed_handles_empty_text():
    vec = _hash_embed("", 32)
    assert len(vec) == 32  # stable, non-crashing vector for empty input


# --------------------------------------------------------------------------
# Embedder with an injected encode_fn (no model load)
# --------------------------------------------------------------------------
def test_embedder_uses_injected_encode_fn_and_finalizes_dim():
    embedder = Embedder(encode_fn=lambda texts: [[0.1, 0.2, 0.3, 0.4] for _ in texts])
    out = embedder.embed_texts(["a", "b"])
    assert out == [[0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4]]
    assert embedder.dim == 4  # width learned from the encoder output


def test_embedder_coerces_ints_to_float():
    embedder = Embedder(encode_fn=lambda texts: [[1, 2, 3] for _ in texts])
    vec = embedder.embed_text("hello")
    assert vec == [1.0, 2.0, 3.0]
    assert all(isinstance(x, float) for x in vec)


def test_embedder_embed_texts_empty():
    embedder = Embedder(encode_fn=lambda texts: [[0.0] for _ in texts])
    assert embedder.embed_texts([]) == []


# --------------------------------------------------------------------------
# default_dim resolution (env-driven, no model load)
# --------------------------------------------------------------------------
def test_default_dim_env_override(monkeypatch):
    monkeypatch.setenv("EMBEDDING_DIM", "123")
    assert default_dim() == 123


def test_default_dim_from_known_model(monkeypatch):
    monkeypatch.delenv("EMBEDDING_DIM", raising=False)
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-mpnet-base-v2")
    assert default_dim() == 768


def test_default_dim_fallback(monkeypatch):
    monkeypatch.delenv("EMBEDDING_DIM", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    assert default_dim() == 384  # default model (all-MiniLM-L6-v2) width
