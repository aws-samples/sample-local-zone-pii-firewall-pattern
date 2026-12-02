# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for vectordb.client (in-memory backend; no PostgreSQL)."""
from __future__ import annotations

import pytest

from vectordb.client import VectorDBClient, _cosine_distance, _to_vector_literal


# --------------------------------------------------------------------------
# pure helpers
# --------------------------------------------------------------------------
def test_vector_literal_formats_only_numbers():
    assert _to_vector_literal([0.1, -0.2, 3]) == "[0.1,-0.2,3]"


def test_vector_literal_coerces_and_rejects_non_numeric():
    assert _to_vector_literal([1, 2, 3]) == "[1,2,3]"
    with pytest.raises(ValueError):
        _to_vector_literal(["not-a-number"])


def test_cosine_distance_identity_and_orthogonal():
    assert _cosine_distance([1.0, 0.0], [1.0, 0.0]) == pytest.approx(0.0)
    assert _cosine_distance([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0)
    assert _cosine_distance([0.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)  # zero vec


# --------------------------------------------------------------------------
# in-memory backend behavior
# --------------------------------------------------------------------------
def _mem_client(monkeypatch, dim=3):
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    return VectorDBClient(dim=dim)


def test_defaults_to_memory_backend_when_no_url(monkeypatch):
    client = _mem_client(monkeypatch)
    assert client.enabled is False  # not a persistent PostgreSQL store


def test_store_and_search_returns_nearest_chunk(monkeypatch):
    client = _mem_client(monkeypatch, dim=3)
    client.store_document(
        "doc-1",
        tokenized_text="<PII:NAME:aa11> visited <PII:ADDRESS:bb22>",
        chunks=["<PII:NAME:aa11> visited", "unrelated content"],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    results = client.search_similar([0.9, 0.1, 0.0], top_k=1)
    assert len(results) == 1
    top = results[0]
    assert top["doc_id"] == "doc-1"
    assert top["chunk_index"] == 0
    assert top["chunk_text"] == "<PII:NAME:aa11> visited"
    assert top["similarity"] > top["distance"]  # near hit: high sim, low distance


def test_search_respects_top_k(monkeypatch):
    client = _mem_client(monkeypatch, dim=2)
    client.store_document(
        "d",
        tokenized_text="x",
        chunks=["a", "b", "c"],
        embeddings=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    )
    assert len(client.search_similar([1.0, 0.0], top_k=2)) == 2
    assert client.search_similar([1.0, 0.0], top_k=0) == []


def test_get_document_roundtrip(monkeypatch):
    client = _mem_client(monkeypatch, dim=2)
    client.store_document(
        "doc-9",
        tokenized_text="tokenized body",
        chunks=["one", "two"],
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
        metadata={"source": "unit-test"},
    )
    doc = client.get_document("doc-9")
    assert doc is not None
    assert doc["doc_id"] == "doc-9"
    assert doc["tokenized_text"] == "tokenized body"
    assert doc["chunks"] == ["one", "two"]
    assert doc["chunk_count"] == 2
    assert doc["metadata"] == {"source": "unit-test"}


def test_get_missing_document_returns_none(monkeypatch):
    assert _mem_client(monkeypatch).get_document("nope") is None


def test_store_rejects_length_mismatch(monkeypatch):
    client = _mem_client(monkeypatch, dim=2)
    with pytest.raises(ValueError):
        client.store_document("d", "t", chunks=["a", "b"], embeddings=[[1.0, 0.0]])


def test_store_rejects_dim_mismatch(monkeypatch):
    client = _mem_client(monkeypatch, dim=3)
    with pytest.raises(ValueError):
        client.store_document("d", "t", chunks=["a"], embeddings=[[1.0, 0.0]])


def test_store_requires_doc_id(monkeypatch):
    client = _mem_client(monkeypatch, dim=2)
    with pytest.raises(ValueError):
        client.store_document("", "t", chunks=["a"], embeddings=[[1.0, 0.0]])


def test_restore_same_doc_id_replaces_chunks(monkeypatch):
    client = _mem_client(monkeypatch, dim=2)
    client.store_document("d", "t1", chunks=["a", "b"], embeddings=[[1.0, 0.0], [0.0, 1.0]])
    client.store_document("d", "t2", chunks=["c"], embeddings=[[1.0, 0.0]])
    doc = client.get_document("d")
    assert doc["tokenized_text"] == "t2"
    assert doc["chunks"] == ["c"]


# --------------------------------------------------------------------------
# fail-soft reads
# --------------------------------------------------------------------------
class _BoomBackend:
    persistent = True

    def search_similar(self, *_a, **_k):
        raise RuntimeError("db down")

    def get_document(self, *_a, **_k):
        raise RuntimeError("db down")


def test_search_fails_soft_to_empty():
    client = VectorDBClient(dim=3, backend=_BoomBackend())
    assert client.search_similar([0.0, 0.0, 0.0], top_k=5) == []


def test_get_document_fails_soft_to_none():
    client = VectorDBClient(dim=3, backend=_BoomBackend())
    assert client.get_document("d") is None
