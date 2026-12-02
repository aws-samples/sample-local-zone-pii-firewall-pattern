# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for the semantic-rules storage in vectordb.client (in-memory backend)."""
from __future__ import annotations

import pytest

from vectordb.client import VectorDBClient, _DEFAULT_RULES_DIM


def _mem_client(monkeypatch, rules_dim=3):
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.delenv("SEMANTIC_RULES_DIM", raising=False)
    return VectorDBClient(dim=3, rules_dim=rules_dim)


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
def test_rules_dim_defaults_to_nomic_width(monkeypatch):
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.delenv("SEMANTIC_RULES_DIM", raising=False)
    assert VectorDBClient().rules_dim == _DEFAULT_RULES_DIM == 768


def test_rules_dim_env_override(monkeypatch):
    monkeypatch.delenv("VECTORDB_URL", raising=False)
    monkeypatch.setenv("SEMANTIC_RULES_DIM", "384")
    assert VectorDBClient().rules_dim == 384


# --------------------------------------------------------------------------
# store + search
# --------------------------------------------------------------------------
def test_store_and_search_returns_nearest_rule(monkeypatch):
    client = _mem_client(monkeypatch, rules_dim=3)
    client.store_rule(
        "rule-1",
        [1.0, 0.0, 0.0],
        example_text="physical description near a location",
        action="BLOCK",
        description="appearance + place",
        metadata={"source": "admin"},
    )
    client.store_rule(
        "rule-2",
        [0.0, 1.0, 0.0],
        example_text="unrelated content",
        action="FLAG",
    )
    results = client.search_rules([0.9, 0.1, 0.0], top_k=1)
    assert len(results) == 1
    top = results[0]
    assert top["rule_id"] == "rule-1"
    assert top["action"] == "BLOCK"
    assert top["description"] == "appearance + place"
    assert top["metadata"] == {"source": "admin"}
    assert top["similarity"] > top["distance"]  # near hit


def test_search_respects_top_k(monkeypatch):
    client = _mem_client(monkeypatch, rules_dim=2)
    client.store_rule("a", [1.0, 0.0], example_text="a", action="FLAG")
    client.store_rule("b", [0.0, 1.0], example_text="b", action="FLAG")
    client.store_rule("c", [1.0, 1.0], example_text="c", action="FLAG")
    assert len(client.search_rules([1.0, 0.0], top_k=2)) == 2
    assert client.search_rules([1.0, 0.0], top_k=0) == []


def test_store_rule_rejects_dim_mismatch(monkeypatch):
    client = _mem_client(monkeypatch, rules_dim=3)
    with pytest.raises(ValueError):
        client.store_rule("bad", [1.0, 0.0], example_text="x", action="FLAG")


def test_store_rule_requires_rule_id(monkeypatch):
    client = _mem_client(monkeypatch, rules_dim=2)
    with pytest.raises(ValueError):
        client.store_rule("", [1.0, 0.0], example_text="x", action="FLAG")


def test_restore_same_rule_id_replaces(monkeypatch):
    client = _mem_client(monkeypatch, rules_dim=2)
    client.store_rule("r", [1.0, 0.0], example_text="v1", action="FLAG")
    client.store_rule("r", [0.0, 1.0], example_text="v2", action="BLOCK")
    assert client.count_rules() == 1
    rules = client.list_rules()
    assert rules[0]["example_text"] == "v2"
    assert rules[0]["action"] == "BLOCK"


# --------------------------------------------------------------------------
# list / delete / count
# --------------------------------------------------------------------------
def test_list_delete_count(monkeypatch):
    client = _mem_client(monkeypatch, rules_dim=2)
    client.store_rule("a", [1.0, 0.0], example_text="a", action="BLOCK", description="da")
    client.store_rule("b", [0.0, 1.0], example_text="b", action="FLAG")
    assert client.count_rules() == 2
    listed = {r["rule_id"]: r for r in client.list_rules()}
    assert listed["a"]["description"] == "da"
    assert "embedding" not in listed["a"]  # embeddings are not surfaced

    assert client.delete_rule("a") is True
    assert client.delete_rule("a") is False  # already gone
    assert client.count_rules() == 1


# --------------------------------------------------------------------------
# fail-soft reads
# --------------------------------------------------------------------------
class _BoomBackend:
    persistent = True

    def search_rules(self, *_a, **_k):
        raise RuntimeError("db down")

    def list_rules(self, *_a, **_k):
        raise RuntimeError("db down")

    def delete_rule(self, *_a, **_k):
        raise RuntimeError("db down")

    def count_rules(self, *_a, **_k):
        raise RuntimeError("db down")


def test_rule_reads_fail_soft():
    client = VectorDBClient(dim=3, rules_dim=3, backend=_BoomBackend())
    assert client.search_rules([0.0, 0.0, 0.0], top_k=5) == []
    assert client.list_rules() == []
    assert client.delete_rule("x") is False
    assert client.count_rules() == 0
