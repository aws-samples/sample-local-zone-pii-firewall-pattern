# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for the SemanticRuleEngine (no live embedding or vision host).

Embeddings are injected via ``embed_fn`` and the paraphraser via a fake, so these tests
exercise the engine's logic (embed -> store -> cosine match -> improve) against
the in-memory Vector DB rules backend.
"""
from __future__ import annotations

import json

import pytest

from orchestrator import semantic_rules
from orchestrator.semantic_rules import SemanticRuleEngine, SemanticRuleError
from vectordb.client import VectorDBClient


def _vdb(dim=3):
    return VectorDBClient(dim=dim, rules_dim=dim)


# --------------------------------------------------------------------------
# enabled / configured semantics (safe dev default: off unless a transport)
# --------------------------------------------------------------------------
def test_disabled_when_unconfigured(monkeypatch):
    monkeypatch.delenv("GEMMA_API_BASE", raising=False)
    engine = SemanticRuleEngine(_vdb())
    assert engine.configured is False
    assert engine.enabled is False
    # match() is a no-op when disabled (never touches the network).
    assert engine.match("the tall guy in the red coat on Main St") == []


def test_enabled_with_injected_embed_fn():
    engine = SemanticRuleEngine(_vdb(), embed_fn=lambda t: [1.0, 0.0, 0.0])
    assert engine.configured is True
    assert engine.enabled is True


def test_set_enabled_cannot_enable_without_transport(monkeypatch):
    monkeypatch.delenv("GEMMA_API_BASE", raising=False)
    engine = SemanticRuleEngine(_vdb())
    assert engine.set_enabled(True) is False  # no transport -> stays off


def test_set_enabled_and_threshold_with_transport():
    engine = SemanticRuleEngine(_vdb(), embed_fn=lambda t: [1.0, 0.0, 0.0])
    assert engine.set_enabled(False) is False
    assert engine.set_enabled(True) is True
    assert engine.set_threshold(0.55) == 0.55
    assert engine.set_threshold(5.0) == 1.0  # clamped


def test_embed_raises_without_transport(monkeypatch):
    monkeypatch.delenv("GEMMA_API_BASE", raising=False)
    engine = SemanticRuleEngine(_vdb())
    with pytest.raises(SemanticRuleError):
        engine.embed("x")


# --------------------------------------------------------------------------
# add_rule + match (cosine similarity via injected embeddings)
# --------------------------------------------------------------------------
def _mapped_embed(mapping, default=(0.0, 0.0, 1.0)):
    def _embed(text):
        return list(mapping.get(text, default))

    return _embed


def test_add_rule_and_match_above_threshold():
    embed = _mapped_embed(
        {
            "physical description near a location": [1.0, 0.0, 0.0],
            "the tall guy in the red coat on Bahariye street": [0.99, 0.14, 0.0],
        }
    )
    engine = SemanticRuleEngine(_vdb(), embed_fn=embed)
    rid = engine.add_rule(
        "physical description near a location", "BLOCK", "appearance + place"
    )
    assert engine.count() == 1

    matches = engine.match("the tall guy in the red coat on Bahariye street", threshold=0.80)
    assert len(matches) == 1
    assert matches[0]["rule_id"] == rid
    assert matches[0]["action"] == "BLOCK"
    assert matches[0]["description"] == "appearance + place"
    assert matches[0]["similarity"] >= 0.80


def test_match_below_threshold_returns_empty():
    embed = _mapped_embed(
        {
            "appearance near a place": [1.0, 0.0, 0.0],
            "what is the weather today": [0.0, 1.0, 0.0],  # orthogonal -> sim 0
        }
    )
    engine = SemanticRuleEngine(_vdb(), embed_fn=embed)
    engine.add_rule("appearance near a place", "BLOCK", "d")
    assert engine.match("what is the weather today", threshold=0.80) == []


def test_match_uses_default_threshold():
    engine = SemanticRuleEngine(
        _vdb(), embed_fn=_mapped_embed({"x": [1.0, 0.0, 0.0]}), threshold=0.99
    )
    engine.add_rule("x", "FLAG", "d")
    # Query maps to the default (orthogonal) vector -> below the 0.99 default.
    assert engine.match("not-mapped") == []


def test_match_fail_soft_on_embed_error():
    def boom(_text):
        raise RuntimeError("embedding host down")

    engine = SemanticRuleEngine(_vdb(), embed_fn=boom)
    assert engine.enabled is True
    assert engine.match("anything") == []  # fails soft, no exception


def test_add_rule_invalid_action_raises():
    engine = SemanticRuleEngine(_vdb(), embed_fn=lambda t: [1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        engine.add_rule("example", "NUKE", "d")


def test_add_rule_empty_example_raises():
    engine = SemanticRuleEngine(_vdb(), embed_fn=lambda t: [1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        engine.add_rule("   ", "BLOCK", "d")


def test_remove_rule():
    engine = SemanticRuleEngine(_vdb(), embed_fn=lambda t: [1.0, 0.0, 0.0])
    rid = engine.add_rule("x", "FLAG", "d")
    assert engine.remove_rule(rid) is True
    assert engine.remove_rule(rid) is False
    assert engine.count() == 0


# --------------------------------------------------------------------------
# embed() HTTP transport (mock requests)
# --------------------------------------------------------------------------
class _FakeResp:
    """Stands in for a ``requests.Response`` for the embedding transport."""

    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise semantic_rules.requests.HTTPError(f"HTTP {self.status_code}")


def test_embed_http_posts_to_the_openai_embeddings_route(monkeypatch):
    captured = {}

    def fake_post(url, data=None, headers=None, timeout=None):
        captured["url"] = url
        captured["method"] = "POST"
        captured["headers"] = {k.lower(): v for k, v in (headers or {}).items()}
        captured["body"] = json.loads(data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResp({"object": "list", "data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]})

    monkeypatch.setattr(semantic_rules.requests, "post", fake_post)
    # The token provider is called per request, so the header can never be stale.
    # Returning a different value each call is what proves that.
    minted = []

    def token_provider():
        minted.append(f"token-{len(minted)}")
        return minted[-1]

    engine = SemanticRuleEngine(
        _vdb(), embed_url="http://vl-host:8000/", token_provider=token_provider
    )
    vector = engine.embed("hello world")

    assert vector == [0.1, 0.2, 0.3]
    assert captured["url"] == "http://vl-host:8000/v1/embeddings"
    assert captured["method"] == "POST"
    # Service-to-service auth is an M2M Bearer token, in Authorization only.
    assert captured["headers"].get("authorization") == "Bearer token-0"
    assert [k for k, v in captured["headers"].items() if "token-0" in str(v)] == \
        ["authorization"]
    assert captured["body"] == {"model": "nomic-embed-text-v1.5", "input": "hello world"}

    # A second call mints a second token rather than reusing the first.
    engine.embed("again")
    assert captured["headers"].get("authorization") == "Bearer token-1"


def test_embed_omits_authorization_when_no_token_is_available(monkeypatch):
    """No credential must mean no header, not a malformed one.

    The inference middleware then answers 302/401 and the failure is attributable
    to a missing token rather than to a header it could not parse.
    """
    captured = {}

    def fake_post(url, data=None, headers=None, timeout=None):
        captured["headers"] = {k.lower(): v for k, v in (headers or {}).items()}
        return _FakeResp({"data": [{"embedding": [1.0, 0.0, 0.0]}]})

    monkeypatch.setattr(semantic_rules.requests, "post", fake_post)
    engine = SemanticRuleEngine(
        _vdb(), embed_url="http://vl-host:8000", token_provider=lambda: None
    )
    engine.embed("x")
    assert "authorization" not in captured["headers"]


def test_embed_strips_control_bytes_from_the_token(monkeypatch):
    """A CR/LF in the header value could split the request; it is removed."""
    captured = {}

    def fake_post(url, data=None, headers=None, timeout=None):
        captured["headers"] = dict(headers or {})
        return _FakeResp({"data": [{"embedding": [1.0, 0.0, 0.0]}]})

    monkeypatch.setattr(semantic_rules.requests, "post", fake_post)
    engine = SemanticRuleEngine(
        _vdb(),
        embed_url="http://vl-host:8000",
        token_provider=lambda: "good\r\nX-Injected: yes",
    )
    engine.embed("x")
    value = captured["headers"]["Authorization"]
    assert value == "Bearer goodX-Injected: yes"
    assert not set(value) & {"\r", "\n", "\x00"}


def test_embed_http_missing_embedding_raises(monkeypatch):
    monkeypatch.setattr(
        semantic_rules.requests,
        "post",
        lambda *a, **k: _FakeResp({"unexpected": True}),
    )
    engine = SemanticRuleEngine(_vdb(), embed_url="http://vl-host:8000")
    with pytest.raises(SemanticRuleError):
        engine.embed("x")


def test_embed_http_error_status_raises_semantic_rule_error(monkeypatch):
    """A non-2xx embedding response must surface as SemanticRuleError."""
    monkeypatch.setattr(
        semantic_rules.requests,
        "post",
        lambda *a, **k: _FakeResp({"error": "boom"}, status_code=503),
    )
    engine = SemanticRuleEngine(_vdb(), embed_url="http://vl-host:8000")
    with pytest.raises(SemanticRuleError):
        engine.embed("x")


# --------------------------------------------------------------------------
# improve() -> in-zone paraphrase variations stored as extra rules
# --------------------------------------------------------------------------
class _FakeParaphraser:
    def __init__(self, variations):
        self._variations = variations
        self.calls = []

    def paraphrase(self, example, intent="", count=4):
        self.calls.append((example, intent, count))
        return list(self._variations)


def _no_findings(_text):
    return []


def test_improve_generates_and_stores_variations():
    paraphraser = _FakeParaphraser(["a red-coated tall person nearby",
                                    "someone tall in red on a street"])
    engine = SemanticRuleEngine(
        _vdb(),
        embed_fn=lambda t: [float(len(t) % 3 == 0), float(len(t) % 3 == 1), float(len(t) % 3 == 2)],
        paraphraser=paraphraser,
    )
    rid = engine.add_rule("physical description near a location", "BLOCK", "appearance + place")

    result = engine.improve(engine.list_rules(), screen=_no_findings)
    assert paraphraser.calls == [("physical description near a location",
                                  "appearance + place", 4)]

    assert len(result.created) == 2
    assert result.dropped_for_pii == 0
    assert engine.count() == 3  # seed + 2 variations
    generated = [r for r in engine.list_rules() if (r.get("metadata") or {}).get("generated")]
    assert len(generated) == 2
    assert all(r["metadata"].get("parent_rule_id") == rid for r in generated)
    assert all(r["action"] == "BLOCK" for r in generated)


def test_improve_requires_a_paraphraser():
    engine = SemanticRuleEngine(_vdb(), embed_fn=lambda t: [1.0, 0.0, 0.0])
    with pytest.raises(SemanticRuleError):
        engine.improve([{"example_text": "x", "action": "BLOCK", "description": "d"}],
                       screen=_no_findings)


# --------------------------------------------------------------------------
# OpenAI-compatible response shape and the 768-dim width check
# --------------------------------------------------------------------------
def test_embed_http_refuses_a_vector_of_another_width(monkeypatch):
    monkeypatch.setattr(
        semantic_rules.requests, "post",
        lambda *a, **k: _FakeResp({"data": [{"embedding": [0.1, 0.2]}]}),
    )
    engine = SemanticRuleEngine(_vdb(dim=3), embed_url="http://vl-host:8000")
    with pytest.raises(SemanticRuleError):
        engine.embed("x")


def test_embed_http_reads_data_zero_embedding_and_refuses_the_flat_shape(monkeypatch):
    monkeypatch.setattr(
        semantic_rules.requests, "post",
        lambda *a, **k: _FakeResp({"embedding": [0.1, 0.2, 0.3]}),
    )
    engine = SemanticRuleEngine(_vdb(dim=3), embed_url="http://vl-host:8000")
    with pytest.raises(SemanticRuleError):
        engine.embed("x")


def test_the_default_width_is_768():
    engine = SemanticRuleEngine(VectorDBClient(dim=384), embed_fn=lambda t: [0.0])
    assert engine.dim == 768 == semantic_rules.DEFAULT_EMBED_DIM


# --------------------------------------------------------------------------
# Embedding model recorded per rule; rules of another model are re-embedded
# --------------------------------------------------------------------------
def _store_raw(vdb, rule_id, vector, model=None, **metadata):
    if model is not None:
        metadata[semantic_rules.EMBEDDING_MODEL_KEY] = model
    vdb.store_rule(rule_id, vector, example_text=f"example {rule_id}", action="BLOCK",
                   description="d", metadata=metadata)


def test_add_rule_records_the_embedding_model():
    vdb = _vdb()
    engine = SemanticRuleEngine(vdb, embed_fn=lambda t: [1.0, 0.0, 0.0], model="m-new")
    rid = engine.add_rule("x", "FLAG", "d", metadata={"entity_type": "NAME"})
    (rule,) = vdb.list_rules()
    assert rule["rule_id"] == rid
    assert rule["metadata"] == {"entity_type": "NAME", "embedding_model": "m-new"}


def test_match_skips_rules_embedded_by_another_model():
    vdb = _vdb()
    _store_raw(vdb, "old", [1.0, 0.0, 0.0])                 # no model recorded
    _store_raw(vdb, "other", [1.0, 0.0, 0.0], model="m-old")
    _store_raw(vdb, "current", [1.0, 0.0, 0.0], model="m-new")
    engine = SemanticRuleEngine(vdb, embed_fn=lambda t: [1.0, 0.0, 0.0], model="m-new")
    assert [m["rule_id"] for m in engine.match("anything", threshold=0.5)] == ["current"]


def test_reembed_stale_rules_replaces_only_the_vectors_of_another_model():
    vdb = _vdb()
    _store_raw(vdb, "old", [0.0, 1.0, 0.0], enabled=False, entity_type="ADDRESS")
    _store_raw(vdb, "other", [0.0, 1.0, 0.0], model="m-old")
    _store_raw(vdb, "current", [0.0, 0.0, 1.0], model="m-new")
    embedded = []

    def embed(text):
        embedded.append(text)
        return [1.0, 0.0, 0.0]

    engine = SemanticRuleEngine(vdb, embed_fn=embed, model="m-new")
    counts = engine.reembed_stale_rules()

    assert counts == {"stale": 2, "reembedded": 2, "failed": 0}
    assert sorted(embedded) == ["example old", "example other"]
    rules = {r["rule_id"]: r for r in vdb.list_rules()}
    # Id, action, description and the admin's metadata are kept.
    assert rules["old"]["metadata"] == {"enabled": False, "entity_type": "ADDRESS",
                                        "embedding_model": "m-new"}
    assert rules["old"]["action"] == "BLOCK" and rules["old"]["description"] == "d"
    assert all(r["metadata"]["embedding_model"] == "m-new" for r in rules.values())
    # The current rule's vector was not touched; the others now match the new space.
    matched = {m["rule_id"] for m in engine.match("q", threshold=0.9)}
    assert matched == {"other"}  # "old" is switched off by its admin
    # A second run finds nothing to do.
    embedded.clear()
    assert engine.reembed_stale_rules() == {"stale": 0, "reembedded": 0, "failed": 0}
    assert embedded == []


def test_reembed_stops_at_the_first_embedding_failure_and_keeps_the_rest_stale():
    vdb = _vdb()
    for rid in ("a", "b", "c"):
        _store_raw(vdb, rid, [0.0, 1.0, 0.0], model="m-old")
    calls = []

    def flaky(text):
        calls.append(text)
        if len(calls) == 2:
            raise RuntimeError("embedding host down")
        return [1.0, 0.0, 0.0]

    engine = SemanticRuleEngine(vdb, embed_fn=flaky, model="m-new")
    assert engine.reembed_stale_rules() == {"stale": 3, "reembedded": 1, "failed": 2}
    assert len(calls) == 2
    models = sorted(r["metadata"]["embedding_model"] for r in vdb.list_rules())
    assert models == ["m-new", "m-old", "m-old"]


def test_reembed_does_nothing_without_a_transport(monkeypatch):
    monkeypatch.delenv("GEMMA_API_BASE", raising=False)
    vdb = _vdb()
    _store_raw(vdb, "old", [0.0, 1.0, 0.0])
    assert SemanticRuleEngine(vdb).reembed_stale_rules() == {
        "stale": 0, "reembedded": 0, "failed": 0}


def test_the_app_reembeds_stale_rules_at_startup():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[2] / "backend" / "orchestrator"
              / "app.py").read_text(encoding="utf-8")
    init = source[source.index("def _init_databases"):source.index("db_startup = ")]
    assert "semantic_engine.reembed_stale_rules()" in init
