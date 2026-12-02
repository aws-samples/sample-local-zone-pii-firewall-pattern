"""Semantic rule matching on long input: windows the embedding model accepts."""
from orchestrator import semantic_rules
from orchestrator.semantic_rules import SemanticRuleEngine, match_windows


class _Vectors:
    rules_dim = 3

    def __init__(self, count=1, rows=None):
        self.count, self.rows, self.queries = count, rows or [], []

    def count_rules(self):
        return self.count

    def search_rules(self, embedding, top_k=5):
        self.queries.append(embedding)
        return [dict(r) for r in self.rows.pop(0)] if self.rows else []


def _engine(vectors, calls):
    def embed(text):
        calls.append(len(text))
        return [0.1, 0.2, 0.3]
    return SemanticRuleEngine(vectors, enabled=True, embed_fn=embed, threshold=0.5)


def _row(rule_id, similarity):
    return {"rule_id": rule_id, "similarity": similarity, "action": "block",
            "metadata": {semantic_rules.EMBEDDING_MODEL_KEY: semantic_rules.DEFAULT_EMBED_MODEL}}


def test_short_input_is_one_window():
    assert match_windows("short") == ["short"]


def test_long_input_is_split_into_overlapping_windows_within_the_limit():
    text = "x" * 10_000
    windows = match_windows(text)
    assert len(windows) > 1 and all(len(w) <= semantic_rules.MATCH_WINDOW_CHARS for w in windows)
    assert windows[0][-semantic_rules.MATCH_WINDOW_OVERLAP:] == \
        text[semantic_rules.MATCH_WINDOW_CHARS - semantic_rules.MATCH_WINDOW_OVERLAP:
             semantic_rules.MATCH_WINDOW_CHARS]
    assert len(match_windows("y" * 1_000_000)) == semantic_rules.MATCH_MAX_WINDOWS


def test_without_stored_rules_nothing_is_embedded():
    calls = []
    assert _engine(_Vectors(count=0), calls).match("anything") == []
    assert calls == []


def test_a_rule_matched_in_any_window_is_returned_once_with_its_best_similarity():
    calls = []
    engine = _engine(None, calls)
    engine.model = semantic_rules.DEFAULT_EMBED_MODEL
    vectors = _Vectors(rows=[[_row("r1", 0.4)], [_row("r1", 0.9), _row("r2", 0.6)]])
    engine.vectordb = vectors
    found = engine.match("z" * (semantic_rules.MATCH_WINDOW_CHARS + 500))
    assert len(calls) == 2 and all(n <= semantic_rules.MATCH_WINDOW_CHARS for n in calls)
    assert [(m["rule_id"], m["similarity"]) for m in found] == [("r1", 0.9), ("r2", 0.6)]
