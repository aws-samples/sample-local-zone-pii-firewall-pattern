"""Upload action counts for the chat page (orchestrator.app._upload_actions)."""
from types import SimpleNamespace

from orchestrator import app


def _treat(entity_type):
    return {"FACE": "blur", "SIGNATURE": "blur", "STAMP": "box", "CITY": "skip"}.get(entity_type, "box")


def test_text_and_picture_actions_are_counted_by_action():
    result = SimpleNamespace(
        pictures=[{"types": ["FACE"]}, {"types": ["STAMP"]}, {"types": ["FACE", "STAMP"]},
                  {"types": ["OTHER"]}, {"types": ["CITY"]}],
        described_pictures=[{"page": 0, "description": "a chart", "box": [0, 0, 10, 10]},
                            {"page": 0, "description": "a chart", "box": [50, 50, 60, 60]},
                            {"page": 1, "description": "a map", "box": [0, 0, 10, 10]}])
    counts = {"pseudonymize": 3, "mask": 1, "block": 2, "ignore": 4}
    types = {"pseudonymize": {"NAME": 3}, "mask": {"PHONE": 1}, "block": {"TC_KIMLIK": 2},
             "ignore": {"ORGANIZATION": 4}}
    assert app._upload_actions(counts, result, _treat, text_types=types) == {
        "text": {"pseudonymize": 3, "mask": 1, "block": 2, "ignore": 4},
        "pictures": {"blur": 1, "box": 3, "ignore": 1},
        "pictures_clean": 3,
        "text_types": types,
        "picture_types": {"blur": {"FACE": 1}, "box": {"FACE": 1, "OTHER": 1, "STAMP": 2},
                          "ignore": {"CITY": 1}},
    }


def test_a_document_with_nothing_found_has_zero_counts():
    result = SimpleNamespace(pictures=[], described_pictures=[])
    assert app._upload_actions({}, result, _treat) == {
        "text": {"pseudonymize": 0, "mask": 0, "block": 0, "ignore": 0},
        "pictures": {"blur": 0, "box": 0, "ignore": 0}, "pictures_clean": 0,
        "text_types": {}, "picture_types": {}}


def test_the_status_response_carries_the_actions():
    actions = {"text": {"pseudonymize": 1}, "pictures": {}, "pictures_clean": 0}
    resp = app._upload_status_response({"status": "complete", "actions": actions})
    assert resp.actions == actions
    assert "actions" in app._JOB_OUTPUT_FIELDS


def test_text_type_counts_match_the_action_counts_of_repeated_values():
    text = "Amazon Rekognition and Amazon Translate. Call Ali Veli or Ali Veli."
    ents = [{"type": "ORGANIZATION", "start": 0, "end": 6, "text": "Amazon", "score": 0.9},
            {"type": "NAME", "start": 46, "end": 54, "text": "Ali Veli", "score": 0.9}]
    original = app._resolve_actions
    app._resolve_actions = lambda e: {"ORGANIZATION": "IGNORE", "NAME": "TOKENIZE"}
    try:
        types = {}
        _out, _maps, counts = app._apply_text_policies(text, ents, type_counts=types)
    finally:
        app._resolve_actions = original
    assert counts == {"ignore": 2, "pseudonymize": 2}
    assert types == {"ignore": {"ORGANIZATION": 2}, "pseudonymize": {"NAME": 2}}
