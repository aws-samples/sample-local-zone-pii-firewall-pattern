"""E-mail addresses and labelled user names in Layer 1 (layer1_patterns)."""
import pytest

from orchestrator import layer1_patterns as lp
from orchestrator import word_lists
from orchestrator.layer1_rules import merge_detections


def _found(text, etype):
    return [e["text"] for e in lp.detect(text) if e["type"] == etype]


@pytest.mark.parametrize("address", [
    "example-support-operations@example.com",
    "jane.doe+tag@mail.example.com.tr",
    "a_b%c@sub-domain.example.org",
])
def test_a_whole_email_address_is_one_email_span(address):
    assert _found(f"Email address {address}, see above.", "EMAIL") == [address]


@pytest.mark.parametrize("text", [
    "no address here", "user@localhost", "version 1.2@3.4", "@example.com alone",
    "name@example.c0m",
])
def test_strings_that_are_not_email_addresses_are_left_alone(text):
    assert _found(text, "EMAIL") == []


def test_the_email_span_wins_over_a_detector_span_on_its_local_part():
    text = "Email address app:Agent example-support-ops@example.com -P14"
    start = text.index("example-support-ops")
    gliner = [{"type": "USERNAME", "start": start, "end": start + len("example-support-ops"),
               "score": 0.63, "raw_type": "username"}]
    merged = merge_detections(text, gliner, lp.detect(text))
    covering = [e for e in merged if e["start"] <= start < e["end"]]
    assert [e["type"] for e in covering] == ["EMAIL"]
    assert covering[0]["text"] == "example-support-ops@example.com"


@pytest.mark.parametrize("text, values", [
    ("Current oncall:jrivera mkaya", ["jrivera", "mkaya"]),
    ("Current oncall: jrivera, mkaya", ["jrivera", "mkaya"]),
    ("Oncall team: example-ops-team No active labels", ["example-ops-team"]),
    ("- On behalf of adeniz Pager email address", ["adeniz"]),
    ("Assignee: jdoe", ["jdoe"]),
    ("Kullanıcı adı: ayilmaz", ["ayilmaz"]),
    ("Kullanici adi: ayilmaz", ["ayilmaz"]),
    ("Email alias: example-operations-team de.", ["example-operations-team"]),
])
def test_the_lowercase_values_after_a_user_name_label_are_user_names(text, values):
    assert _found(text, "USERNAME") == values


@pytest.mark.parametrize("text", [
    "Assigned to the team.",           # no colon
    "the requester sent a message",    # no colon
    "On behalf of the customer.",      # stop word
    "User: Admin",                     # capital: a word or a name, not an alias
    "Requester: Email address",        # the next label
    "Assignee: https://example.com",   # a link
    "Reviewer: 12345",                 # no letter
    "superuser: jdoe",                 # label inside a longer word
])
def test_values_that_are_not_user_names_are_left_alone(text):
    assert _found(text, "USERNAME") == []


def test_an_email_after_a_user_name_label_is_an_email_not_a_user_name():
    text = "Requester: jdoe@example.com"
    assert _found(text, "EMAIL") == ["jdoe@example.com"]
    assert _found(text, "USERNAME") == []


def test_the_user_name_labels_are_an_editable_word_list():
    text = "Ticket owner: jdoe"
    assert _found(text, "USERNAME") == []
    try:
        word_lists.set_overrides([("layer1_username_labels", "ticket owner", True)])
        assert _found(text, "USERNAME") == ["jdoe"]
        word_lists.set_overrides([("layer1_username_labels", "assignee", False)])
        assert _found("Assignee: jdoe", "USERNAME") == []
    finally:
        word_lists.set_overrides([])
    assert _found("Assignee: jdoe", "USERNAME") == ["jdoe"]


def test_pattern_spans_carry_the_deterministic_prefix():
    raws = {e["raw_type"] for e in lp.detect("Assignee: jdoe jdoe@example.com")}
    assert raws == {"L1_PATTERN:LABELLED_USERNAME", "L1_PATTERN:EMAIL"}


@pytest.mark.parametrize("text, values", [
    ("Current oncall:jrivera\nmkaya", ["jrivera", "mkaya"]),
    ("Current oncall: asmith\nbjones ckim", ["asmith", "bjones", "ckim"]),
])
def test_aliases_wrapped_onto_the_next_line_continue_the_value(text, values):
    assert _found(text, "USERNAME") == values


@pytest.mark.parametrize("text", [
    "Assignee: jdoe\nreceived the ticket",   # a stop word on the next line
    "Assignee: jdoe\nNext Section",          # capitals: a heading
    "Assignee: jdoe\noperations-cf de.",     # a stop word on the next line
])
def test_a_next_line_that_is_not_only_aliases_is_left_alone(text):
    found = _found(text, "USERNAME")
    assert "ckim" not in found and "received" not in found and "operations-cf" not in found
    assert found[0] == "jdoe"
