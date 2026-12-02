# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Per-entity-type policy applied to the PAGE IMAGE.

Three outcomes are expressible on pixels -- an opaque box, a Gaussian blur, or nothing
at all. ``mask`` and ``pseudonymize`` are collapsed to a box by the orchestrator before
they reach the redactor, because there is no text-rendering path to draw replacement
text into a word's bounding box.

The failure mode these tests guard is the asymmetric one: a policy lookup that goes
wrong must leave MORE redaction, never less.
"""

from __future__ import annotations

from redactor.redact import (
    TREATMENT_BLUR,
    TREATMENT_BOX,
    TREATMENT_SKIP,
    Word,
    _treatment_for,
    partition_entity_boxes,
)


def _words(*specs):
    """Build word geometry: ``(text, start, end, bbox)``."""
    return [Word(text=t, start=s, end=e, bbox=b) for t, s, e, b in specs]


# Two words, each its own entity span.
WORDS = _words(
    ("Orkun", 0, 5, (10.0, 10.0, 60.0, 30.0)),
    ("Ankara", 6, 12, (70.0, 10.0, 130.0, 30.0)),
)


# --------------------------------------------------------------------------
# _treatment_for
# --------------------------------------------------------------------------
def test_without_a_resolver_visual_types_blur_and_the_rest_box():
    """The historical behaviour, preserved so an un-wired caller is unaffected."""
    assert _treatment_for("FACE", None) == TREATMENT_BLUR
    assert _treatment_for("SIGNATURE", None) == TREATMENT_BLUR
    assert _treatment_for("PHOTO", None) == TREATMENT_BLUR
    assert _treatment_for("BIOMETRIC", None) == TREATMENT_BLUR
    assert _treatment_for("NAME", None) == TREATMENT_BOX
    assert _treatment_for("TC_KIMLIK", None) == TREATMENT_BOX


def test_resolver_decides_when_supplied():
    resolver = {"NAME": TREATMENT_SKIP, "FACE": TREATMENT_BOX}.get
    assert _treatment_for("NAME", lambda t: resolver(t) or TREATMENT_BOX) == TREATMENT_SKIP
    # A resolver may also override a visual type INTO a box.
    assert _treatment_for("FACE", lambda t: resolver(t) or TREATMENT_BOX) == TREATMENT_BOX


def test_resolver_exception_falls_back_to_redacting():
    """A Rules DB outage must degrade to full redaction, not to an unredacted page."""
    def boom(_etype):
        raise RuntimeError("rules db unreachable")

    assert _treatment_for("NAME", boom) == TREATMENT_BOX
    # A visual type still blurs rather than being left alone.
    assert _treatment_for("FACE", boom) == TREATMENT_BLUR


def test_resolver_garbage_falls_back_to_redacting():
    assert _treatment_for("NAME", lambda _t: "nonsense") == TREATMENT_BOX
    assert _treatment_for("NAME", lambda _t: None) == TREATMENT_BOX
    assert _treatment_for("FACE", lambda _t: "") == TREATMENT_BLUR


def test_type_is_upper_cased_before_the_resolver_sees_it():
    seen = []
    _treatment_for("tc_kimlik", lambda t: seen.append(t) or TREATMENT_BOX)
    assert seen == ["TC_KIMLIK"]


# --------------------------------------------------------------------------
# partition_entity_boxes
# --------------------------------------------------------------------------
def test_no_resolver_boxes_every_text_entity():
    entities = [
        {"type": "NAME", "start": 0, "end": 5},
        {"type": "CITY", "start": 6, "end": 12},
    ]
    box, blur, skipped = partition_entity_boxes(WORDS, entities, None)
    assert len(box) == 2
    assert blur == []
    assert skipped == 0


def test_ignore_policy_skips_the_entity_entirely():
    entities = [
        {"type": "NAME", "start": 0, "end": 5},
        {"type": "CITY", "start": 6, "end": 12},
    ]

    def resolver(etype):
        return TREATMENT_SKIP if etype == "CITY" else TREATMENT_BOX

    box, blur, skipped = partition_entity_boxes(WORDS, entities, resolver)
    assert len(box) == 1
    assert box[0] == (10.0, 10.0, 60.0, 30.0)   # only the NAME word
    assert blur == []
    assert skipped == 1


def test_mixed_policies_route_per_entity_in_one_pass():
    """One document can box an id, blur a signature, and ignore a city."""
    words = _words(
        ("12345678901", 0, 11, (10.0, 10.0, 90.0, 30.0)),
        ("squiggle", 12, 20, (100.0, 10.0, 160.0, 30.0)),
        ("Ankara", 21, 27, (170.0, 10.0, 220.0, 30.0)),
    )
    entities = [
        {"type": "TC_KIMLIK", "start": 0, "end": 11},
        {"type": "SIGNATURE", "start": 12, "end": 20},
        {"type": "CITY", "start": 21, "end": 27},
    ]
    treatments = {
        "TC_KIMLIK": TREATMENT_BOX,
        "SIGNATURE": TREATMENT_BLUR,
        "CITY": TREATMENT_SKIP,
    }
    box, blur, skipped = partition_entity_boxes(words, entities, treatments.get)
    assert box == [(10.0, 10.0, 90.0, 30.0)]
    assert blur == [(100.0, 10.0, 160.0, 30.0)]
    assert skipped == 1


def test_entities_without_offsets_are_ignored():
    """Visual findings carry geometry, not offsets; they are handled separately."""
    entities = [{"type": "NAME"}, {"type": "NAME", "start": None, "end": 5}]
    box, blur, skipped = partition_entity_boxes(WORDS, entities, None)
    assert box == [] and blur == [] and skipped == 0


def test_an_entity_spanning_two_words_covers_both():
    entities = [{"type": "ADDRESS", "start": 0, "end": 12}]
    box, _blur, _skipped = partition_entity_boxes(WORDS, entities, None)
    assert len(box) == 2


def test_skip_counts_entities_not_words():
    """The skipped counter feeds an audit log line, so it counts FINDINGS."""
    entities = [{"type": "ADDRESS", "start": 0, "end": 12}]  # spans both words
    _box, _blur, skipped = partition_entity_boxes(
        WORDS, entities, lambda _t: TREATMENT_SKIP
    )
    assert skipped == 1
