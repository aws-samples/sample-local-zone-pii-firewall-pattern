# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Editable word lists of Layers 1 and 2: shipped defaults plus admin changes.

Each list's default words are part of the code (the module that uses the list keeps
them as a constant), so every deployment starts with them and no database row is
needed for them. An admin can turn a default word off, add a word, and reset a list
on the admin page; those changes are stored as rows of ``word_list_entries`` and ride
on the Layer 1 rule set (``orchestrator.layer1_rules``), so they follow its reload
interval and apply from the next request after a change.

    effective words = (defaults - words turned off) | words added

The lists (:func:`catalog`):

* ``layer2_label_words``   a Layer 2 NAME finding made only of these words is a form
  label, not a name (``Öğrenci / Student``), and is not counted.
* ``layer2_field_words``   report field words: a Layer 2 NAME finding made of these
  words counts as a label only inside ``Label:`` on its line (``Gross Description:``).
* ``layer1_name_labels``   the value after one of these labels is always a name
  (``Name: PATIENT TEST``, ``Hasta / Patient``).
* ``layer1_username_labels``  the lowercase values after these labels are user names
  (``Current oncall: jrivera mkaya``).
* ``layer1_role_words``    a document name span made only of these words is dropped,
  and they are trimmed off the ends of a name (``patient``, ``doktor``).
* ``layer1_common_words``  titles and report words next to a name (``Dr``, ``Prof``).
* ``layer1_name_placeholders``  a value after a name label made only of these words
  is not a name (``Unknown``, ``Female``).
* ``layer1_heading_words`` a value after a name label with one of these words is the
  next heading or label (``Specimen Information``, ``Doğum Tarihi``).

A list whose overlay cannot be loaded keeps its last loaded overlay, or the defaults
when none was ever loaded.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

# (list name, word, enabled) as stored.
Row = Tuple[str, str, bool]

_lock = threading.Lock()
# list name -> (words added, words turned off), normalized.
_overlay: Dict[str, Tuple[FrozenSet[str], FrozenSet[str]]] = {}
_version = 0
_cache: Dict[Tuple[str, int], Tuple[int, FrozenSet[str]]] = {}


def set_overrides(rows: Iterable[Row], defaults_of: Optional[Callable[[str], FrozenSet[str]]] = None
                  ) -> None:
    """Replace the overlay with ``rows``. A row whose word is a default is a default
    turned off (enabled false) or kept (enabled true, no change); any other row is an
    added word (applied when enabled)."""
    global _version
    defaults_of = defaults_of or _defaults_of
    added: Dict[str, set] = {}
    off: Dict[str, set] = {}
    for name, word, enabled in rows or ():
        name, word = str(name), str(word)
        defaults = defaults_of(name)
        if word in defaults:
            if not enabled:
                off.setdefault(name, set()).add(word)
        elif enabled:
            added.setdefault(name, set()).add(word)
    overlay = {name: (frozenset(added.get(name, ())), frozenset(off.get(name, ())))
               for name in set(added) | set(off)}
    with _lock:
        if overlay != _overlay:
            _overlay.clear()
            _overlay.update(overlay)
            _version += 1
            _cache.clear()


def effective(name: str, defaults: FrozenSet[str]) -> FrozenSet[str]:
    """The words of list ``name`` in use now: ``defaults`` with the admin overlay."""
    key = (name, id(defaults))
    with _lock:
        hit = _cache.get(key)
        if hit is not None and hit[0] == _version:
            return hit[1]
        added, off = _overlay.get(name, (frozenset(), frozenset()))
        words = (defaults - off) | added if (added or off) else defaults
        _cache[key] = (_version, words)
        return words


def snapshot() -> Dict[str, Tuple[FrozenSet[str], FrozenSet[str]]]:
    with _lock:
        return dict(_overlay)


# --------------------------------------------------------------------------
# The catalog: what each list is, its defaults and how a word is written
# --------------------------------------------------------------------------
WORD = "word"
PHRASE = "phrase"
MAX_CHARS = 40
MAX_PHRASE_WORDS = 4
_WORD_RE = re.compile(r"[^\W\d_]+(?:['’/-][^\W\d_]+)*")


@dataclass(frozen=True)
class WordList:
    name: str
    layer: str
    title: str
    description: str
    shape: str
    defaults: FrozenSet[str]
    normalize: Callable[[str], str]


def catalog() -> Dict[str, WordList]:
    """Every editable list, in display order. Imports the modules that use the lists
    here (not at module load), so they can import this module."""
    from orchestrator import field_labels, layer1_filters, layer1_patterns

    lists = (
        WordList("layer1_name_labels", "Layer 1", "Name field labels",
                 "The value after one of these labels is always redacted as a name "
                 "(\"Name: PATIENT TEST\", \"Hasta / Patient\" with the name on the next "
                 "line). A label starts its line; Turkish letters also match their plain "
                 "form (\"ogrenci\" for \"öğrenci\").",
                 PHRASE, layer1_patterns.NAME_LABELS, layer1_patterns.fold_label),
        WordList("layer1_username_labels", "Layer 1", "User name labels",
                 "The lowercase value or values after one of these labels and a colon are "
                 "always redacted as user names (\"Current oncall: jrivera mkaya\", "
                 "\"Assignee: jdoe\"); \"on behalf of\" needs no colon. Turkish letters "
                 "also match their plain form.",
                 PHRASE, layer1_patterns.USERNAME_LABELS, layer1_patterns.fold_label),
        WordList("layer1_role_words", "Layer 1", "Role words",
                 "In documents, a detected name made only of these words is not a name, "
                 "and these words are trimmed off the ends of a name (\"patient\", "
                 "\"treating physician\", \"hasta\").",
                 WORD, layer1_filters.ROLE_WORDS, layer1_filters._key),
        WordList("layer1_common_words", "Layer 1", "Titles and report words",
                 "Words next to a name that are not part of it (\"Dr\", \"Prof\", "
                 "\"Sayın\", \"report\"). Handled like role words.",
                 WORD, layer1_filters.COMMON_WORDS, layer1_filters._key),
        WordList("layer1_name_placeholders", "Layer 1", "Not-a-name values",
                 "A value after a name label made only of these words is not redacted as "
                 "a name (\"Unknown\", \"Female\", \"Belirtilmemiş\").",
                 WORD, layer1_patterns.NAME_PLACEHOLDERS, layer1_patterns._fold),
        WordList("layer1_heading_words", "Layer 1", "Heading and label words",
                 "A value after a name label with one of these words is the next heading or "
                 "field label, not a name (\"Specimen Information\", \"Doğum Tarihi\").",
                 WORD, layer1_patterns.NAME_HEADING_WORDS, layer1_patterns._fold),
        WordList("layer2_label_words", "Layer 2", "Form label words",
                 "A name the Bedrock Guardrail reports that is made only of these words is "
                 "a form label (\"Öğrenci / Student\", \"Rehberlik Notu\") and does not "
                 "block. A finding with any other word, a digit or a token still blocks. "
                 "Do not add given names or surnames here.",
                 WORD, field_labels.LABEL_WORDS, field_labels.fold),
        WordList("layer2_field_words", "Layer 2", "Report field words",
                 "Like the form label words, but only inside a label that ends with a colon "
                 "on the same line (\"Gross Description:\"), because some of them are also "
                 "surnames (\"Dr. Gross\" still blocks).",
                 WORD, field_labels.REPORT_FIELD_WORDS, field_labels.fold),
    )
    return {w.name: w for w in lists}


def _defaults_of(name: str) -> FrozenSet[str]:
    entry = catalog().get(name)
    return entry.defaults if entry else frozenset()


def clean_entry(entry: WordList, raw: str) -> Optional[str]:
    """``raw`` in the list's stored form, or None when it is not a valid entry:
    letters (with ' - / inside a word), 2-40 characters, one word (a phrase list:
    up to four words separated by spaces)."""
    text = " ".join(str(raw or "").split())
    if not 2 <= len(text) <= MAX_CHARS:
        return None
    parts = text.split(" ")
    if entry.shape == WORD and len(parts) != 1:
        return None
    if entry.shape == PHRASE and len(parts) > MAX_PHRASE_WORDS:
        return None
    if not all(_WORD_RE.fullmatch(p) for p in parts):
        return None
    return entry.normalize(text)


def entries(entry: WordList, rows: Sequence[Row]) -> List[Dict[str, object]]:
    """The admin view of one list: every default word (on unless turned off) and
    every added word, sorted, each with ``source`` default|admin and ``enabled``."""
    stored = {word: bool(enabled) for name, word, enabled in rows if name == entry.name}
    out = [{"word": w, "source": "default", "enabled": stored.get(w, True)}
           for w in entry.defaults]
    out += [{"word": w, "source": "admin", "enabled": on}
            for w, on in stored.items() if w not in entry.defaults]
    return sorted(out, key=lambda e: (str(e["word"])))
