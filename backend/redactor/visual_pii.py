# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Visual PII per picture: classify each candidate picture and redact it whole.

Visual detection works in two steps:

1. :mod:`redactor.picture_candidates` finds the pictures on the page without a model
   (embedded-image placements on a PDF page, image processing on a raster page).
2. Each picture is cropped and shown to the vision model with ONE question
   (``orchestrator.litellm_client.PICTURE_PROMPT``): which of FACE, SIGNATURE, STAMP or
   PHI it shows, plus a short description. :func:`parse_picture_answer` reads the
   answer.

A picture with any label is redacted as a WHOLE rectangle, using the image action of
each label's type (FACE -> FACE, SIGNATURE -> SIGNATURE, STAMP -> STAMP,
PHI -> HEALTH_RECORD). An answer that cannot be read redacts the whole picture with a
black box (fail closed). A failed call raises :class:`VisionUnavailable`, which makes
the page unverifiable. The model is never asked for coordinates.

The description can contain text the model read off the picture, so it is never
logged. It travels with the finding to the orchestrator, which stores it only in a
review item, masked like other review excerpts.

The module also reads the optional safety-check answer about a REDACTED page
(:func:`parse_safety_answer`).
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from log_safety import PublicError
from redactor import picture_candidates as pc

logger = logging.getLogger(__name__)

# (left, top, right, bottom) as fractions 0..1 of the image width / height.
FractionBox = Tuple[float, float, float, float]

# Labels the picture prompt asks for, and the policy type each one is redacted as.
PICTURE_LABELS: Tuple[str, ...] = ("FACE", "SIGNATURE", "STAMP", "PHI")
LABEL_TYPES: Dict[str, str] = {
    "FACE": "FACE",
    "SIGNATURE": "SIGNATURE",
    "STAMP": "STAMP",
    "PHI": "HEALTH_RECORD",
}
# Type and treatment of a picture whose answer could not be read.
UNREADABLE_TYPE = "OTHER"
# A picture the model checked and found no personal data in, returned with its
# description only (``"described": True``); the redactor never redacts it.
DESCRIBED_TYPE = "NO_PII"
UNREADABLE_TREATMENT = "box"

# Longest description kept (characters).
DESCRIPTION_MAX_CHARS = 300

# Answer status.
STATUS_OK = "ok"                  # at least one personal-data label
STATUS_NONE = "none"              # [] or NONE
STATUS_OTHER = "other"            # labels that name no personal-data class
STATUS_UNREADABLE = "unreadable"  # no label list could be read

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.IGNORECASE | re.DOTALL)
_NONE_RE = re.compile(r"^\s*(\[\s*\]|none\.?|no\.?|nothing\.?)\s*$", re.IGNORECASE)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")
# Word in a label -> label. Checked in this order, first match wins.
_LABEL_WORDS: Tuple[Tuple[str, str], ...] = (
    ("FACE", "FACE"), ("PHOTO", "FACE"), ("PERSON", "FACE"),
    ("SIGNATURE", "SIGNATURE"), ("INITIAL", "SIGNATURE"),
    ("STAMP", "STAMP"), ("SEAL", "STAMP"),
    ("PHI", "PHI"), ("MEDICAL", "PHI"), ("HEALTH", "PHI"),
)


class VisionUnavailable(PublicError, RuntimeError):
    """The vision model could not be asked about a page (timeout, VL host down, HTTP
    error, no model configured). ``reason`` (the ``public_message``) names the failure
    only, never page content or model output."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class PictureAnswer:
    """One classification answer. ``labels`` is empty unless ``status`` is ok."""

    status: str
    labels: FrozenSet[str] = frozenset()
    description: Optional[str] = None
    # Outcome of the stamp recheck (``orchestrator.litellm_client``), None when no
    # recheck ran: "confirmed" (kept), "cleared" (not redacted) or "failed" (kept).
    recheck: Optional[str] = None
    # True when a FACE-only answer was not redacted because its own description names
    # an animal and no person (:func:`clear_animal_face`).
    animal_cleared: bool = False

    @property
    def redact(self) -> bool:
        """True when the picture is redacted: a personal-data label, or unreadable."""
        return self.status == STATUS_UNREADABLE or bool(self.labels)


@dataclass
class SafetyVerdict:
    """A safety-check answer. ``clean`` is True only for a schema-valid
    ``{"leak": false}``; ``reason`` says why a page is not clean."""

    clean: bool
    types: List[str] = field(default_factory=list)
    box: Optional[FractionBox] = None
    reason: str = ""


def _strip_fence(raw: Optional[str]) -> str:
    text = (raw or "").strip()
    match = _FENCE.match(text)
    return match.group(1).strip() if match else text


def _load_lenient(text: str) -> Any:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass
    match = re.search(r"(\[.*\]|\{.*\})", text or "", re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return None
    return None


def label_of(item: Any) -> Optional[str]:
    """The picture label a model-given label names, or None."""
    upper = str(item).upper()
    for word, label in _LABEL_WORDS:
        if word in upper:
            return label
    return None


def clean_description(value: Any) -> Optional[str]:
    """A description as stored: control characters removed, at most
    :data:`DESCRIPTION_MAX_CHARS` characters, None when empty."""
    if not isinstance(value, str):
        return None
    text = " ".join(_CONTROL.sub(" ", value).split())
    return text[:DESCRIPTION_MAX_CHARS] or None


# The FACE label is read literally by the model: an animal has a face, so a photo of a
# cat comes back as {"labels": ["FACE"], "description": "close-up portrait of a tabby
# cat"}. A FACE-only answer whose own description names an animal and no person is not
# redacted (clear_animal_face). Words are matched whole and case-insensitively; a
# description with any person word keeps the redaction.
ANIMAL_WORDS: FrozenSet[str] = frozenset((
    "animal", "animals", "pet", "pets", "wildlife", "feline", "canine", "primate",
    "primates", "mammal", "cat", "cats", "kitten", "kittens", "kitty", "tabby", "dog",
    "dogs", "puppy", "puppies", "pup", "cub", "cubs", "cow", "cows", "calf", "calves",
    "cattle", "bull", "ox", "horse", "horses", "pony", "foal", "donkey", "sheep", "lamb",
    "goat", "goats", "pig", "pigs", "rabbit", "rabbits", "bunny", "hamster", "mouse",
    "mice", "rat", "squirrel", "fox", "wolf", "bear", "deer", "elephant", "giraffe",
    "zebra", "lion", "lions", "lioness", "tiger", "tigers", "leopard", "cheetah", "panda",
    "koala", "monkey", "monkeys", "macaque", "macaques", "chimpanzee", "chimpanzees",
    "chimp", "ape", "apes", "gorilla", "orangutan", "lemur", "baboon", "bird", "birds",
    "parrot", "owl", "eagle", "duck", "chicken", "hen", "rooster", "penguin", "fish",
    "turtle", "frog", "snake", "lizard", "dolphin", "whale", "camel", "llama",
    "alpaca", "kangaroo", "otter", "raccoon", "hedgehog",
))
PERSON_WORDS: FrozenSet[str] = frozenset((
    "person", "persons", "people", "human", "humans", "man", "men", "woman", "women",
    "boy", "boys", "girl", "girls", "child", "children", "kid", "kids", "baby", "babies",
    "toddler", "infant", "teen", "teenager", "adult", "adults", "lady", "ladies",
    "gentleman", "gentlemen", "guy", "guys", "someone", "somebody", "individual",
    "individuals", "he", "she", "his", "her", "him", "they", "them", "owner", "owners",
    "farmer", "rider", "riders", "player", "players", "officer", "soldier", "doctor",
    "nurse", "patient", "student", "worker", "workers", "crowd", "audience", "family",
    "couple", "hand", "hands", "arm", "arms", "finger", "fingers", "selfie", "headshot",
    "mugshot", "passport", "identity", "id", "figure", "figures", "silhouette",
    "silhouettes", "portraits", "self",
))
_WORD = re.compile(r"[a-z]+")


def clear_animal_face(answer: PictureAnswer) -> PictureAnswer:
    """``answer`` unless its only label is FACE and its own description names an
    animal (:data:`ANIMAL_WORDS`) and no person (:data:`PERSON_WORDS`): then the same
    answer with no label (status none, ``animal_cleared``), so the picture is not
    redacted. Any other label, an unreadable answer or a missing description keeps the
    answer as it is."""
    if answer.status != STATUS_OK or answer.labels != frozenset({"FACE"}):
        return answer
    words = set(_WORD.findall((answer.description or "").lower()))
    if not words & ANIMAL_WORDS or words & PERSON_WORDS:
        return answer
    return PictureAnswer(STATUS_NONE, description=answer.description,
                         recheck=answer.recheck, animal_cleared=True)


def parse_picture_answer(raw: Optional[str]) -> PictureAnswer:
    """Read an answer to the picture prompt.

    Accepted: ``{"labels": [...], "description": "..."}`` (a code fence or a preamble
    is tolerated, ``labels`` may be a single string), a bare JSON list of labels, a
    bare word list such as ``FACE and SIGNATURE``, and ``[]`` / ``NONE`` for nothing.
    Labels are mapped leniently (``"photo of a person"`` is FACE, ``"seal"`` is
    STAMP). Anything else is unreadable, which redacts the picture.
    """
    text = _strip_fence(raw).strip()
    if _NONE_RE.match(text):
        return PictureAnswer(STATUS_NONE)
    data = _load_lenient(text)
    description: Optional[str] = None
    if isinstance(data, dict):
        description = clean_description(data.get("description"))
        data = data.get("labels")
        if isinstance(data, str):
            data = [data]
        if not isinstance(data, list):
            return PictureAnswer(STATUS_UNREADABLE, description=description)
    if isinstance(data, list) and all(isinstance(x, str) for x in data):
        labels = frozenset(label for label in map(label_of, data) if label)
        if labels:
            return PictureAnswer(STATUS_OK, labels, description)
        return PictureAnswer(STATUS_NONE if not data else STATUS_OTHER,
                             description=description)
    if data is None:
        words = re.findall(r"[A-Za-z]+", text.upper())
        if words and all(label_of(w) or w == "AND" for w in words):
            labels = frozenset(label for label in map(label_of, words) if label)
            return PictureAnswer(STATUS_OK, labels)
    return PictureAnswer(STATUS_UNREADABLE, description=description)


# --------------------------------------------------------------------------
# Picture detection on one page
# --------------------------------------------------------------------------
# classify(png_bytes) -> PictureAnswer; raises VisionUnavailable when the call fails.
Classifier = Callable[[bytes], PictureAnswer]

# Most pictures classified on one page. Each costs one model call (about 1.6-6 s
# measured on a page, CPU only); a page with more fails as unverifiable rather than
# keeping an upload busy for minutes.
DEFAULT_MAX_PICTURES_PER_PAGE = 40

# Most classification calls of one page in flight at once. 1 sends them one after
# the other. A higher value lets the vision server batch the pictures of a page; the
# server's own limit on concurrent sequences still applies.
DEFAULT_PICTURE_CONCURRENCY = 1


class TooManyPictures(VisionUnavailable):
    """The page has more candidate pictures than the per-page limit."""


def _png(image: Any) -> bytes:
    import io

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _classify_concurrently(classify: Classifier, crops: Sequence[bytes],
                           workers: int) -> List[PictureAnswer]:
    """``classify`` on every crop with at most ``workers`` calls in flight.

    Answers come back in crop order. Any error a call raises is re-raised unchanged,
    the first one in crop order, exactly as the one-after-the-other loop would raise
    it, so every fail-closed rule of the caller applies. Calls not yet started are
    cancelled, and the function returns only after every started call has ended, so no
    call outlives the page.
    """
    from concurrent.futures import ThreadPoolExecutor

    executor = ThreadPoolExecutor(max_workers=workers,
                                  thread_name_prefix="pii-vision-picture")
    try:
        futures = [executor.submit(classify, crop) for crop in crops]
        return [future.result() for future in futures]
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def detect_pictures(
    page_image: Any,
    classify: Classifier,
    *,
    pdf_boxes: Optional[Sequence[pc.PixelBox]] = None,
    pdf_zoom: Optional[float] = None,
    max_pictures: int = DEFAULT_MAX_PICTURES_PER_PAGE,
    concurrency: int = DEFAULT_PICTURE_CONCURRENCY,
) -> List[Dict[str, Any]]:
    """Find the pictures on one page, classify each, and return the findings.

    ``pdf_boxes`` (page pixels) and ``pdf_zoom`` describe a PDF page with a text layer:
    its embedded-image placements are the candidates. Without them the page is a
    raster page and candidates come from image processing.

    ``concurrency`` is the most classification calls in flight at once (at least 1).
    With 1 the pictures are classified one after the other and the first failed call
    ends the page. With more, the crops are made first and classified in parallel;
    the findings keep candidate order and a failed call raises the same error.

    Returns one finding per (picture, label): ``{"type", "text": "", "boxes": [box],
    "picture", "labels", "description"}``, where ``box`` is the whole picture on the
    full-resolution page. An unreadable answer yields one finding of type
    :data:`UNREADABLE_TYPE` with ``"treatment": "box"``. A picture with no
    personal-data label and a description yields one finding of type
    :data:`DESCRIBED_TYPE` with ``"described": True``: it is not redacted, and the
    redactor reports it in :attr:`RedactionResult.described_pictures` only. Raises
    :class:`VisionUnavailable` when a call fails and :class:`TooManyPictures` above
    ``max_pictures``.
    """
    width, height = page_image.size
    scale = pc.working_scale(width, height, pdf_zoom if pdf_boxes is not None else None)
    working = page_image.convert("RGB")
    if abs(scale - 1.0) > 1e-6:
        from PIL import Image

        working = working.resize((max(1, round(width * scale)), max(1, round(height * scale))),
                                 Image.Resampling.LANCZOS)
    if pdf_boxes is not None:
        candidates = pc.pdf_candidates(pdf_boxes, scale, working.width, working.height)
    else:
        candidates, _stats = pc.raster_candidates(working)
    if len(candidates) > max(1, int(max_pictures)):
        raise TooManyPictures(
            f"the page has {len(candidates)} candidate pictures, more than the limit "
            f"of {int(max_pictures)}")

    def crop_png(candidate: pc.Candidate) -> bytes:
        crop, _factor = pc.crop_for_classify(working, candidate.box)
        return _png(crop)

    findings: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    started = time.time()
    workers = min(max(1, int(concurrency)), len(candidates))
    if workers > 1:
        answers = _classify_concurrently(
            classify, [crop_png(candidate) for candidate in candidates], workers)
    else:
        answers = [classify(crop_png(candidate)) for candidate in candidates]
    for index, (candidate, answer) in enumerate(zip(candidates, answers)):
        if answer.recheck:
            key = f"stamp_recheck_{answer.recheck}"
            counts[key] = counts.get(key, 0) + 1
        if answer.animal_cleared:
            counts["face_animal_cleared"] = counts.get("face_animal_cleared", 0) + 1
        if not answer.redact:
            counts["none"] = counts.get("none", 0) + 1
            if answer.description:
                findings.append({"type": DESCRIBED_TYPE, "described": True, "text": "",
                                 "boxes": [pc.to_page_box(candidate.box, scale, width,
                                                          height)],
                                 "picture": index, "kind": candidate.kind, "labels": [],
                                 "description": answer.description})
            continue
        box = pc.to_page_box(candidate.box, scale, width, height)
        common = {"text": "", "boxes": [box], "picture": index, "kind": candidate.kind,
                  "labels": sorted(answer.labels), "description": answer.description}
        if answer.status == STATUS_UNREADABLE:
            counts["unreadable"] = counts.get("unreadable", 0) + 1
            findings.append({"type": UNREADABLE_TYPE, "treatment": UNREADABLE_TREATMENT,
                             "unreadable": True, **common})
            continue
        for label in sorted(answer.labels):
            counts[label] = counts.get(label, 0) + 1
            findings.append({"type": LABEL_TYPES[label], **common})
    logger.info("Picture classification: %d candidate(s) in %.1fs, %d at a time (%s).",
                len(candidates), time.time() - started, max(1, workers),
                ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none")
    return findings


# --------------------------------------------------------------------------
# Safety-check answer
# --------------------------------------------------------------------------
_SAFETY_KEYS = frozenset({"leak", "types", "box"})
_RANGE_TOLERANCE = 0.02
_MIN_SIDE_FRACTION = 0.005


def _label(value: Any) -> str:
    """Upper-case, spaces and hyphens to underscores. ``OTHER`` when empty."""
    raw = str(value or "").strip().upper().replace("-", "_").replace(" ", "_")
    return raw or "OTHER"


def fraction_box(value: Any) -> Tuple[Optional[FractionBox], str]:
    """A strict ``[left, top, right, bottom]`` 0..1 box (the safety check's hint)."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None, "the box is not four numbers"
    numbers: List[float] = []
    for item in value:
        if isinstance(item, bool):
            return None, "the box is not four numbers"
        try:
            number = float(item)
        except (TypeError, ValueError):
            return None, "the box is not four numbers"
        if not math.isfinite(number):
            return None, "the box is not four numbers"
        numbers.append(number)
    if any(v < -_RANGE_TOLERANCE or v > 1.0 + _RANGE_TOLERANCE for v in numbers):
        return None, "the box is outside 0..1"
    left, top, right, bottom = numbers
    if left >= right or top >= bottom:
        return None, "the box is inverted"
    left, top = max(0.0, left), max(0.0, top)
    right, bottom = min(1.0, right), min(1.0, bottom)
    if right - left < _MIN_SIDE_FRACTION or bottom - top < _MIN_SIDE_FRACTION:
        return None, "the box is degenerate"
    return (left, top, right, bottom), ""


def parse_safety_answer(raw: Optional[str]) -> SafetyVerdict:
    """Read a safety-check answer. Only a schema-valid ``{"leak": false}`` is clean.

    The whole answer (after trimming whitespace and one surrounding code fence) must be
    one JSON object with a boolean ``leak``, an optional ``types`` list of strings, an
    optional ``box``, and no other keys. ``leak: false`` with a non-empty ``types`` list
    is not clean: the two halves disagree. Everything else (prose around the JSON,
    a missing or non-boolean ``leak``, extra keys, ``leak: true``) is not clean, and
    ``reason`` says which. Raises nothing: an unreadable answer is simply not clean.
    """
    text = _strip_fence(raw)
    if not text:
        return SafetyVerdict(False, reason="the safety-check answer is empty")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return SafetyVerdict(False, reason="the safety-check answer is not one JSON object")
    if not isinstance(data, dict):
        return SafetyVerdict(False, reason="the safety-check answer is not one JSON object")
    if set(data) - _SAFETY_KEYS:
        return SafetyVerdict(False, reason="the safety-check answer has unexpected keys")
    raw_types = data.get("types", [])
    if not isinstance(raw_types, list) or not all(isinstance(t, str) for t in raw_types):
        return SafetyVerdict(False, reason="the safety-check answer has an invalid 'types'")
    types = [_label(t) for t in raw_types if t.strip()]
    box, _why = fraction_box(data["box"]) if data.get("box") is not None else (None, "")
    leak = data.get("leak")
    if not isinstance(leak, bool):
        return SafetyVerdict(False, types, box,
                             "the safety-check answer has no true/false 'leak'")
    if leak:
        return SafetyVerdict(False, types, box, "the safety check reported a leak")
    if types:
        return SafetyVerdict(False, types, box,
                             "the safety-check answer says no leak but lists types")
    return SafetyVerdict(True)


def type_counts(types: Sequence[str]) -> str:
    """``"FACE=1, SIGNATURE=2"`` for a log line (labels only), ``"none"`` when empty."""
    counts: Dict[str, int] = {}
    for etype in types:
        counts[etype] = counts.get(etype, 0) + 1
    return ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none"
