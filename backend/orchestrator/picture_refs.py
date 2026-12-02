# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Picture references: a redacted picture of an upload as a token plus a description.

The model never sees a picture. For every redacted picture of an upload (a face, a
signature, a stamp, a health image, or a picture whose answer could not be read) the
upload adds one line to the document text:

    [Picture <PII:IMAGE:code> on page 1: headshot of a man in a suit. Redacted in the
    Local Zone: FACE (blurred).]

The description is the in-zone vision model's own (a run of four or more digits in it is
masked as ``[NUMBER]``), the redaction part says what was covered and how. The line goes through Layer 1 like the rest of the text (a name in a
description is tokenized) and through Layers 2 and 3 with it. Each picture gets its own
IMAGE token (an HMAC of the upload and the picture number), stored in the session's
token map, the same de-identification map every other token is restored from; its value
is a reference to the redacted crop (``picture:<job id>:<n>``), never image bytes. The
crop is served only by resolving the token through that map
(``/sessions/<session>/pictures/<code>``, the session's owner only). The crop is cut from the REDACTED
page and stored with the redacted rendition.

A picture the in-zone model checked and found no personal data in gets a line too,
with its description and no token (there is nothing redacted to show):

    [Picture on page 1: a slide with a network diagram. Checked in the Local Zone: no
    personal data found, not redacted.]

When the model writes the token in its answer, the Backend replaces it with a marker
``[[image:K]]`` and returns ``{key: K, url, description}``; the chat page shows the
redacted crop in its place. Anywhere else (the user's own turn, session titles) an
IMAGE token is shown as ``[picture]``.
"""
from __future__ import annotations

import io
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from orchestrator.tokenizer import TOKEN_RE

IMAGE_TYPE = "IMAGE"
DISPLAY_TEXT = "[picture]"
MAX_PICTURES = 20
CROP_MARGIN_PX = 6
_VALUE_RE = re.compile(r"picture:([0-9A-Za-z_-]{1,80}):(\d{1,4})")
_TREATMENT_WORDS = {"blur": "blurred", "box": "blacked out", "skip": "not redacted"}
_DESCRIPTION_CHARS = 200
# A run of four or more digits in a description is masked before Layer 1 runs on the
# line, as in the masked review items (an ID or number read off the picture).
_DIGIT_RUN = re.compile(r"\d(?:[ .\-/]?\d){3,}")


def value_for(job_id: str, number: int) -> str:
    return f"picture:{job_id}:{int(number)}"


def parse_value(value: Any) -> Optional[Tuple[str, int]]:
    match = _VALUE_RE.fullmatch(str(value or ""))
    return (match.group(1), int(match.group(2))) if match else None


def storage_key(job_id: str, number: int) -> str:
    """Where the redacted crop of picture ``number`` of an upload is stored."""
    return f"{job_id}/pictures/{int(number)}.png"


def url_for(session_id: str, token: str) -> str:
    """The same-origin URL of a picture: the session and the token's code. The Backend
    resolves it through that session's token map only (the map the other tokens are
    restored from), so a picture is shown only to the session that holds its token."""
    match = TOKEN_RE.fullmatch(token or "")
    return f"/sessions/{session_id}/pictures/{match.group(2) if match else ''}"


def token_from_code(code: str) -> Optional[str]:
    token = f"<PII:{IMAGE_TYPE}:{code}>"
    return token if TOKEN_RE.fullmatch(token) else None


def is_image_token(token: str) -> bool:
    match = TOKEN_RE.fullmatch(token or "")
    return bool(match) and match.group(1) == IMAGE_TYPE


def _png(image: Any) -> bytes:
    out = io.BytesIO()
    image.convert("RGB").save(out, format="PNG")
    return out.getvalue()


def distinct_redacted(pictures: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The redacted pictures with one entry per picture: on each page, a picture whose
    box lies :data:`CONTAINED_SHARE` inside a larger redacted picture's box is the same
    picture found twice (an image upload is checked as a region and as the whole image)
    and is merged into the larger one, whose types become the union of both. Separate
    pictures keep their entries. Page order is kept. The page redaction is not affected
    (every box found is still covered)."""
    def box_of(picture: Mapping[str, Any]) -> Optional[List[float]]:
        try:
            box = [float(v) for v in picture.get("box") or []]
        except (TypeError, ValueError):
            return None
        return box if len(box) == 4 else None

    items = [dict(p) for p in pictures or []]
    order = sorted(range(len(items)), key=lambda i: -_area(box_of(items[i]) or [0, 0, 0, 0]))
    kept: List[int] = []
    for i in order:
        box = box_of(items[i])
        into = None
        for j in kept:
            other_box = box_of(items[j])
            if items[j].get("page") == items[i].get("page") and box and other_box \
                    and _inside_share(box, other_box) >= CONTAINED_SHARE:
                into = j
                break
        if into is None:
            kept.append(i)
            continue
        merged = items[into]
        merged["types"] = sorted({str(t) for t in (merged.get("types") or [])}
                                 | {str(t) for t in (items[i].get("types") or [])})
        if not merged.get("description") and items[i].get("description"):
            merged["description"] = items[i]["description"]
    return [items[i] for i in sorted(kept)]


def references(pictures: Sequence[Mapping[str, Any]], page_images: Sequence[Any],
               treatment_for: Callable[[str], str]) -> List[Dict[str, Any]]:
    """One reference per distinct redacted picture (:func:`distinct_redacted`), at most
    :data:`MAX_PICTURES`: number, page, box, types, description, the treatment words
    and the crop of the REDACTED page as PNG bytes."""
    out: List[Dict[str, Any]] = []
    seen = set()
    for picture in distinct_redacted(pictures or []):
        try:
            page = int(picture.get("page"))
            box = [float(v) for v in picture.get("box") or []]
        except (TypeError, ValueError):
            continue
        if len(box) != 4 or not 0 <= page < len(page_images) or (page, tuple(box)) in seen:
            continue
        seen.add((page, tuple(box)))
        image = page_images[page]
        width, height = image.size
        x0, y0 = max(0, int(box[0]) - CROP_MARGIN_PX), max(0, int(box[1]) - CROP_MARGIN_PX)
        x1 = min(width, int(box[2] + 0.999) + CROP_MARGIN_PX)
        y1 = min(height, int(box[3] + 0.999) + CROP_MARGIN_PX)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        types = sorted({str(t) for t in picture.get("types") or [] if t})
        treated = [f"{t} ({_TREATMENT_WORDS.get(treatment_for(t), 'blacked out')})"
                   for t in types] or ["the whole picture (blacked out)"]
        description = _DIGIT_RUN.sub("[NUMBER]",
                                     " ".join(str(picture.get("description") or "").split()))
        out.append({"number": len(out), "page": page, "box": box, "types": types,
                    "description": description[:_DESCRIPTION_CHARS].rstrip(" ."),
                    "redacted": ", ".join(treated),
                    "png": _png(image.crop((x0, y0, x1, y1)))})
        if len(out) >= MAX_PICTURES:
            break
    return out


def reference_lines(refs: Sequence[Mapping[str, Any]], tokens: Sequence[str]) -> str:
    """The text block the upload adds for its pictures (one line per picture)."""
    lines = []
    for ref, token in zip(refs, tokens):
        what = ref.get("description") or "a picture"
        lines.append(f"[Picture {token} on page {int(ref['page']) + 1}: {what}. "
                     f"Redacted in the Local Zone: {ref['redacted']}.]")
    return "\n".join(lines)


# A clean picture whose box lies at least this share inside a larger clean picture of
# the same page is the same picture found twice (an image upload is checked as a
# region and as the whole image): it gets no line of its own.
CONTAINED_SHARE = 0.8


def _area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _inside_share(inner: Sequence[float], outer: Sequence[float]) -> float:
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = _area(inner)
    return ix * iy / area if area > 0 else 0.0


def _box_of(picture: Mapping[str, Any]) -> Optional[List[float]]:
    try:
        box = [float(v) for v in picture.get("box") or []]
    except (TypeError, ValueError):
        return None
    return box if len(box) == 4 else None


def _same_picture(box: Optional[List[float]], other: Optional[List[float]]) -> bool:
    """True when either box lies :data:`CONTAINED_SHARE` inside the other."""
    return bool(box and other) and (_inside_share(box, other) >= CONTAINED_SHARE
                                    or _inside_share(other, box) >= CONTAINED_SHARE)


def distinct_described(described: Sequence[Mapping[str, Any]],
                       redacted: Sequence[Mapping[str, Any]] = ()) -> List[Mapping[str, Any]]:
    """The clean pictures with one entry per picture, by position only. On each page:

    * a clean picture whose box lies :data:`CONTAINED_SHARE` inside a larger clean
      picture's box is the same picture found twice (an image upload is checked as a
      region and as the whole image) and is dropped; the larger one is kept;
    * a clean picture that is the same area as a redacted picture (either box lies
      :data:`CONTAINED_SHARE` inside the other) is dropped: that area holds personal
      data and is covered on the page, so it is not described as clean.

    Two pictures with the same description at different places stay two pictures;
    adjacent regions of one figure become one picture (:func:`_group_adjacent`). Page
    order is kept."""
    redacted_boxes = [(r.get("page"), _box_of(r)) for r in redacted or []]
    order = sorted(range(len(described or [])),
                   key=lambda i: -_area(_box_of(described[i]) or [0, 0, 0, 0]))
    kept: List[int] = []
    for i in order:
        picture = described[i]
        box = _box_of(picture)
        page = picture.get("page")
        if any(rpage == page and _same_picture(box, rbox) for rpage, rbox in redacted_boxes):
            continue
        if any(described[j].get("page") == page and box
               and _inside_share(box, _box_of(described[j]) or [0, 0, 0, 0]) >= CONTAINED_SHARE
               for j in kept):
            continue
        kept.append(i)
    return _group_adjacent([described[i] for i in sorted(kept)])


# On a scanned page the picture finder can return one figure as several regions (each
# bar of a bar chart is its own region, because the thin axis lines between them are
# read as rules). Clean REGIONS (kind "region": found by image processing on a scan or
# an image upload) on the same page that sit next to each other are one picture: they
# overlap along one axis and the gap between them along the other is at most
# ADJACENT_GAP_SHARE of the shorter side of the smaller box and at most
# ADJACENT_MAX_GAP_PX page pixels. Embedded PDF images (kind "pdf_image") have exact
# placements from the file and are never grouped: two figures placed side by side in a
# PDF are two pictures.
ADJACENT_GAP_SHARE = 0.5
ADJACENT_MAX_GAP_PX = 40.0
GROUPED_KINDS = frozenset({"region"})


def _adjacent(a: Sequence[float], b: Sequence[float]) -> bool:
    gap_x = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    gap_y = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    overlap_x = min(a[2], b[2]) - max(a[0], b[0])
    overlap_y = min(a[3], b[3]) - max(a[1], b[1])
    short = min(min(a[2] - a[0], a[3] - a[1]), min(b[2] - b[0], b[3] - b[1]))
    limit = min(ADJACENT_GAP_SHARE * max(short, 0.0), ADJACENT_MAX_GAP_PX)
    side_by_side = overlap_y > 0 and gap_x <= limit
    stacked = overlap_x > 0 and gap_y <= limit
    return side_by_side or stacked


def _group_adjacent(pictures: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """Clean pictures with adjacent regions of one page merged into one entry: its box
    is the union of theirs and its description the one given most often among them
    (the longest on a tie). Only pictures of a kind in :data:`GROUPED_KINDS` are
    grouped; pictures without a box or of another kind stay as they are. Page order is
    kept (by the first region of each group)."""
    items = list(pictures or [])
    parent = list(range(len(items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    boxes = [_box_of(p) for p in items]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if boxes[i] and boxes[j] and items[i].get("page") == items[j].get("page") \
                    and items[i].get("kind") in GROUPED_KINDS \
                    and items[j].get("kind") in GROUPED_KINDS \
                    and _adjacent(boxes[i], boxes[j]):
                parent[find(j)] = find(i)
    groups: Dict[int, List[int]] = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(i)
    out: List[Mapping[str, Any]] = []
    for members in sorted(groups.values(), key=lambda m: m[0]):
        if len(members) == 1:
            out.append(items[members[0]])
            continue
        counts: Dict[str, int] = {}
        for i in members:
            text = " ".join(str(items[i].get("description") or "").split())
            if text:
                counts[text] = counts.get(text, 0) + 1
        description = max(counts, key=lambda t: (counts[t], len(t))) if counts else None
        member_boxes = [boxes[i] for i in members if boxes[i]]
        union = [min(b[0] for b in member_boxes), min(b[1] for b in member_boxes),
                 max(b[2] for b in member_boxes), max(b[3] for b in member_boxes)]
        out.append({**items[members[0]], "box": union, "description": description,
                    "parts": len(members)})
    return out


def described_lines(described: Sequence[Mapping[str, Any]], limit: int = MAX_PICTURES,
                    redacted: Sequence[Mapping[str, Any]] = ()) -> str:
    """One line per distinct picture checked and found clean (:func:`distinct_described`
    against the ``redacted`` pictures, at most ``limit``), in page order; a run of four
    or more digits in a description is masked as for the redacted pictures."""
    lines = []
    for picture in distinct_described(described or [], redacted):
        if len(lines) >= max(0, int(limit)):
            break
        try:
            page = int(picture.get("page"))
        except (TypeError, ValueError):
            continue
        what = _DIGIT_RUN.sub("[NUMBER]", " ".join(str(picture.get("description") or "")
                                                   .split()))[:_DESCRIPTION_CHARS]
        what = what.rstrip(" .")
        if not what:
            continue
        lines.append(f"[Picture on page {page + 1}: {what}. Checked in the Local Zone: "
                     f"no personal data found, not redacted.]")
    return "\n".join(lines)


def display_map(token_map: Mapping[str, str]) -> Dict[str, str]:
    """``token_map`` with every IMAGE token shown as :data:`DISPLAY_TEXT`."""
    return {token: (DISPLAY_TEXT if is_image_token(token) else value)
            for token, value in token_map.items()}


def split_reply(text: str, token_map: Mapping[str, str], session_id: Optional[str]
                ) -> Tuple[str, List[Dict[str, Any]]]:
    """Replace the IMAGE tokens of ``text`` that the session's ``token_map`` resolves
    with ``[[image:K]]`` markers. Returns the text and ``[{key, url}]``; the same
    picture gets the same key each time it appears. A token the map does not resolve
    (or without a session) stays as it is: re-hydration never guesses."""
    images: List[Dict[str, Any]] = []
    keys: Dict[str, int] = {}

    def replace(match: "re.Match[str]") -> str:
        token = match.group(0)
        if match.group(1) != IMAGE_TYPE:
            return token
        if not session_id or parse_value(token_map.get(token)) is None:
            return token
        if token not in keys:
            keys[token] = len(images)
            images.append({"key": keys[token], "url": url_for(session_id, token)})
        return f"[[image:{keys[token]}]]"

    return TOKEN_RE.sub(replace, text or ""), images
