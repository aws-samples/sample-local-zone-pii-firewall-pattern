# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Image-based document redaction (Layer 1, multimodal).

Two detection paths look for different things on every page, and the page is redacted
with the union of what they find.

TEXT PATH  ->  text layer or PaddleOCR + GLiNER + pattern rules  (all text PII)
    1. Rasterize the upload to per-page images (PyMuPDF for PDF, Pillow for images).
    2. Get the page's text WITH pixel geometry: the PDF's own text layer when it has
       one (exact word boxes, free, and the common case), otherwise OCR over the
       page image (the remote OCR service; text + bounding boxes).
    3. Run the text detector (``detector``: the in-zone GLiNER host plus the Turkish
       and custom patterns, see ``orchestrator.gliner_detector``) over that text and map
       each PII span back to the boxes of the words it covers. A detector failure
       raises and fails the whole document; it is never treated as "no PII on this
       page".
    4. Burn in an opaque black box over every mapped word (per the type's image policy).

VISUAL PATH  ->  pictures found without a model, each classified by Gemma 4 E2B
    :mod:`redactor.picture_candidates` finds the pictures on the page (embedded-image
    placements on a PDF page with a text layer, image processing on a raster page).
    Each picture is cropped and the vision model is asked one question about it:
    which of FACE, SIGNATURE, STAMP or PHI it shows (see :mod:`redactor.visual_pii`).
    A picture with any label is redacted as a WHOLE rectangle with the image action of
    its type; an unreadable answer redacts the whole picture with a black box. It runs
    only on pages that may hold pictures: no text layer, an image upload, or an
    embedded raster image at least ``_MIN_FACE_IMAGE_PX`` on both sides.

OPTIONAL SAFETY CHECK  ->  the vision model, on the REDACTED page
    When the admin setting "Vision safety check" is on, every page is shown to the model
    after redaction and published only if the answer is a schema-valid
    ``{"leak": false}``.

Fail closed: a page the visual path was needed for, whose call failed, is not
published (:class:`PageUnverifiable`).

The visual path does not depend on the text path's output, so it is dispatched before
OCR begins and joined after OCR. The text detector runs after the join, because words
inside pictures that are redacted whole are left out of the page text first. A page
therefore costs about ``max(ocr, vision) + detect``.

Cost: a page with a text layer needs no OCR at all. On a page without one, OCR is the
bulk of the text path: about 3 s per page on the c7i.2xlarge (measured) for a 200-DPI
page with a 1600 px long edge (see ``_DEFAULT_OCR_MAX_EDGE_PX``). Picture
classification measured 1.6-6 s per page on the CPU-only VL host.

Heavy, optional dependencies (PyMuPDF, Pillow, OpenCV, the local OCR engines) are
imported lazily so this module imports without them; the relevant function raises a
clear error, or the caller gets ``None`` from the factory, only if it is actually
needed.
"""

from __future__ import annotations

import io
import logging
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from enum import Enum
from typing import (Callable, Dict, Iterable, List, Mapping, Optional, Sequence,
                    SupportsFloat, Tuple, Union)

logger = logging.getLogger(__name__)

# What a call into the vision model, the region verifier or the image-policy lookup
# can raise: its own errors (VisionUnavailable and the lookup errors are
# RuntimeErrors), the network and image I/O (OSError) and a malformed answer
# (ValueError, TypeError, KeyError). Any other type reaches redact_document's caller,
# which fails the upload.
_LOOKUP_ERRORS = (RuntimeError, OSError, ValueError, TypeError, KeyError)
# What building or running an OCR engine (PaddleOCR, EasyOCR) can raise: a missing or
# broken native dependency (ImportError, OSError, SystemError), a runtime or model
# failure (RuntimeError) and a bad setting or input (ValueError, TypeError).
_ENGINE_ERRORS = (RuntimeError, OSError, ValueError, TypeError, ImportError, SystemError)

# (x0, y0, x1, y1) in pixel coordinates of the rasterized page image.
BBox = Tuple[float, float, float, float]


def to_bbox(values: Iterable[SupportsFloat]) -> BBox:
    """``values`` as an ``(x0, y0, x1, y1)`` float tuple.

    Raises ``ValueError`` unless there are exactly four values that convert to float,
    and ``TypeError`` when a value is not a number.
    """
    x0, y0, x1, y1 = (float(v) for v in values)
    return (x0, y0, x1, y1)

# detector(text) -> list of {"type","text","start","end"}
Detector = Callable[[str], Sequence[dict]]

# progress(stage, done, total): ``done`` of ``total`` pages of ``stage`` are finished.
# Stages reported by redact_document: "reading" (the document is rasterized), "text"
# (a page's text path) and "pictures" (a page's visual detection, or a page that has
# none). Only stage names and counts are passed.
ProgressCallback = Callable[[str, int, int], None]


def _notify_progress(progress: Optional[ProgressCallback], stage: str, done: int,
                     total: int) -> None:
    """Call ``progress``; an error it raises is logged by class name, not raised."""
    if progress is None:
        return
    try:
        progress(stage, done, total)
    except Exception as exc:  # any error: progress never ends the redaction
        logger.warning("Progress callback raised; progress not updated (%s).",
                       type(exc).__name__)

# One recognized text fragment and where it sits on the page. Either
# ``(text, bbox)`` or ``(text, bbox, confidence)`` -- the recogniser's own 0..1 score
# for that fragment. Both engines supply a confidence and it is threaded all the way
# to the entity, because it is the only *measured* signal available for deciding
# whether a detection is shaky enough to be worth a VLM second opinion (see
# :func:`verify_low_confidence_entities`). The 2-tuple form stays supported: tests
# inject fragments directly, and a PDF text layer has no confidence to report.
OcrFragment = Union[Tuple[str, BBox], Tuple[str, BBox, float]]

# ocr(page_image) -> the text fragments visible on that page image, with pixel
# geometry. This is what puts a scanned page on the FAST text path: the fragments
# become the page's text and word boxes, which ``detector`` (GLiNER) then runs over
# exactly as it would over a native PDF text layer. Built by
# :func:`default_ocr_engine` (PaddleOCR by default, EasyOCR fallback; CPU) or
# injected by tests.
OcrEngine = Callable[["object"], Sequence[OcrFragment]]

# visual_detector(page_image, pictures) -> list of {"type","text":"","boxes":[BBox]}
# in PIXEL coordinates of that page image: the visual PII no OCR engine can surface
# (faces, signatures, stamps, medical images), one whole picture per box. ``pictures``
# is a :class:`PdfPictures` for a PDF page with a text layer (its embedded-image
# placements are the candidates) or None for a raster page. A finding may carry
# ``"treatment"`` (an unreadable answer is always a black box) and ``"description"``
# (model text: never logged, see :class:`RedactionResult`). Built by the orchestrator
# from ``redactor.visual_pii.detect_pictures`` and ``LiteLLMClient.classify_picture``.
VisualDetector = Callable[["object", Optional["PdfPictures"]], Sequence[dict]]

# safety_checker(redacted_page_image) -> redactor.visual_pii.SafetyVerdict. Optional
# check on what would be published; see :func:`redact_document`.
SafetyChecker = Callable[["object"], object]

# Types whose redaction is a blur rather than an opaque box when no policy resolver is
# supplied. A face is still unrecognisable under a heavy blur, and leaving the page
# readable as a document is worth more than the marginal extra destruction of a black
# rectangle. STAMP and HEALTH_RECORD (PHI) are boxed.
_BLUR_TYPES = frozenset({"FACE", "PHOTO", "PORTRAIT", "SIGNATURE", "BIOMETRIC"})

_PDF_MAGIC = b"%PDF-"

# -- OCR defaults (overridable via the environment; see default_ocr_engine) ----
# Turkish first: the corpus this system exists for is Turkish healthcare, telecom
# and education paperwork. Both engines take the same code here — PaddleOCR resolves
# "tr" to its multilingual PP-OCRv6 recogniser, EasyOCR loads Turkish and English
# from one Latin-script model — so the second language is nearly free either way.
_DEFAULT_OCR_LANGUAGES = ("tr", "en")
# Which engine reads a page. PaddleOCR is the default on measured recall: see
# :func:`paddleocr_engine` for the benchmark. EasyOCR remains fully supported and is
# used automatically when PaddleOCR is not installed or fails to initialise.
_DEFAULT_OCR_ENGINE = "paddleocr"
# Longest edge of the image handed to OCR. EasyOCR's cost is dominated by the CRAFT
# detector and scales with pixel count, while a 200-DPI A4 render carries more
# resolution than recognition needs. Redaction still happens at FULL resolution: only
# the OCR copy is downscaled, and the boxes it returns are scaled back up. 0 disables
# the downscale.
#
# Measured on one 1654x2339 sample page (11-core CPU, characters recognised in
# brackets — a proxy for recall):
#     1000 px  3.9s  [577]      1600 px   8.2s  [636]
#     1400 px  5.9s  [633]      2000 px  13.8s  [639]
#                               full     17.6s  [641]
# 1600 recovers essentially all the text for 60% of the 2000 px cost, so that is the
# default. Drop to 1400 to trade ~1% of characters for a third of the time; a
# CPU-constrained host (2 vCPU) is several times slower than these figures throughout.
_DEFAULT_OCR_MAX_EDGE_PX = 1600
# Keep every fragment by default. A dropped fragment is text the detector never sees,
# which can only ever cause UNDER-redaction, so the threshold defaults to off.
_DEFAULT_OCR_MIN_CONFIDENCE = 0.0
# EasyOCR's horizontal merge threshold. Its default (0.5) glues neighbouring boxes
# into one box per LINE, which forces every word position to be interpolated inside
# that box - and measurement showed the accumulated error leaves the first glyph of a
# value uncovered, i.e. a leak. 0.0 disables the merge, so each box is a word and its
# geometry is what the detector actually found. The line text is reassembled here
# instead (see _words_from_ocr), so nothing is lost but time: on the sample page,
# word boxes cost 8.1s against 6.8s for line boxes (90 fragments against 36) for
# identical recognised text. Correct geometry is worth 20%.
_DEFAULT_OCR_WIDTH_THS = 0.0
# Slack added on each side of an INTERPOLATED word box, in units of the fragment's
# mean character width. Only reached when a fragment still holds several words (a
# merged box, or an operator who raised OCR_WIDTH_THS). Uniform-width interpolation
# drifts by up to ~0.7 characters over a typical label prefix, measured against
# rendered text, so 1.25 covers it with margin: over-covering costs ink, while
# under-covering leaves PII on the page.
_WORD_BOX_SLACK_CHARS = 1.25


class RedactionMode(str, Enum):
    BOX = "box"    # opaque black rectangle (default, fully destroys content)
    BLUR = "blur"  # heavy Gaussian blur (visually softer, still irreversible)


class VisionPolicy(str, Enum):
    """When to invoke the vision model, independent of what it is asked for.

    ``AUTO`` is the production posture and the only one that weighs cost against
    need. The other two exist so the same document can be run down one path at a
    time and the outputs compared.

    * ``AUTO``   -- gate on need: no text layer, or an embedded photo-sized image. See
      :func:`vision_needed_upfront`.
    * ``ALWAYS`` -- scan every page regardless. Used by the VLM-only comparison mode,
      where skipping a clean text-layer page would leave nothing to measure.
    * ``NEVER``  -- do not scan at all. Used by the OCR-only comparison mode. Note this
      also means faces and signatures go unredacted, which is why it is a diagnostic
      setting and not a way to save time in production.
    """

    AUTO = "auto"
    ALWAYS = "always"
    NEVER = "never"


@dataclass
class Word:
    """A single OCR/PDF word with its pixel bbox and char offsets in page text."""

    text: str
    bbox: BBox
    start: int
    end: int
    # The recogniser's 0..1 score for the fragment this word came from. ``None`` means
    # "not applicable / exact": a PDF text layer is read, not guessed, so there is no
    # confidence to report and none should be invented. Downstream code must treat
    # None as high confidence, never as low, or every digital PDF would be sent for
    # VLM verification.
    confidence: Optional[float] = None


@dataclass
class Page:
    image: "object"          # PIL.Image.Image (typed loosely to avoid import)
    words: List[Word] = field(default_factory=list)
    text: str = ""
    # Where ``text``/``words`` came from: "text_layer" (the PDF's own), "ocr"
    # (PaddleOCR/EasyOCR over the page image), or "none" (neither was available).
    text_source: str = "none"
    # Does this page contain embedded raster image(s)? Set during PDF rasterization
    # from PyMuPDF's image list. It is the signal that keeps face/signature detection
    # alive on a page that ALSO has a perfectly good text layer: a born-digital PDF
    # with a scanned ID or a photo pasted into it has both, and the vision model is the
    # only thing in the pipeline that can find the face. Defaults False so a caller
    # constructing a Page by hand (tests) opts out rather than in.
    has_raster_images: bool = False
    # PDF pages: where the embedded images are placed (pixels of ``image``) and the
    # zoom the page was rendered at. None for an image upload.
    pictures: Optional["PdfPictures"] = None


@dataclass
class PdfPictures:
    """The embedded-image placements of one PDF page, in pixels of its rendering."""

    boxes: List[BBox]
    zoom: float


class OcrUnavailable(RuntimeError):
    """The OCR service could not read a page (unreachable, timed out, refused it,
    answered with an error, or the request was never sent because the image is over
    the size or pixel limit). The redactor turns it into :class:`PageUnverifiable`
    for that page: a page OCR could not read is never published as if it were clean.
    ``reason`` names the failure only, never page content.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class UnavailableOcrEngine:
    """Stands in when the remote OCR engine is not configured. Every call raises
    :class:`OcrUnavailable`, so every page without a text layer fails closed."""

    remote = True

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def __call__(self, page_image) -> List[OcrFragment]:
        raise OcrUnavailable(self.reason)


class PageUnverifiable(RuntimeError):
    """A page could not be examined at all, so it must not be published.

    Raised when the vision gate sent a page to the vision model (no text layer, an
    image upload, or an embedded photo-sized image) and a call failed or the page had
    more pictures than the per-page limit; when a visual finding carried no box; when the
    vision safety check is on and did not clear the redacted page; and when a page has
    no text layer, OCR read no words off it, AND the vision model did not run
    successfully on it (not configured, gated off, or the call failed).
    Such a page was not fully checked for PII; publishing it would be publishing a
    page that may be unredacted. The message carries the page number and the reason,
    never page content.
    """

    def __init__(self, page_index: int, reason: str) -> None:
        super().__init__(f"page {page_index + 1} could not be checked for PII: {reason}")
        self.page_index = page_index
        self.reason = reason


class PageLeakSuspected(PageUnverifiable):
    """The vision safety check did not clear a REDACTED page.

    Raised for a reported leak and for any answer that is not a schema-valid
    ``{"leak": false}``. ``types`` are the labels the model gave (possibly none);
    ``box`` is its optional fraction-box hint. The caller turns this into a review item.
    """

    def __init__(self, page_index: int, reason: str, types: Sequence[str] = (),
                 box: Optional[Tuple[float, float, float, float]] = None) -> None:
        super().__init__(page_index, reason)
        self.types = [str(t) for t in types]
        self.box = box


@dataclass
class RedactionResult:
    text: str                       # full document text (pages joined by blank line)
    entities: List[dict]            # PII entities with offsets into ``text``
    page_images: List["object"]     # redacted PIL images, one per page
    boxes_redacted: int             # total redaction boxes drawn
    pages_ocred: int = 0            # pages whose text came from OCR, not a text layer
    # Pages the vision model actually looked at. With the needs-based gating in
    # :func:`redact_document` this is usually FEWER than the page count, and the gap is
    # the whole point of the gate -- so it is reported rather than left to the logs.
    pages_vision_scanned: int = 0
    # Geometry actually burned in, per page, as ``{"box": [...], "blur": [...]}``.
    # Retained so an admin re-scan can rebuild the redacted rendition from the stored
    # ORIGINAL plus a few new boxes, instead of re-running a ~9s/page pipeline.
    page_boxes: List[Dict[str, List[BBox]]] = field(default_factory=list)
    # Outcome of the low-confidence VLM verification pass (Case 1). Counts only --
    # never raw values, since this is surfaced through the job status API.
    verification: Dict[str, int] = field(default_factory=dict)
    # One entry per redacted picture: {"page", "types", "description", "box"}. The
    # description is model text that can contain what the model read off the picture:
    # the orchestrator stores it only in a review item (masked) and never logs it.
    pictures: List[Dict[str, object]] = field(default_factory=list)
    # One entry per picture the vision model checked and found no personal data in:
    # {"page", "description", "box", "kind"} (kind: picture_candidates.KIND_*). Not redacted; the orchestrator adds a line for
    # it to the document text (through Layers 1, 2 and 3) and never logs it.
    described_pictures: List[Dict[str, object]] = field(default_factory=list)
    # Start offset of each page's text in ``text`` (pages are joined by a blank line),
    # so a caller can tell which page a part of the text came from.
    page_text_starts: List[int] = field(default_factory=list)
    # Where each page's text came from: "text_layer", "ocr" or "none" (same order).
    page_text_sources: List[str] = field(default_factory=list)
    # The text spans the low-confidence check cleared (dropped as not PII), one dict
    # per span: ``type``, ``text``, ``start``/``end`` (offsets into ``text``),
    # ``page`` and ``score`` (the detector score). Holds raw values: the orchestrator
    # writes them only to in-zone review items and never logs them.
    cleared_spans: List[Dict[str, object]] = field(default_factory=list)


# --------------------------------------------------------------------------
# Lazy dependency loaders
# --------------------------------------------------------------------------
def _load_pil():
    try:
        from PIL import Image, ImageDraw, ImageFilter

        return Image, ImageDraw, ImageFilter
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required for redaction (pip install pillow)."
        ) from exc


def _load_fitz():
    """Return the PyMuPDF module.

    PyMuPDF is imported under its own name; ``fitz``, the alias older distributions
    publish it under, is the fallback. PyMuPDF 2 warns that the alias is on its way out.
    """
    try:
        import pymupdf

        return pymupdf
    except ImportError:
        try:
            import fitz  # the alias of older PyMuPDF distributions

            return fitz
        except ImportError as exc:
            raise RuntimeError(
                "PyMuPDF is required to rasterize PDFs (pip install pymupdf)."
            ) from exc


# --------------------------------------------------------------------------
# OCR (PaddleOCR default / EasyOCR fallback, CPU) — the fast text path for pages
# with no text layer
# --------------------------------------------------------------------------
# One Reader per (languages, device). Constructing it loads the detection and
# recognition weights (~100 MB, downloaded to ~/.EasyOCR on first use) and takes
# seconds, so it is built once per process and reused for every page of every
# upload. Keyed rather than a single global so a caller can ask for another
# language set without discarding the cached one.
_ocr_readers: Dict[tuple, "object"] = {}


def easyocr_reader(languages: Optional[Sequence[str]] = None, gpu: bool = False, *,
                   easyocr_module=None):
    """Return a cached EasyOCR ``Reader``.

    ``easyocr_module`` is the imported ``easyocr`` package when the caller has
    already imported it (the engine selection does, to check it is installed).

    ``gpu`` is False by default and every caller in this system leaves it that way:
    the Backend tier is CPU-only, and asking EasyOCR for CUDA on a host without it
    costs a noisy warning and a fallback rather than an error, which is easy to miss.

    Imported lazily: EasyOCR pulls in torch, so a caller that never OCRs (a digital
    PDF, or the unit tests) neither imports nor pays for it.
    """
    langs = tuple(languages or _DEFAULT_OCR_LANGUAGES)
    key = (langs, bool(gpu))
    reader = _ocr_readers.get(key)
    if reader is None:
        if easyocr_module is None:
            try:
                import easyocr as easyocr_module
            except ImportError as exc:
                raise RuntimeError(
                    "easyocr is required to read a page with no text layer "
                    "(pip install easyocr torch)."
                ) from exc
        logger.info("Loading EasyOCR reader for %s (gpu=%s) ...", ",".join(langs), gpu)
        reader = easyocr_module.Reader(list(langs), gpu=bool(gpu))
        _ocr_readers[key] = reader
    return reader


def easyocr_engine(
    languages: Optional[Sequence[str]] = None,
    *,
    gpu: bool = False,
    max_edge_px: int = _DEFAULT_OCR_MAX_EDGE_PX,
    min_confidence: float = _DEFAULT_OCR_MIN_CONFIDENCE,
    width_ths: float = _DEFAULT_OCR_WIDTH_THS,
    easyocr_module=None,
) -> OcrEngine:
    """Build an :data:`OcrEngine` backed by EasyOCR.

    The returned callable takes a page image and returns ``(text, bbox)`` fragments
    in full-page pixel coordinates, so the caller never has to know that the image
    handed to the recogniser may have been downscaled first. ``easyocr_module`` is
    passed on to :func:`easyocr_reader`.
    """

    def run(page_image) -> List[OcrFragment]:
        reader = easyocr_reader(languages, gpu=gpu, easyocr_module=easyocr_module)
        image, inverse = _downscale(page_image, max_edge_px)
        # EasyOCR accepts raw image bytes and decodes them itself, so this needs no
        # numpy/OpenCV import here (they arrive as EasyOCR's own dependencies).
        # width_ths keeps boxes at word granularity - the geometry redaction is
        # applied from - rather than one merged box per line.
        results = reader.readtext(_png_bytes(image), width_ths=width_ths)
        fragments: List[OcrFragment] = []
        for result in results or []:
            # EasyOCR yields (quad_points, text, confidence); the quad is a rotated
            # box, so take its axis-aligned hull.
            if not isinstance(result, (list, tuple)) or len(result) < 2:
                continue
            points, text = result[0], result[1]
            confidence = float(result[2]) if len(result) > 2 else 1.0
            if min_confidence and confidence < min_confidence:
                continue
            try:
                xs = [float(p[0]) for p in points]
                ys = [float(p[1]) for p in points]
            except (TypeError, ValueError, IndexError):
                continue
            if not xs or not ys:
                continue
            fragments.append((
                str(text),
                (min(xs) * inverse, min(ys) * inverse,
                 max(xs) * inverse, max(ys) * inverse),
                confidence,
            ))
        return fragments

    return run


_paddle_readers: Dict[tuple, "object"] = {}


def paddleocr_reader(languages: Optional[Sequence[str]] = None, *, cpu_threads: int = 0,
                     enable_mkldnn: Optional[bool] = None, ocr_class=None):
    """Return a cached PaddleOCR pipeline for ``languages``.

    ``ocr_class`` is the imported ``paddleocr.PaddleOCR`` class when the caller has
    already imported it (the engine selection does, to check it is installed).

    Cached for the same reason the EasyOCR reader is: initialisation loads the
    detection and recognition weights, which is far more expensive than a page.

    PaddleOCR takes ONE language code, not a list, so the first entry wins and the
    rest are ignored — its recognisers are already multilingual (``tr`` resolves to
    the PP-OCRv6 multilingual model, which reads Turkish diacritics and ASCII alike).

    Settings:

    * ``enable_mkldnn`` (oneDNN). oneDNN is enabled; it is supported with paddlepaddle
      3.2.2, which this service pins (``scripts/pii-detect/ocr-requirements.txt``).
      ``None`` reads ``OCR_ENABLE_MKLDNN`` (default on; ``0`` turns it off). On the
      c7i.2xlarge a page takes about 3 s with oneDNN on (measured) and about 16 s
      with it off, with the same words.
    * ``cpu_threads`` > 0 sets paddle's CPU thread count; ``0`` leaves paddle's default.
    * The document-orientation, unwarping and textline-orientation sub-models are
      disabled. Pages reach here already upright from the PDF/image render, and each
      stage is another weight download plus per-page latency for no recall gain.
    """
    if enable_mkldnn is None:
        enable_mkldnn = _env_flag("OCR_ENABLE_MKLDNN", True)
    langs = tuple(languages or _DEFAULT_OCR_LANGUAGES)
    key = (langs, int(cpu_threads), bool(enable_mkldnn))
    reader = _paddle_readers.get(key)
    if reader is None:
        if ocr_class is None:
            try:
                from paddleocr import PaddleOCR as ocr_class
            except ImportError as exc:
                raise RuntimeError(
                    "paddleocr is required for the PaddleOCR engine "
                    "(pip install paddleocr paddlepaddle)."
                ) from exc
        lang = langs[0] if langs else "tr"
        logger.info("Loading PaddleOCR pipeline for %s (oneDNN %s) ...", lang,
                    "on" if enable_mkldnn else "off")
        kwargs = {
            "lang": lang,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "enable_mkldnn": bool(enable_mkldnn),
        }
        if cpu_threads > 0:
            kwargs["cpu_threads"] = int(cpu_threads)
        reader = ocr_class(**kwargs)
        _paddle_readers[key] = reader
    return reader


def paddleocr_engine(
    languages: Optional[Sequence[str]] = None,
    *,
    max_edge_px: int = _DEFAULT_OCR_MAX_EDGE_PX,
    min_confidence: float = _DEFAULT_OCR_MIN_CONFIDENCE,
    cpu_threads: int = 0,
    enable_mkldnn: Optional[bool] = None,
) -> OcrEngine:
    """Build an :data:`OcrEngine` backed by PaddleOCR (PP-OCRv6, CPU).

    Why this is the default
    -----------------------
    Benchmarked against EasyOCR on a synthetic Turkish patient table carrying 12 PII
    values (3 rows x name / TC Kimlik / phone / email), scored by the same harness,
    pinned to 2 vCPU to match the Backend host:

        engine                       recall   mean IoU   IoU>=0.5   warm
        EasyOCR (tr,en)              11/12      0.60      11/12     1.33s
        PaddleOCR PP-OCRv6 (tr)      12/12      0.73      12/12     6.50s

    EasyOCR's miss is not noise: it reads the digit ``1`` as lowercase ``l`` in phone
    numbers (``+90 532 111 2233`` -> ``+90 532 1l1 2233``), reproducibly, on both the
    ASCII and the diacritic version of the page. A phone number that OCR corrupts is a
    phone number the detector never sees and the redactor never covers, which is the
    exact failure this system exists to prevent. PaddleOCR also read every Turkish
    diacritic correctly (``Şeyma Çağlayan``, ``Iğdır Öztürk``, ``Gülşen Şahiner``).

    The redactor dispatches OCR and the Gemma vision call CONCURRENTLY, so a page costs
    about ``max(text path, vision)``. OCR on the PII-Detection host takes about 3 s per
    page on the c7i.2xlarge (measured, oneDNN on, 4 threads) and the vision call about
    9 s warm, so vision is the critical path:

        OCR ~3s + GLiNER  ||  vision ~9s (warm)  ->  page ~9s

    It is NOT free when the vision tier is disabled, because then OCR IS the critical
    path and the PaddleOCR-vs-EasyOCR difference is the whole per-page cost. That is one
    reason EasyOCR stays available as a fallback, and why OCR_ENGINE can pin it
    explicitly.
    """

    def run(page_image) -> List[OcrFragment]:
        reader = paddleocr_reader(languages, cpu_threads=cpu_threads,
                                  enable_mkldnn=enable_mkldnn)
        image, inverse = _downscale(page_image, max_edge_px)
        # PaddleOCR takes a path or an ndarray, not encoded bytes. Feeding the array
        # directly avoids a per-page PNG encode and temp file. BGR matches the
        # OpenCV convention its preprocessing assumes; for this content the channel
        # order is immaterial (verified identical output on RGB and BGR), but matching
        # the convention avoids a surprise on colour-sensitive pages.
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("numpy is required by the PaddleOCR engine.") from exc
        # A contiguous HxWx3 uint8 copy: every page reaches the predictor in the same
        # memory layout, whatever mode the image arrived in.
        array = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])

        fragments: List[OcrFragment] = []
        for page in reader.predict(array) or []:
            # 3.x returns per-image results carrying parallel arrays. Dict-like on
            # some versions, an object exposing .res on others.
            result = page if isinstance(page, dict) else getattr(page, "res", page)
            try:
                texts = result.get("rec_texts") or []
                scores = result.get("rec_scores") or []
                polys = result.get("rec_polys")
                if polys is None:
                    polys = result.get("dt_polys") or []
            except AttributeError:
                continue
            for index, text in enumerate(texts):
                confidence = float(scores[index]) if index < len(scores) else 1.0
                if min_confidence and confidence < min_confidence:
                    continue
                if index >= len(polys):
                    continue
                try:
                    xs = [float(point[0]) for point in polys[index]]
                    ys = [float(point[1]) for point in polys[index]]
                except (TypeError, ValueError, IndexError):
                    continue
                if not xs or not ys:
                    continue
                fragments.append((
                    str(text),
                    (min(xs) * inverse, min(ys) * inverse,
                     max(xs) * inverse, max(ys) * inverse),
                    confidence,
                ))
        return fragments

    return run


def default_ocr_engine(
    token_provider: Optional[Callable[[], Optional[str]]] = None,
) -> Optional[OcrEngine]:
    """Return the configured OCR engine, or ``None`` when OCR is switched off.

    Production reads pages through the OCR SERVICE on the PII-Detection host
    (PaddleOCR, ``lang='tr'``; see ``backend/ocr_service.py``). The Backend runs no OCR
    engine of its own and never falls back to one: when the service is not configured,
    the returned engine raises :class:`OcrUnavailable` on every call, so each page
    without a text layer fails as :class:`PageUnverifiable` instead of being published
    unread. A local engine exists only for unit tests and development, behind an
    explicit ``OCR_MODE=local``.

    Environment
    -----------
    OCR_ENABLED         ``0``/``false`` disables OCR entirely (default on). Pages with
                        no text layer then depend on the vision model alone.
    OCR_MODE            ``remote`` (default) or ``local`` (dev / unit tests only).
    OCR_SERVICE_URL     remote: base URL of the PII-Detection host's auth middleware,
                        e.g. ``http://<pii-detect IP>:8000`` (no path). The engine
                        POSTs page images to ``<url>/ocr`` with an M2M token carrying
                        the ``pii-firewall/inference`` scope (``token_provider``).
    OCR_SERVICE_TIMEOUT / OCR_SERVICE_MAX_CONCURRENCY / OCR_SERVICE_MAX_IMAGE_BYTES /
    OCR_SERVICE_MAX_PIXELS
                        remote: see :mod:`redactor.remote_ocr`.

    ``OCR_MODE=local`` reads the engine settings below, as the Backend did before the
    engine moved to the PII-Detection host (:func:`local_ocr_engine`).
    """
    if not _env_flag("OCR_ENABLED", True):
        logger.warning("OCR is disabled (OCR_ENABLED=0); pages without a text layer "
                       "will rely on the visual path only.")
        return None
    mode = (os.environ.get("OCR_MODE") or "remote").strip().lower()
    if mode == "local":
        logger.warning("OCR_MODE=local: running an OCR engine IN THIS PROCESS. This is "
                       "for unit tests and development only.")
        return local_ocr_engine()
    if mode != "remote":
        logger.error("Unknown OCR_MODE %r; every page without a text layer will fail.",
                     mode)
        return UnavailableOcrEngine("OCR_MODE is not 'remote' or 'local'")
    url = (os.environ.get("OCR_SERVICE_URL") or "").strip()
    if not url:
        logger.error("OCR_SERVICE_URL is not set; every page without a text layer will "
                     "fail as unverifiable.")
        return UnavailableOcrEngine("OCR_SERVICE_URL is not set")
    if token_provider is None:
        return UnavailableOcrEngine("no M2M token provider for the OCR service")
    from .remote_ocr import OcrConfigError, RemoteOcrEngine

    try:
        engine = RemoteOcrEngine(url, token_provider=token_provider)
    except OcrConfigError as exc:
        logger.error("OCR service configuration is invalid: %s (%s)", exc.public_message,
                     type(exc).__name__)
        return UnavailableOcrEngine("OCR service configuration is invalid")
    except ValueError as exc:
        logger.error("OCR service configuration is invalid (%s).", type(exc).__name__)
        return UnavailableOcrEngine("OCR service configuration is invalid")
    logger.info("OCR engine: remote OCR service %s.", engine.ocr_url)
    return engine


def local_ocr_engine() -> Optional[OcrEngine]:
    """Build an in-process OCR engine (``OCR_MODE=local``: unit tests and dev only).

    ``None`` means neither engine is installed: the pipeline then has only a PDF
    text layer to work from and logs any page it could not read. The Backend's
    production install carries neither engine (they run on the PII-Detection host).

    Environment
    -----------
    OCR_ENGINE          ``paddleocr`` (default) or ``easyocr``. An unknown value falls
                        back to the default with a warning.
    OCR_LANGUAGES       comma-separated language codes (default ``tr,en``). PaddleOCR
                        uses only the first; EasyOCR uses all of them.
    OCR_MAX_EDGE_PX     longest edge of the OCR copy of the page (default 1600).
    OCR_MIN_CONFIDENCE  drop fragments below this confidence (default 0.0 = keep all).
    OCR_WIDTH_THS       EasyOCR horizontal merge threshold (default 0.0 = word boxes).
    OCR_CPU_THREADS     PaddleOCR CPU thread count (default 0 = let paddle decide).
    OCR_ENABLE_MKLDNN   PaddleOCR oneDNN (default 1 = on; 0 = off).

    Engine selection
    ----------------
    PaddleOCR is preferred on measured recall (see :func:`paddleocr_engine`), but it
    is an optional dependency and its initialisation touches native code, so this
    NEVER lets that choice break a deploy: if PaddleOCR is missing or fails to build
    a pipeline, EasyOCR is used instead and the reason is logged. Only when both are
    unavailable does this return None, and even then a digital PDF still redacts
    correctly because it needs no OCR at all.
    """
    languages = [
        lang.strip() for lang in os.environ.get("OCR_LANGUAGES", "").split(",")
        if lang.strip()
    ] or list(_DEFAULT_OCR_LANGUAGES)
    max_edge_px = _env_int("OCR_MAX_EDGE_PX", _DEFAULT_OCR_MAX_EDGE_PX)
    min_confidence = _env_float("OCR_MIN_CONFIDENCE", _DEFAULT_OCR_MIN_CONFIDENCE)

    requested = (os.environ.get("OCR_ENGINE") or _DEFAULT_OCR_ENGINE).strip().lower()
    if requested not in ("paddleocr", "easyocr"):
        logger.warning("Unknown OCR_ENGINE %r; using %s.", requested, _DEFAULT_OCR_ENGINE)
        requested = _DEFAULT_OCR_ENGINE

    def build_easyocr() -> Optional[OcrEngine]:
        try:
            import easyocr
        except ImportError:
            logger.warning(
                "easyocr is not installed; pages without a text layer cannot be read. "
                "Install it (pip install easyocr torch) or set OCR_ENABLED=0 to "
                "silence this."
            )
            return None
        return easyocr_engine(
            languages,
            gpu=False,
            max_edge_px=max_edge_px,
            min_confidence=min_confidence,
            width_ths=_env_float("OCR_WIDTH_THS", _DEFAULT_OCR_WIDTH_THS),
            easyocr_module=easyocr,
        )

    def build_paddleocr() -> Optional[OcrEngine]:
        try:
            from paddleocr import PaddleOCR
        except ImportError:
            logger.warning(
                "paddleocr is not installed; falling back to EasyOCR (which scored "
                "11/12 vs 12/12 on the benchmark page). Install it with "
                "'pip install paddleocr paddlepaddle' to use the default engine."
            )
            return None
        engine = paddleocr_engine(
            languages,
            max_edge_px=max_edge_px,
            min_confidence=min_confidence,
            cpu_threads=_env_int("OCR_CPU_THREADS", 0),
        )
        # Build the pipeline NOW rather than on the first scanned page. Paddle's
        # initialisation reaches into native code and may download weights, and a
        # failure here is recoverable (fall back to EasyOCR) whereas the same failure
        # mid-upload is not.
        try:
            paddleocr_reader(languages, cpu_threads=_env_int("OCR_CPU_THREADS", 0),
                             ocr_class=PaddleOCR)
        except _ENGINE_ERRORS as exc:  # an init failure must be survivable
            logger.warning(
                "PaddleOCR is installed but its pipeline failed to initialise; "
                "falling back to EasyOCR (%s).", type(exc).__name__,
            )
            return None
        return engine

    builders = {"paddleocr": build_paddleocr, "easyocr": build_easyocr}
    other = "easyocr" if requested == "paddleocr" else "paddleocr"

    engine = builders[requested]()
    if engine is not None:
        logger.info("OCR engine: %s (languages=%s).", requested, ",".join(languages))
        return engine
    engine = builders[other]()
    if engine is not None:
        logger.warning("OCR engine %s unavailable; using %s instead.", requested, other)
        return engine
    logger.warning(
        "Neither PaddleOCR nor EasyOCR is usable; pages without a text layer cannot "
        "be read. Digital PDFs are unaffected."
    )
    return None


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _downscale(image, max_edge_px: int):
    """Return ``(image, inverse_scale)``, shrinking ``image`` to ``max_edge_px``.

    ``inverse_scale`` maps a coordinate in the returned image back to the original,
    so geometry derived from the small copy can be applied to the full-size page.
    """
    longest = max(image.width, image.height)
    if not max_edge_px or longest <= max_edge_px:
        return image, 1.0
    scale = max_edge_px / float(longest)
    resized = image.resize(
        (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    )
    return resized, 1.0 / scale


def _fragment_parts(fragment: OcrFragment) -> Tuple[str, BBox, Optional[float]]:
    """Unpack a 2- or 3-element OCR fragment into ``(text, bbox, confidence)``."""
    text, bbox = fragment[0], fragment[1]
    confidence: Optional[float] = None
    # The slice is empty for a 2-element fragment and holds the score otherwise.
    for score in fragment[2:3]:
        try:
            confidence = float(score)
        except (TypeError, ValueError):
            confidence = None
    return text, bbox, confidence


def _words_from_ocr(fragments: Sequence[OcrFragment]) -> Tuple[List[Word], str]:
    """Turn OCR fragments into ``(words, page_text)`` with consistent offsets.

    Fragments are put in reading order first, because the joined text is what the
    text detector sees and a name split across a column break reads as nonsense in
    detection order. Fragments on one visual line are joined with a space and lines
    with a line break, so the page text keeps the page's lines the way a text layer
    does: a label and its value stay on their line, and the values of neighbouring
    fields do not run together. Both joiners are one character, so word offsets are
    the same either way.
    """
    words: List[Word] = []
    parts: List[str] = []
    cursor = 0
    previous_line: Optional[int] = None
    for line, fragment in _reading_order_lines(fragments):
        raw_text, bbox, confidence = _fragment_parts(fragment)
        # Collapse internal whitespace so the offsets computed below match the text
        # that ends up in ``page_text``.
        text = " ".join(str(raw_text).split())
        if not text:
            continue
        if parts:
            parts.append("\n" if line != previous_line else " ")
        previous_line = line
        words.extend(_split_fragment(text, bbox, cursor, confidence))
        parts.append(text)
        cursor += len(text) + 1  # account for the one-character joiner
    return words, "".join(parts)


def _reading_order(fragments: Sequence[OcrFragment]) -> List[OcrFragment]:
    """Sort fragments top-to-bottom, then left-to-right within a line."""
    return [fragment for _line, fragment in _reading_order_lines(fragments)]


def _reading_order_lines(fragments: Sequence[OcrFragment]) -> List[Tuple[int, OcrFragment]]:
    """``(line, fragment)`` sorted top-to-bottom, then left-to-right within a line.

    Fragments on the same visual line rarely share an exact y, so they are bucketed
    into bands of roughly one line height before sorting horizontally; ``line`` is the
    band.
    """
    usable = [f for f in fragments if f and len(f) >= 2 and f[1] and len(f[1]) >= 4]
    if not usable:
        return []
    heights = sorted(max(1.0, float(f[1][3]) - float(f[1][1])) for f in usable)
    band = max(1.0, heights[len(heights) // 2] * 0.6)

    def line_of(fragment: OcrFragment) -> int:
        bbox = fragment[1]
        return int(((float(bbox[1]) + float(bbox[3])) / 2.0) // band)

    return sorted(((line_of(f), f) for f in usable), key=lambda item: (item[0], float(item[1][1][0])))


def _split_fragment(
    text: str, bbox: BBox, cursor: int, confidence: Optional[float] = None
) -> List[Word]:
    """Split one OCR fragment into word-level :class:`Word` entries.

    With ``width_ths=0`` a fragment is normally a single word and its box is used
    verbatim. When a fragment does hold several words, each word's box is interpolated
    from its character offsets assuming uniform character width. That assumption
    drifts - a label prefix of narrow glyphs pushes the estimate to the right, which
    once left the first letter of a redacted name visible - so
    :data:`_WORD_BOX_SLACK_CHARS` of slack is added on each side, bounded by the
    fragment. Over-covering costs ink; under-covering is a leak.
    """
    x0, y0, x1, y1 = (float(v) for v in bbox)
    span = max(0.0, x1 - x0)
    per_char = span / len(text) if text else 0.0
    slack = per_char * _WORD_BOX_SLACK_CHARS
    words: List[Word] = []
    for match in re.finditer(r"\S+", text):
        if per_char and (match.start() or match.end() != len(text)):
            word_x0 = max(x0, x0 + match.start() * per_char - slack)
            word_x1 = min(x1, x0 + match.end() * per_char + slack)
        else:
            # The fragment IS this word (the common case with word-level boxes), or
            # its box is degenerate: use the box exactly as OCR reported it.
            word_x0, word_x1 = x0, x1
        words.append(
            Word(
                text=match.group(0),
                bbox=(word_x0, y0, word_x1, y1),
                start=cursor + match.start(),
                end=cursor + match.end(),
                confidence=confidence,
            )
        )
    return words


# --------------------------------------------------------------------------
# Rasterization
# --------------------------------------------------------------------------
def rasterize(data: bytes, content_type: Optional[str], dpi: int = 200) -> List[Page]:
    """Rasterize an upload into a list of :class:`Page` objects."""
    is_pdf = (content_type or "").lower().find("pdf") != -1 or data[:5] == _PDF_MAGIC
    if is_pdf:
        return _rasterize_pdf(data, dpi)
    return [_rasterize_image(data)]


def _rasterize_pdf(data: bytes, dpi: int) -> List[Page]:
    fitz = _load_fitz()
    Image, _, _ = _load_pil()
    zoom = dpi / 72.0  # PDF user space is 72 units/inch
    matrix = fitz.Matrix(zoom, zoom)

    pages: List[Page] = []
    with fitz.open(stream=data, filetype="pdf") as document:
        for page in document:
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)

            # Does the page embed raster image(s) big enough to hide a face or a
            # signature? Cheap (an xref list, no decoding) and it is what lets the
            # vision model be skipped on a pure-text page WITHOUT also skipping it on a
            # text-layer page that has a photo or a scanned signature pasted in.
            #
            # The SIZE FILTER matters as much as the check. Nearly every real form
            # carries a letterhead logo, a rule or an icon, and counting those as
            # "might contain a face" would make the gate fire on essentially every page
            # -- costing ~92s each and giving back none of the saving. Only images at
            # least _MIN_FACE_IMAGE_PX on both sides are counted.
            #
            # get_images() is wrapped because it is the kind of call that raises on a
            # damaged xref, and a page that merely fails this probe is treated as
            # "might have images" -- the safe direction.
            try:
                has_images = any(
                    int(img[2]) >= _MIN_FACE_IMAGE_PX and int(img[3]) >= _MIN_FACE_IMAGE_PX
                    for img in page.get_images(full=True)
                )
            except (RuntimeError, ValueError, TypeError, KeyError, IndexError,
                    fitz.mupdf.FzErrorBase):  # a probe failure must not fail the page
                logger.warning(
                    "Could not list images on a PDF page; assuming it has some so the "
                    "vision path is not skipped."
                )
                has_images = True

            # Native words: (x0, y0, x1, y1, "word", block_no, line_no, word_no)
            raw_words = page.get_text("words")
            if raw_words:
                words, text = _build_page_text(
                    sorted(raw_words, key=lambda w: (w[5], w[6], w[7])), zoom
                )
                source = "text_layer"
            else:
                # Scanned page: no text layer, so the text and its geometry have to
                # come from OCR. That happens in redact_document, which owns the OCR
                # engine; rasterization stays free of heavy dependencies.
                logger.info("PDF page has no text layer; OCR will be used.")
                words, text, source = [], "", "none"

            # Where the embedded images sit: the picture candidates of a page with a
            # text layer. A page without one is treated as a raster page instead (a
            # scan is one page-sized image; its pictures are found in the pixels).
            pictures = None
            if source == "text_layer":
                from redactor.picture_candidates import pdf_picture_boxes

                try:
                    pictures = PdfPictures(
                        [tuple(float(v) for v in b) for b in pdf_picture_boxes(page, zoom)],
                        zoom)
                except (RuntimeError, ValueError, TypeError, KeyError, IndexError,
                        fitz.mupdf.FzErrorBase):  # find pictures in the rendered page
                    logger.warning("Could not read image placements on a PDF page; its "
                                   "pictures are found in the rendered page instead.")
                    pictures = None

            pages.append(Page(image=image, words=words, text=text, text_source=source,
                              has_raster_images=has_images, pictures=pictures))
    return pages


def _build_page_text(raw_words, zoom: float) -> Tuple[List[Word], str]:
    """Turn text-layer words into ``(words, page_text)`` with consistent offsets.

    Words on one text line (same block and line number) are joined with a space and
    lines with a line break, so a field label and its value stay on their own line
    (``Name: PATIENT TEST``) and the values of neighbouring fields do not run together;
    OCR text is joined the same way (:func:`_words_from_ocr`). Both joiners are one
    character, so word offsets are the same either way.
    """
    words: List[Word] = []
    parts: List[str] = []
    cursor = 0
    previous_line = None
    for x0, y0, x1, y1, token, *rest in raw_words:
        token = str(token)
        if not token:
            continue
        line = tuple(rest[:2]) if len(rest) >= 2 else None
        if parts:
            parts.append("\n" if line is not None and line != previous_line else " ")
        previous_line = line
        start = cursor
        end = start + len(token)
        words.append(
            Word(
                text=token,
                bbox=(x0 * zoom, y0 * zoom, x1 * zoom, y1 * zoom),
                start=start,
                end=end,
            )
        )
        parts.append(token)
        cursor = end + 1  # account for the one-character joiner
    return words, "".join(parts)


def _rasterize_image(data: bytes) -> Page:
    """A bare image has no text layer: its text and geometry come from OCR."""
    Image, _, _ = _load_pil()
    image = Image.open(io.BytesIO(data)).convert("RGB")
    return Page(image=image, words=[], text="", text_source="none")


# --------------------------------------------------------------------------
# Entity -> box mapping and redaction
# --------------------------------------------------------------------------
def map_entities_to_boxes(words: Sequence[Word], entities: Sequence[dict]) -> List[BBox]:
    """Return the bounding boxes of every word overlapping any PII entity span."""
    boxes: List[BBox] = []
    for entity in entities:
        start, end = entity.get("start"), entity.get("end")
        if start is None or end is None:
            continue
        for word in words:
            if word.end > start and word.start < end:  # half-open overlap
                boxes.append(word.bbox)
    return boxes


# What a type's IMAGE action (BOX / BLUR / IGNORE, ``rules.image_action``) asks for on a
# PAGE IMAGE. Only these three are drawable: the image is pixels. The orchestrator maps
# the image action onto one of them before we get here (see
# ``orchestrator.entity_policy.image_treatment``). ``skip`` is IGNORE.
TREATMENT_BOX = "box"
TREATMENT_BLUR = "blur"
TREATMENT_SKIP = "skip"

# Resolves a detected entity type to one of the three treatments above. Injected by
# the orchestrator (which owns the Rules DB and the canonical taxonomy) so this module
# stays free of any policy-storage dependency, matching how ``detector`` and
# ``visual_detector`` are supplied.
PolicyResolver = Callable[[str], str]


def _treatment_for(
    entity_type: object, policy_resolver: Optional[PolicyResolver]
) -> str:
    """Resolve one entity type to ``box`` / ``blur`` / ``skip``.

    With no resolver, preserves the historical behaviour exactly: the visual
    categories blur and everything else is boxed. A resolver that raises is treated as
    "no opinion" and falls back to that same default, so a Rules DB outage degrades to
    full redaction rather than to an unredacted page.
    """
    etype = str(entity_type or "").upper()
    if policy_resolver is not None:
        try:
            treatment = policy_resolver(etype)
        except _LOOKUP_ERRORS as exc:  # fail safe toward redacting
            logger.error(
                "Policy lookup failed for %s; falling back to the default treatment (%s).",
                etype, type(exc).__name__,
            )
        else:
            if treatment in (TREATMENT_BOX, TREATMENT_BLUR, TREATMENT_SKIP):
                return treatment
            logger.warning(
                "Policy resolver returned %r for %s; using the default treatment.",
                treatment, etype,
            )
    return TREATMENT_BLUR if etype in _BLUR_TYPES else TREATMENT_BOX


def partition_entity_boxes(
    words: Sequence[Word],
    entities: Sequence[dict],
    policy_resolver: Optional[PolicyResolver] = None,
) -> Tuple[List[BBox], List[BBox], int]:
    """Split text-entity word boxes into ``(box, blur, skipped_count)`` by policy.

    Per ENTITY rather than per page, so one document can box a TC Kimlik, blur a
    signature the vision path reported as text, and leave a city name alone.
    """
    box_boxes: List[BBox] = []
    blur_boxes: List[BBox] = []
    skipped = 0
    for entity in entities:
        start, end = entity.get("start"), entity.get("end")
        if start is None or end is None:
            continue
        treatment = _treatment_for(entity.get("type"), policy_resolver)
        if treatment == TREATMENT_SKIP:
            skipped += 1
            continue
        target = blur_boxes if treatment == TREATMENT_BLUR else box_boxes
        for word in words:
            if word.end > start and word.start < end:  # half-open overlap
                target.append(word.bbox)
    return box_boxes, blur_boxes, skipped


# Blur strength: the Gaussian radius grows with the blurred area, so a large photo is
# blurred as strongly as a small one. At a tenth of the shorter side, no facial
# feature of a face filling the box can be made out (measured on a headshot rendered
# at 120x160 and 600x800: a fixed 12 px left the eyes, nose and mouth readable at
# 600x800, and the Layer 3 image check passed it).
BLUR_MIN_RADIUS = 12
BLUR_RADIUS_FRACTION = 0.10


def blur_radius(box: Sequence[float]) -> int:
    """The Gaussian radius for a blurred ``box`` (x0, y0, x1, y1) in pixels."""
    short_side = max(0.0, min(float(box[2]) - float(box[0]), float(box[3]) - float(box[1])))
    return max(BLUR_MIN_RADIUS, int(math.ceil(BLUR_RADIUS_FRACTION * short_side)))


def apply_redaction(image, boxes: Sequence[BBox], mode: RedactionMode = RedactionMode.BOX):
    """Return a copy of ``image`` with ``boxes`` irreversibly redacted."""
    Image, ImageDraw, ImageFilter = _load_pil()
    if not boxes:
        return image

    canvas = image.convert("RGB")
    if mode == RedactionMode.BLUR:
        for box in boxes:
            clamped = _clamp(canvas, box)
            if clamped:
                region = canvas.crop(clamped).filter(
                    ImageFilter.GaussianBlur(radius=blur_radius(clamped)))
                canvas.paste(region, clamped)
    else:  # RedactionMode.BOX
        draw = ImageDraw.Draw(canvas)
        for box in boxes:
            clamped = _clamp(canvas, box)
            if clamped:
                draw.rectangle(clamped, fill=(0, 0, 0))
    return canvas


def _clamp(image, box: BBox, pad: int = 1) -> Optional[Tuple[int, int, int, int]]:
    width, height = image.size
    x0 = max(0, int(box[0]) - pad)
    y0 = max(0, int(box[1]) - pad)
    x1 = min(width, int(box[2]) + pad)
    y1 = min(height, int(box[3]) + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


# --------------------------------------------------------------------------
# Multimodal (vision) helpers — locate values from an image detector on the page
# --------------------------------------------------------------------------
def _png_bytes(image) -> bytes:
    """Serialize a PIL page image to PNG bytes for the image detector."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _boundary_regex(value: str) -> "re.Pattern[str]":
    """Word-boundary-aware matcher for ``value`` (mirrors the tokenizer's rule)."""
    escaped = re.escape(value)
    prefix = r"(?<!\w)" if (value[:1].isalnum() or value[:1] == "_") else ""
    suffix = r"(?!\w)" if (value[-1:].isalnum() or value[-1:] == "_") else ""
    return re.compile(prefix + escaped + suffix)


def _locate_values(
    text: str, findings: Sequence[dict], used: List[Tuple[int, int]]
) -> List[dict]:
    """Map verbatim PII values to non-overlapping offsets in ``text``, skipping spans
    already in ``used`` (mutated as spans are claimed).

    Longest values first so a short value that is a substring of a longer one cannot
    steal its span. Values absent from the page text are dropped — they cannot be
    mapped to a word box for redaction. Each located span carries the finding's
    ``type`` and, when the finding has them, its ``raw_type`` and ``score``, so the
    low-confidence check (:func:`verify_low_confidence_entities`) and
    ``orchestrator.span_guard`` see it exactly as they see the finding.
    """
    located: List[dict] = []
    for item in sorted(findings, key=lambda d: len(str(d.get("text", ""))), reverse=True):
        value = str(item.get("text", "")).strip()
        if not value:
            continue
        carried = {key: item[key] for key in ("raw_type", "score")
                   if item.get(key) is not None}
        for match in _boundary_regex(value).finditer(text):
            start, end = match.start(), match.end()
            if all(end <= us or start >= ue for us, ue in used):
                located.append(
                    {"type": str(item.get("type", "OTHER")), "text": value,
                     "start": start, "end": end, **carried}
                )
                used.append((start, end))
    return located


# --------------------------------------------------------------------------
# Calling the vision model
# --------------------------------------------------------------------------
def _call_visual_detector_checked(
    visual_detector: VisualDetector, image, index: int,
    pictures: Optional[PdfPictures] = None,
) -> Tuple[List[dict], bool, str]:
    """Run ``visual_detector``, absorbing the errors a vision call raises. Returns
    ``(findings, succeeded, failure reason)``.

    Runs off the main thread so the model call overlaps OCR, so it reports
    a failure instead of raising it. ``succeeded`` is what lets :func:`redact_document`
    tell "the model looked and found nothing" from "the model never looked": a page
    the gate sent to vision is unverifiable when the call failed (see
    :class:`PageUnverifiable`). The reason names the failure only (a timeout, too
    many pictures), never page content or model output.
    """
    from redactor.visual_pii import VisionUnavailable

    try:
        findings = [dict(v) for v in visual_detector(image, pictures)]
        return [f for f in findings if not f.get("described")], True, ""
    except VisionUnavailable as exc:
        logger.warning("Visual detection on page %d did not give a usable answer: %s.",
                       index, exc.public_message)
        return [], False, exc.public_message
    except _LOOKUP_ERRORS as exc:  # reported to the caller as succeeded=False
        logger.warning("Visual detection on page %d failed (%s).", index,
                       type(exc).__name__)
        return [], False, f"the vision model call failed ({type(exc).__name__})"


def _call_visual_detector(visual_detector: VisualDetector, image, index: int,
                          pictures: Optional[PdfPictures] = None) -> List[dict]:
    """:func:`_call_visual_detector_checked` without the success flag."""
    return _call_visual_detector_checked(visual_detector, image, index, pictures)[0]


# Smallest embedded image (pixels, both sides) that is treated as possibly containing a
# face or a handwritten signature, and therefore as a reason to run the vision model on
# a page that already has a good text layer.
#
# This is a TRADEOFF, and it is the one setting here that can cost coverage. Too high
# and a small ID photo goes unscanned; too low and every letterhead logo, divider rule
# and icon adds a vision call to a page that needed nothing. 64 px is chosen
# because a face below roughly that size is not recognisable to a person either -- so
# what would be lost is a face that is already not identifiable -- while logos and rules
# in real Turkish healthcare/telecom forms sit well under it.
#
# Raise it to cut latency further on image-heavy documents; drop it to 0 to disable the
# filter entirely and scan any page carrying any image at all (the most conservative
# posture, at the cost of the saving on most real documents).
_MIN_FACE_IMAGE_PX = 64


def _unplaced_visual(visual: Sequence[dict]) -> List[str]:
    """Types of the visual findings that carry no usable box."""
    out: List[str] = []
    for item in visual:
        boxes = [b for b in (item.get("boxes") or []) if b and len(b) == 4]
        if not boxes:
            out.append(str(item.get("type") or "OTHER"))
    return out


def _visual_treatment(item: Mapping[str, object],
                      policy_resolver: Optional[PolicyResolver]) -> str:
    """How a visual finding is drawn: an unreadable picture answer carries its own
    treatment (a black box); everything else follows the image action of its type."""
    treatment = item.get("treatment")
    if treatment:
        return str(treatment)
    return _treatment_for(item.get("type"), policy_resolver)


def redacted_picture_boxes(visual: Sequence[Mapping[str, object]],
                           policy_resolver: Optional[PolicyResolver] = None) -> List[BBox]:
    """The boxes of the pictures that are redacted whole (blurred or boxed) on a page.

    These are exactly the visual boxes drawn on the page: a picture whose type has an
    'ignore' image action is not redacted and is not returned. The redactions of
    pictures found twice (an image upload checked as a region and as the whole image)
    are all returned; together they cover the same pixels as the merged pictures of
    ``orchestrator.picture_refs.distinct_redacted``. A malformed box is left out, so
    it can never hide a word.
    """
    boxes: List[BBox] = []
    for item in visual:
        if _visual_treatment(item, policy_resolver) == TREATMENT_SKIP:
            continue
        for box in item.get("boxes") or []:  # type: ignore[union-attr]
            try:
                boxes.append(to_bbox(box))
            except (TypeError, ValueError):
                continue
    return boxes


def _inside(word: BBox, cover: BBox) -> bool:
    """True when the whole word box lies inside ``cover`` (edges included)."""
    return (cover[0] <= word[0] and cover[1] <= word[1]
            and word[2] <= cover[2] and word[3] <= cover[3])


def words_outside_pictures(words: Sequence[Word], text: str,
                           covers: Sequence[BBox]) -> Tuple[List[Word], str, int]:
    """``(words, text, dropped)``: the page's words and text without the words that
    lie inside a redacted picture.

    A word is dropped only when its WHOLE box lies inside one redacted picture box,
    so no word with a visible part ever leaves the page text: a word that straddles a
    picture edge stays and is checked (and boxed when it is PII) like any other. The
    kept words keep their order, their boxes and their confidence; the text is
    rebuilt from them with the joiner the page text had between them (a line break
    when any lay between them, otherwise a space), and offsets index the new text.
    When nothing is dropped the inputs are returned unchanged.
    """
    if not covers or not words:
        return list(words), text, 0
    keep = [not any(_inside(word.bbox, cover) for cover in covers) for word in words]
    dropped = keep.count(False)
    if not dropped:
        return list(words), text, 0
    kept: List[Word] = []
    parts: List[str] = []
    cursor = 0
    previous_end: Optional[int] = None
    for word, keep_it in zip(words, keep):
        if not keep_it:
            continue
        token = text[word.start:word.end] or word.text
        if previous_end is not None:
            parts.append("\n" if "\n" in text[previous_end:word.start] else " ")
            cursor += 1
        kept.append(Word(text=word.text, bbox=word.bbox, start=cursor,
                         end=cursor + len(token), confidence=word.confidence))
        parts.append(token)
        cursor += len(token)
        previous_end = word.end
    return kept, "".join(parts), dropped


# --------------------------------------------------------------------------
# Cross-page consistency
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Confidence + VLM verification of LOW-CONFIDENCE detections (Case 1)
# --------------------------------------------------------------------------
# The text path is fast and usually right, but it is not uniformly confident. Two
# measured signals are available per detection:
#
#   OCR confidence     the recogniser's own score for the fragment a word came from.
#                      Real and well-calibrated enough to act on. ``None`` for a PDF
#                      text layer, which is read rather than guessed.
#   detector score     ``entity["score"]``, when the text detector supplies one. The
#                      GLiNER detector (orchestrator/gliner_detector.py) reports one
#                      per span. Absent (a span from the vision path or the cross-page
#                      sweep) is treated as confident, never as shaky: the alternative
#                      would route every page of every digital PDF through the VLM.
#
# When either signal is below its threshold the span is not redacted on the text
# path's word alone: the page region around it is cropped and shown to the VLM, which
# is asked a narrow yes/no question about that crop. A confirmed span is redacted; a
# span the VLM explicitly rejects is dropped as a false positive.
#
# DIRECTION OF RISK. This pass can only ever REMOVE redactions, so it is the one place
# in the pipeline where a mistake leaves PII visible rather than over-redacting. It
# is therefore fail-CLOSED at every step: no verifier, a verifier that raises, a
# timeout, an unparseable answer, or any answer that is not an explicit rejection all
# leave the span redacted. Only a clear "no" drops it.
#
# Some spans are never shown to the verifier at all and always stay redacted: a value
# that passes a checksum (TC Kimlik, TR IBAN, VKN, a Luhn-valid card number), a span
# from a deterministic detector (the Turkish patterns or a custom pattern), and a
# span whose type defaults to BLOCK (national IDs, financial values, credentials,
# health records). The rule is orchestrator.span_guard.model_review_barred.
RegionVerifier = Callable[["object", dict], Optional[bool]]

# Below these, a detection is treated as shaky enough to be worth a VLM opinion.
# 0.8 for OCR: on the benchmark page every correctly-read PII value scored >= 0.95
# while the one EasyOCR corrupted scored 0.57, so the gap is wide and 0.8 sits in it.
# Measured on a degraded (blurred/noisy/small-type) page, the values that fell through
# the gate scored 0.63-0.64 while the ones above it sat at 0.86-0.90.
_DEFAULT_VERIFY_OCR_CONFIDENCE = 0.8
_DEFAULT_VERIFY_DETECTOR_CONFIDENCE = 0.7
# Pixels of context included around the span. A bare word crop is often unreadable to
# a VLM out of context ("1234567890" could be anything); a little surrounding label
# text is what lets it answer the question at all.
_DEFAULT_VERIFY_PAD_PX = 24
# Hard cap on verification calls per page.
#
# This is a LATENCY bound. A small crop does NOT make the call cheap on the CPU-only
# VL host, because image encode and prefill dominate, and the calls of one page are
# made one after the other.
#
# Without a cap, a badly scanned page where most spans are shaky would multiply that
# out to tens of minutes and look indistinguishable from a hung job. Spans past the cap
# are KEPT and redacted unverified -- the fail-closed direction -- so the only thing
# lost is the chance to drop a false positive.
_DEFAULT_VERIFY_MAX_PER_PAGE = 8


def _review_barred(entity: dict) -> Optional[str]:
    """Why no model may clear ``entity`` (orchestrator.span_guard), or None.

    Imported here rather than at the top of the module: the OCR host ships this file
    without the orchestrator package and never runs the verification pass, while the
    Backend, which does, has both on its import path.
    """
    from orchestrator.span_guard import model_review_barred

    return model_review_barred(entity)


def _words_covering(words: Sequence[Word], entity: dict) -> List[Word]:
    """The words whose char span overlaps ``entity``'s span."""
    start, end = entity.get("start"), entity.get("end")
    if not isinstance(start, int) or not isinstance(end, int):
        return []
    return [w for w in words if w.end > start and w.start < end]


def entity_confidence(words: Sequence[Word], entity: dict) -> Dict[str, Optional[float]]:
    """Return ``{"ocr": float|None, "detector": float|None}`` for one entity.

    The OCR figure is the MINIMUM over the words the span covers, not the mean: a
    value is only as trustworthy as its worst-read character run, and averaging lets
    one confident word hide a garbled neighbour.
    """
    scores = [w.confidence for w in _words_covering(words, entity)
              if w.confidence is not None]
    return {"ocr": min(scores) if scores else None, "detector": _detector_score(entity)}


def _detector_score(entity: Mapping) -> Optional[float]:
    """The detector's ``score`` of ``entity`` as a float, or None when it has none."""
    score = entity.get("score")
    try:
        return float(score) if score is not None else None
    except (TypeError, ValueError):
        return None


def annotate_confidence(words: Sequence[Word], entities: Sequence[dict]) -> List[dict]:
    """Attach a ``confidence`` block to every entity (in place on copies)."""
    out: List[dict] = []
    for entity in entities:
        annotated = dict(entity)
        annotated["confidence"] = entity_confidence(words, entity)
        out.append(annotated)
    return out


def is_low_confidence(
    confidence: Dict[str, Optional[float]],
    *,
    ocr_threshold: float = _DEFAULT_VERIFY_OCR_CONFIDENCE,
    detector_threshold: float = _DEFAULT_VERIFY_DETECTOR_CONFIDENCE,
) -> bool:
    """True when EITHER available signal is below its threshold.

    ``None`` never counts as low. See the module note above: a missing signal means
    "not measurable here", and treating that as suspicion would send every
    text-layer page to the VLM for no benefit.
    """
    ocr = confidence.get("ocr")
    detector = confidence.get("detector")
    if ocr is not None and ocr < ocr_threshold:
        return True
    if detector is not None and detector < detector_threshold:
        return True
    return False


def _span_bbox(words: Sequence[Word], entity: dict) -> Optional[BBox]:
    """Union of the boxes of the words an entity covers."""
    covering = _words_covering(words, entity)
    if not covering:
        return None
    return (
        min(w.bbox[0] for w in covering),
        min(w.bbox[1] for w in covering),
        max(w.bbox[2] for w in covering),
        max(w.bbox[3] for w in covering),
    )


def verify_low_confidence_entities(
    page: Page,
    entities: Sequence[dict],
    verifier: Optional[RegionVerifier],
    *,
    ocr_threshold: float = _DEFAULT_VERIFY_OCR_CONFIDENCE,
    detector_threshold: float = _DEFAULT_VERIFY_DETECTOR_CONFIDENCE,
    pad_px: int = _DEFAULT_VERIFY_PAD_PX,
    max_per_page: int = _DEFAULT_VERIFY_MAX_PER_PAGE,
    page_index: int = 0,
    cleared: Optional[List[dict]] = None,
) -> Tuple[List[dict], Dict[str, int]]:
    """Second-opinion the shaky detections on one page. Returns ``(kept, stats)``.

    Every span the checker clears is also appended to ``cleared`` (when given), so
    the caller can record it for an administrator to confirm or turn into a rule.

    Every entity is returned annotated with its ``confidence``. Only entities that
    are low-confidence, locatable on the page and not barred from model review
    (:func:`_review_barred`) are sent to ``verifier``, and only an explicit ``False``
    drops one. A barred span is kept with ``verification`` set to
    ``kept_<reason>`` and counted in ``stats["protected"]``. At most
    ``max_per_page`` calls are made; see :data:`_DEFAULT_VERIFY_MAX_PER_PAGE` for why
    that bound exists.
    """
    annotated = annotate_confidence(page.words, entities)
    stats = {"checked": 0, "confirmed": 0, "rejected": 0, "indeterminate": 0,
             "low_confidence": 0, "budget_skipped": 0, "protected": 0}
    if verifier is None:
        return annotated, stats

    kept: List[dict] = []
    protected: Dict[str, int] = {}
    for entity in annotated:
        confidence = entity.get("confidence") or {}
        if not is_low_confidence(confidence, ocr_threshold=ocr_threshold,
                                 detector_threshold=detector_threshold):
            kept.append(entity)
            continue
        stats["low_confidence"] += 1

        barred = _review_barred(entity)
        if barred:
            # Never shown to the model: it stays redacted whatever the model would say.
            entity["verification"] = f"kept_{barred}"
            stats["protected"] += 1
            protected[barred] = protected.get(barred, 0) + 1
            kept.append(entity)
            continue

        if max_per_page and stats["checked"] >= max_per_page:
            # Out of budget. Keep it redacted, unverified.
            entity["verification"] = "budget_skipped"
            stats["budget_skipped"] += 1
            kept.append(entity)
            continue

        bbox = _span_bbox(page.words, entity)
        if bbox is None:
            # Nothing to crop, so nothing to show the VLM. Keep it (fail closed).
            entity["verification"] = "unlocatable"
            kept.append(entity)
            continue

        crop_box = _clamp(page.image, (bbox[0] - pad_px, bbox[1] - pad_px,
                                       bbox[2] + pad_px, bbox[3] + pad_px), pad=0)
        if crop_box is None:
            entity["verification"] = "unlocatable"
            kept.append(entity)
            continue

        stats["checked"] += 1
        try:
            region = page.image.convert("RGB").crop(crop_box)
            answer = verifier(region, {
                "type": entity.get("type"),
                "text": entity.get("text"),
                "bbox": list(bbox),
                "confidence": confidence,
                "page": page_index,
            })
        except _LOOKUP_ERRORS as exc:  # a failing verifier must not strip redactions
            logger.error(
                "Low-confidence verification raised for a %s span on page %d; keeping "
                "the redaction (fail closed) (%s).", entity.get("type"), page_index,
                type(exc).__name__,
            )
            entity["verification"] = "error"
            stats["indeterminate"] += 1
            kept.append(entity)
            continue

        if answer is False:
            stats["rejected"] += 1
            entity["verification"] = "rejected"
            logger.info(
                "VLM rejected a low-confidence %s span on page %d (ocr=%s detector=%s); "
                "dropping it as a false positive.",
                entity.get("type"), page_index, confidence.get("ocr"),
                confidence.get("detector"),
            )
            if cleared is not None:
                cleared.append(dict(entity))
            continue  # dropped -> not redacted

        if answer is True:
            stats["confirmed"] += 1
            entity["verification"] = "confirmed"
        else:
            stats["indeterminate"] += 1
            entity["verification"] = "indeterminate"
        kept.append(entity)

    if stats["protected"]:
        logger.info(
            "Page %d: %d low-confidence span(s) kept redacted without a model check "
            "(%s).", page_index, stats["protected"],
            ", ".join(f"{reason} {count}" for reason, count in sorted(protected.items())),
        )
    if stats["low_confidence"]:
        logger.info(
            "Page %d low-confidence verification: %d flagged, %d kept without a check, "
            "%d checked, %d confirmed, %d rejected, %d indeterminate, %d over budget "
            "(all kept except rejected).",
            page_index, stats["low_confidence"], stats["protected"], stats["checked"],
            stats["confirmed"], stats["rejected"], stats["indeterminate"],
            stats["budget_skipped"],
        )
    return kept, stats


def rebuild_redaction(
    data: bytes,
    content_type: Optional[str],
    page_boxes: Sequence[Mapping[str, Sequence[Sequence[float]]]],
    mode: RedactionMode = RedactionMode.BOX,
    dpi: int = 200,
) -> Tuple[List["object"], int]:
    """Re-render the ORIGINAL document with a known set of boxes. No detection.

    This is the second half of the admin re-scan loop (Case 2). Redaction is a pure
    function of (original pixels, boxes), so once the geometry from the first run is
    known, adding boxes for a leak an admin spotted does NOT require re-running
    detection -- which matters because that costs ~9s per page, most of it the
    vision model. Re-rasterising and re-drawing is a couple of seconds.

    Rebuilding from the ORIGINAL rather than drawing onto the previous redacted
    rendition is deliberate: the original is the only artifact that has not already
    been through a lossy raster/serialise cycle, so quality does not degrade with each
    re-scan, and a box drawn in the wrong place on one pass cannot be inherited
    forever.

    Returns ``(page_images, boxes_drawn)``.
    """
    pages = rasterize(data, content_type, dpi=dpi)
    images: List[object] = []
    drawn = 0
    for index, page in enumerate(pages):
        geometry = page_boxes[index] if index < len(page_boxes) else {}
        box_list = [to_bbox(b) for b in (geometry.get("box") or [])]
        blur_list = [to_bbox(b) for b in (geometry.get("blur") or [])]
        canvas = page.image
        if box_list:
            canvas = apply_redaction(canvas, box_list, mode)
        if blur_list:
            canvas = apply_redaction(canvas, blur_list, RedactionMode.BLUR)
        images.append(canvas)
        drawn += len(box_list) + len(blur_list)
    return images, drawn


def rescan_region(
    data: bytes,
    content_type: Optional[str],
    page_index: int,
    visual_detector: VisualDetector,
    region: Optional[BBox] = None,
    dpi: int = 200,
) -> Tuple[List[dict], List[BBox]]:
    """Re-scan one page (or one region of it) with the vision model.

    The first half of the admin re-scan loop (Case 2): an admin has found PII that
    leaked through, so the ORIGINAL page (or the area they flagged) goes through the
    picture path again: pictures are found in its pixels and each is classified for
    visual PII only (faces, signatures, stamps, medical images). A crop is treated as
    a raster page, so the picture-finding parameters apply at its own scale.

    ``region`` is in the coordinate space of the rasterised page at ``dpi``, matching
    the boxes reported by the first run. Findings come back translated into that same
    full-page space, so they can be unioned with the stored geometry directly.

    Returns ``(findings, boxes)``.
    """
    pages = rasterize(data, content_type, dpi=dpi)
    if not pages:
        return [], []
    if page_index < 0 or page_index >= len(pages):
        raise IndexError(f"page {page_index} out of range (document has {len(pages)})")
    page = pages[page_index]

    offset_x, offset_y = 0.0, 0.0
    target = page.image
    if region is not None:
        clamped = _clamp(page.image, to_bbox(region), pad=0)
        if clamped is None:
            raise ValueError(f"region {list(region)} does not intersect the page")
        target = page.image.convert("RGB").crop(clamped)
        offset_x, offset_y = float(clamped[0]), float(clamped[1])

    findings = list(_call_visual_detector(visual_detector, target, page_index,
                                          page.pictures if region is None else None))

    boxes: List[BBox] = []
    for item in findings:
        translated: List[BBox] = []
        for box in item.get("boxes") or []:
            try:
                x0, y0, x1, y1 = (float(v) for v in box)
            except (TypeError, ValueError):
                continue
            translated.append((x0 + offset_x, y0 + offset_y, x1 + offset_x, y1 + offset_y))
        item["boxes"] = [list(b) for b in translated]
        boxes.extend(translated)
    return findings, boxes


# --------------------------------------------------------------------------
# Which pages actually need the vision model
# --------------------------------------------------------------------------
# Picture classification costs one vision call per candidate picture (1.6-6 s per page
# measured on the CPU-only VL host), and it looks only for faces, signatures, stamps
# and medical images. A page can hold those only when it is an image (no text layer: a
# scan, a photo, an image upload) or when it embeds a raster image at least
# _MIN_FACE_IMAGE_PX on both sides. Both are known straight from rasterization, so the
# work is dispatched BEFORE OCR and overlaps the text path. A text-layer page with no
# such image gets no vision call at all.
def vision_needed_upfront(page: Page) -> Optional[str]:
    """Reason this page may hold visual PII and needs the vision model, or None.

    ``has_raster_images`` keeps face and signature coverage on born-digital documents:
    a PDF can carry a good text layer AND a photo or a scanned signature pasted into it.
    The text path cannot see either; the vision model is the only thing that can.
    """
    if not page.text.strip() or not page.words:
        return "no text layer (scanned/image page)"
    if page.has_raster_images:
        return "page embeds raster image(s): only vision can find a face or signature"
    return None


def _collect_known_pii_values(all_page_entities: Sequence[Sequence[dict]]) -> List[dict]:
    """De-dupe the verbatim PII values detected across *all* pages.

    Medical reports repeat patient identifiers in per-page headers/footers, but a
    detector may flag such a value on only some pages (its output varies across
    near-identical pages). Collecting every distinct value the detector *did* flag
    lets :func:`redact_document` re-apply it on the pages it was missed on.

    Only values in the detector's output are collected, which is after the Layer 1
    plausibility filters (``orchestrator.layer1_filters``) have dropped gene symbols,
    role words and accreditation numbers; no new patterns are inferred.

    One record per value (case-insensitive) with ``type``, ``text`` and, when known,
    ``raw_type`` and ``score``. A copy is then checked by
    :func:`verify_low_confidence_entities` like the span it was copied from:

    * ``score`` is the highest score any occurrence of the value has. A value no
      occurrence scored stays without one, as the occurrences are (a span without a
      score is never low-confidence, see :func:`is_low_confidence`).
    * ``type`` and ``raw_type`` come from a deterministic occurrence when there is one
      (``orchestrator.span_guard.from_deterministic_detector``), so the copy stays
      exempt from the model check; otherwise from the highest-scored occurrence.
      Ties go to the first occurrence.
    """
    grouped: Dict[str, List[dict]] = {}
    for page_entities in all_page_entities:
        for ent in page_entities:
            key = str(ent.get("text", "")).strip().lower()
            if key:
                grouped.setdefault(key, []).append(ent)

    known: List[dict] = []
    for occurrences in grouped.values():
        best = max(occurrences, key=_known_value_rank)
        record = {"type": best.get("type", "OTHER"), "text": best["text"]}
        if best.get("raw_type"):
            record["raw_type"] = best["raw_type"]
        scores = [score for score in (_detector_score(o) for o in occurrences)
                  if score is not None]
        if scores:
            record["score"] = max(scores)
        known.append(record)
    return known


def _known_value_rank(entity: Mapping) -> Tuple[bool, float]:
    """Order occurrences of one value: deterministic first, then by score.

    ``span_guard`` is imported here for the reason given in :func:`_review_barred`.
    """
    from orchestrator.span_guard import from_deterministic_detector

    score = _detector_score(entity)
    return from_deterministic_detector(entity), score if score is not None else -1.0


# --------------------------------------------------------------------------
# Top-level pipeline
# --------------------------------------------------------------------------
def redact_document(
    data: bytes,
    content_type: Optional[str],
    detector: Detector,
    mode: RedactionMode = RedactionMode.BOX,
    dpi: int = 200,
    visual_detector: Optional[VisualDetector] = None,
    ocr: Optional[OcrEngine] = None,
    region_verifier: Optional[RegionVerifier] = None,
    verify_ocr_threshold: float = _DEFAULT_VERIFY_OCR_CONFIDENCE,
    verify_detector_threshold: float = _DEFAULT_VERIFY_DETECTOR_CONFIDENCE,
    verify_max_per_page: int = _DEFAULT_VERIFY_MAX_PER_PAGE,
    vision_policy: VisionPolicy = VisionPolicy.AUTO,
    policy_resolver: Optional[PolicyResolver] = None,
    safety_checker: Optional[SafetyChecker] = None,
    vision_page_concurrency: int = 1,
    progress: Optional[ProgressCallback] = None,
) -> RedactionResult:
    """Rasterize, detect PII per page, redact, and aggregate results.

    Geometry comes from two independent sources and the page is redacted with the
    union of both:

    * TEXT PII - ``detector`` (GLiNER plus the pattern rules) over the page's text,
      mapped to word boxes. The text is the PDF's own layer when it has one, otherwise
      ``ocr`` reads it off the page image. This is the only source of text PII.
    * VISUAL PII - ``visual_detector``: the pictures on the page, each classified by
      the vision model for faces, signatures, stamps and medical images and redacted
      whole. Nothing else can see these.

    ``policy_resolver`` decides, per entity TYPE, whether a finding is boxed, blurred
    or left alone. It is injected by the orchestrator, which owns the Rules DB and the
    canonical taxonomy; passing ``None`` blurs the visual categories and boxes
    everything else. Only three outcomes are expressible on an image -- a policy of
    "mask" or "pseudonymize" is collapsed to a box by the caller. Those two policies
    differ on the EXTRACTED TEXT instead.

    Visual detection runs only on pages that may hold visual PII (see
    :func:`vision_needed_upfront`): no text layer, or an embedded raster image at least
    :data:`_MIN_FACE_IMAGE_PX` on both sides. It is dispatched before OCR, so it runs
    concurrently with the text path and the page costs about
    ``max(ocr, vision) + detect``: the text detector runs after the page's visual
    detection is joined, because the words inside pictures that are redacted whole
    are left out of the page text first (see below). ``vision_policy`` overrides that
    gate wholesale (see
    :class:`VisionPolicy`), which is what the OCR-only / VLM-only comparison modes use.
    ``vision_page_concurrency`` (at least 1) is how many pages' visual detection runs at
    once: page ``i`` and the next ``vision_page_concurrency - 1`` pages are dispatched
    before page ``i`` is joined. With 1, each page's detection starts when that page's
    turn comes, one page at a time. Pages are always joined, checked and assembled in
    page order, so every rule below applies page by page exactly as with 1.

    Fail closed. A page is not published (:class:`PageUnverifiable`) when:

    * the gate sent it to the vision model and a call failed, or it had more pictures
      than the per-page limit (an unreadable answer does not fail the page: the whole
      picture is redacted);
    * a visual finding carries no box;
    * it has no text layer, OCR read nothing, and no vision call succeeded on it;
    * ``safety_checker`` is set and did not clear the REDACTED page (see below).

    ``safety_checker`` (optional, admin setting "Vision safety check") is called with
    every page AFTER redaction -- the redacted image, never the original -- and returns
    a :class:`~redactor.visual_pii.SafetyVerdict`. Only ``clean`` publishes the page; a
    reported leak raises :class:`PageLeakSuspected`, any other answer or a failed call
    raises :class:`PageUnverifiable`. It runs on every page, text-layer pages included.
    It can fail a page but never removes a redaction. The picture path only adds
    redactions, so neither of them can clear a text span.

    ``region_verifier`` is the span checker: a second opinion from a model on the text
    path's own LOW-CONFIDENCE spans (see :func:`verify_low_confidence_entities`). It
    finds nothing new -- it can only drop a span the text path proposed, only on an
    explicit rejection, and never a span barred from model review
    (``orchestrator.span_guard``). Each checked span costs one more model call, hence
    ``verify_max_per_page``.

    ``progress`` (optional, see :data:`ProgressCallback`) is called with
    ``("reading", 1, 1)`` once the document is rasterized, with ``("text", n, pages)``
    after each page's text path and with ``("pictures", n, pages)`` each time a page's
    visual detection finishes or a page is found to need none. ``n`` counts finished
    pages, so with ``vision_page_concurrency`` above 1 it still only grows; the picture
    calls report from the worker that ran them. An error raised by ``progress`` is
    logged by class name and does not end the redaction.

    Entity offsets are relative to the joined full-document ``text``. Visual entities
    have no offsets and carry ``"boxes"`` instead. Picture descriptions are returned
    only in :attr:`RedactionResult.pictures`.

    Text inside a picture that is redacted whole is not page text. A word whose box
    lies entirely inside the box of a picture that is blurred or boxed (an unreadable
    answer's black box included) is covered on the published page, so it is left out
    of the page's words and text before the text detector runs (see
    :func:`words_outside_pictures`): it is in neither ``text`` nor ``entities``, and
    so never reaches Layers 1, 2 or 3. This applies to OCR text and to a PDF text
    layer alike. Words partly outside every redacted picture, words on pages without
    redacted pictures and words inside pictures left unredacted stay.
    """
    pages = rasterize(data, content_type, dpi=dpi)
    _notify_progress(progress, "reading", 1, 1)

    # Pages whose picture work is finished. Counted under a lock because a page's
    # visual detection finishes on a worker thread; the callback is called with the
    # lock held so the counts reach it in increasing order.
    pictures_lock = threading.Lock()
    pictures_done = [0]

    def picture_page_done() -> None:
        with pictures_lock:
            pictures_done[0] += 1
            _notify_progress(progress, "pictures", pictures_done[0], len(pages))

    def on_visual_done(done: "Future[Tuple[List[dict], bool, str, float]]") -> None:
        if not done.cancelled():
            picture_page_done()

    # --- Pass 1: per-page detection (collect entities per page) ---
    per_page_entities: List[List[dict]] = []
    per_page_visual: List[List[dict]] = []
    per_page_described: List[List[dict]] = []
    pages_ocred = 0
    pages_vision_scanned = 0

    # The visual detection of a page runs on a worker, so model time overlaps the OCR +
    # detection this thread is doing anyway. ``vision_page_concurrency`` workers: the
    # visual detection of up to that many pages runs at once. A page's picture calls are
    # blocking HTTP requests to the VL host, one after the other or, with
    # VISION_PICTURE_CONCURRENCY above 1, several at once (redactor.visual_pii); the
    # vision client caps the calls in flight for the whole process.
    executor = None
    page_workers = max(1, int(vision_page_concurrency))
    if visual_detector is not None and vision_policy is not VisionPolicy.NEVER:
        from concurrent.futures import ThreadPoolExecutor

        executor = ThreadPoolExecutor(max_workers=page_workers, thread_name_prefix="pii-vision")
    elif visual_detector is not None:
        logger.info(
            "Vision policy is NEVER: the model will not be called on any page "
            "(faces and signatures will NOT be redacted)."
        )

    futures: Dict[int, "Future[Tuple[List[dict], bool, str, float]]"] = {}
    reasons: Dict[int, Optional[str]] = {}
    dispatched = 0

    def dispatch(index: int) -> None:
        """Decide and start the visual detection of page ``index`` (this thread).

        Only pages that may hold visual PII get it. ``load()`` forces PIL's lazy pixel
        decode to happen on this thread rather than racing with the worker.
        """
        page = pages[index]
        reason: Optional[str] = None
        if executor is not None:
            if vision_policy is VisionPolicy.ALWAYS:
                reason = "vision policy is ALWAYS (comparison mode)"
            else:
                reason = vision_needed_upfront(page)
        reasons[index] = reason
        if executor is not None and reason:
            loader = getattr(page.image, "load", None)
            if callable(loader):
                loader()
            logger.info("Page %d: dispatching visual detection (%s).", index, reason)
            futures[index] = executor.submit(_timed_visual_call, visual_detector,
                                             page.image, index, page.pictures)
            futures[index].add_done_callback(on_visual_done)
            return
        if executor is not None:
            logger.info(
                "Page %d: skipping visual detection (text layer present, no "
                "embedded image at or above %d px).", index, _MIN_FACE_IMAGE_PX,
            )
        # A page with no visual detection has no picture work left.
        picture_page_done()

    try:
        for index, page in enumerate(pages):
            page_started = time.time()

            # Dispatch the slow path FIRST, for this page and the next
            # ``page_workers - 1``, so it overlaps OCR (and the other pages' detection).
            while dispatched < min(len(pages), index + page_workers):
                dispatch(dispatched)
                dispatched += 1
            future = futures.pop(index, None)
            vision_reason = reasons.get(index)

            # OCR only where it is needed. A native text layer is exact, free and gives
            # tighter word boxes than OCR, so it wins whenever it exists.
            if ocr is not None and not page.words:
                started = time.time()
                try:
                    fragments = list(ocr(page.image))
                except OcrUnavailable as exc:
                    # Fail closed: the OCR service is the text path for this page,
                    # and a vision pass alone does not make it verifiable.
                    raise PageUnverifiable(
                        index, f"it has no text layer and the OCR service could not "
                        f"read it ({exc.reason})") from exc
                except _ENGINE_ERRORS as exc:  # a local (dev) engine failure
                    logger.error(
                        "OCR failed on page %d; this page has no text to detect PII in (%s).",
                        index, type(exc).__name__,
                    )
                    fragments = []
                if fragments:
                    page.words, page.text = _words_from_ocr(fragments)
                    page.text_source = "ocr"
                    pages_ocred += 1
                    logger.info(
                        "OCR read page %d in %.2fs: %d fragment(s), %d word(s), %d chars.",
                        index, time.time() - started, len(fragments), len(page.words),
                        len(page.text),
                    )
                else:
                    logger.warning("OCR found no text on page %d.", index)

            text_path_done = time.time()

            # Join the vision call. Everything above overlapped with it. It is joined
            # before the text detector runs, because the words inside pictures that
            # are redacted whole are left out of the page text (below).
            visual: List[dict] = []
            described: List[dict] = []
            vision_ok = False
            failure = ""
            if future is not None:
                visual, vision_ok, failure, seconds, described = future.result()
                pages_vision_scanned += 1
                logger.info(
                    "Page %d: picture classification ran in %.1fs (%s): %s.",
                    index, seconds, "ok" if vision_ok else "failed",
                    _visual_counts(visual),
                )
                logger.info(
                    "Page %d: text read in %.1fs, then %.1fs waiting for visual "
                    "detection.", index, text_path_done - page_started,
                    time.time() - text_path_done,
                )

            # No fail-open when vision was needed. The gate sends a page to the vision
            # model only when it may hold visual PII the text path cannot see. If that
            # call failed, publishing the page with text-only redaction would publish
            # what was never checked.
            if vision_reason and not vision_ok:
                why = (f"the vision model was needed ({vision_reason}) but the "
                       f"vision model call failed ({failure or 'no answer'})")
                logger.warning("Page %d fails as unverifiable: %s.", index, why)
                raise PageUnverifiable(index, why)

            # Every visual finding is a whole picture with its box; one without a box
            # is a detector contract violation and leaves the page unverifiable.
            unplaced = _unplaced_visual(visual)
            if unplaced:
                why = (f"the visual detector returned {len(unplaced)} finding(s) "
                       f"({', '.join(sorted(set(unplaced)))}) without a box")
                logger.warning("Page %d fails as unverifiable: %s.", index, why)
                raise PageUnverifiable(index, why)

            # No fail-open on an unreadable page. With no text layer and nothing from
            # OCR the text path found no text, so only a successful vision call can
            # vouch for the page.
            if not page.text.strip() and not vision_ok:
                if visual_detector is None:
                    why = "it has no text layer, OCR read no text, and no vision model is configured"
                elif executor is None:
                    why = "it has no text layer, OCR read no text, and vision is turned off for this upload"
                else:
                    why = "it has no text layer, OCR read no text, and the vision model call failed"
                logger.warning("Page %d fails as unverifiable: %s.", index, why)
                raise PageUnverifiable(index, why)

            # Text read inside a picture that is redacted whole (blurred, or boxed,
            # including the black box of an unreadable answer) is covered on the
            # published page, so it is not page text: the detector, the document
            # text and Layers 2 and 3 never see it. Text outside those pictures, and
            # text inside pictures left unredacted, stays.
            page.words, page.text, hidden = words_outside_pictures(
                page.words, page.text, redacted_picture_boxes(visual, policy_resolver))
            if hidden:
                logger.info(
                    "Page %d: %d word(s) inside redacted pictures left out of the page "
                    "text (%d word(s) kept).", index, hidden, len(page.words),
                )

            entities: List[dict] = []
            if page.text.strip():
                entities = [
                    {**dict(entity), "source": page.text_source}
                    for entity in detector(page.text)
                ]
            logger.info("Page %d took %.1fs.", index, time.time() - page_started)
            _notify_progress(progress, "text", index + 1, len(pages))

            if not entities and not visual:
                logger.info(
                    "Page %d yielded no PII from either path (text source: %s).",
                    index, page.text_source,
                )

            per_page_entities.append(entities)
            per_page_visual.append(visual)
            per_page_described.append(described)
    finally:
        # A page that fails ends the document: detection not yet started is
        # cancelled, and running detection ends before this returns.
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    # --- Pass 2: cross-page consistency enforcement ---
    # Collect every distinct PII value found on ANY page, then re-locate each on the
    # pages where the detector missed it (covers repeated header/footer identifiers).
    # A copy carries the value's type, raw_type and score, so Pass 3 checks it like
    # the span it was copied from (see _collect_known_pii_values).
    known_pii = _collect_known_pii_values(per_page_entities)
    if known_pii:
        for index, page in enumerate(pages):
            if not page.text.strip():
                continue
            existing_entities = per_page_entities[index]
            used = [
                (e["start"], e["end"])
                for e in existing_entities
                if isinstance(e.get("start"), int) and isinstance(e.get("end"), int)
            ]
            # Locate known PII values not already claimed on this page (non-overlapping).
            additional = _locate_values(page.text, known_pii, used)
            if additional:
                logger.info(
                    "Cross-page consistency: found %d additional PII occurrence(s) on page %d.",
                    len(additional), index,
                )
                per_page_entities[index] = existing_entities + [
                    {**e, "source": "cross_page"} for e in additional
                ]

    # --- Pass 3: low-confidence verification, redaction + aggregation ---
    text_parts: List[str] = []
    all_entities: List[dict] = []
    redacted_images: List[object] = []
    page_boxes: List[Dict[str, List[BBox]]] = []
    pictures: List[Dict[str, object]] = []
    described_pictures: List[Dict[str, object]] = []
    verification_totals: Dict[str, int] = {
        "checked": 0, "confirmed": 0, "rejected": 0, "indeterminate": 0,
        "low_confidence": 0, "budget_skipped": 0, "protected": 0,
    }
    total_boxes = 0
    base = 0  # running char offset of the current page within the full text
    page_text_starts: List[int] = []
    page_text_sources: List[str] = []
    cleared_spans: List[Dict[str, object]] = []

    for index, page in enumerate(pages):
        entities = per_page_entities[index]
        visual = per_page_visual[index]

        # Second-opinion the shaky spans BEFORE any geometry is computed, so a
        # rejected one never reaches the canvas. Runs last among the detection stages
        # so it sees everything the page accumulated: detector spans and cross-page
        # re-locations. Annotates confidence on all of them either way, which is what
        # the job status surfaces.
        page_cleared: List[dict] = []
        entities, page_verification = verify_low_confidence_entities(
            page, entities, region_verifier,
            ocr_threshold=verify_ocr_threshold,
            detector_threshold=verify_detector_threshold,
            max_per_page=verify_max_per_page,
            page_index=index,
            cleared=page_cleared,
        )
        for span in page_cleared:
            start, end = span.get("start"), span.get("end")
            if not isinstance(start, int) or not isinstance(end, int):
                continue
            cleared_spans.append({
                "type": span.get("type"), "text": span.get("text") or page.text[start:end],
                "start": start + base, "end": end + base, "page": index,
                "score": (span.get("confidence") or {}).get("detector"),
            })
        per_page_entities[index] = entities
        for key, value in page_verification.items():
            verification_totals[key] = verification_totals.get(key, 0) + value

        # Word geometry (text layer or OCR) and visual geometry (the model's boxes) are
        # independent: redact the union. Both are split by the PER-TYPE POLICY
        # (``policy_resolver``) into an opaque box, a blur, or nothing at all, so a face
        # is blurred while a TC Kimlik is boxed and a city name is left alone -- in the
        # same pass.
        box_boxes, blur_boxes, skipped_text = partition_entity_boxes(
            page.words, entities, policy_resolver
        )
        skipped_visual = 0
        for item in visual:
            treatment = _visual_treatment(item, policy_resolver)
            if treatment == TREATMENT_SKIP:
                skipped_visual += 1
                continue
            target = blur_boxes if treatment == TREATMENT_BLUR else box_boxes
            for box in item.get("boxes") or []:
                target.append(to_bbox(box))

        if skipped_text or skipped_visual:
            # An IGNORE policy is the one case where a DETECTED span is deliberately
            # left readable, so it is logged rather than silently dropped: this is the
            # line an auditor will want when asking why a value survived.
            logger.info(
                "Page %d: %d text and %d visual finding(s) left unredacted by an "
                "'ignore' policy.",
                index, skipped_text, skipped_visual,
            )

        canvas = page.image
        if box_boxes:
            canvas = apply_redaction(canvas, box_boxes, mode)
        if blur_boxes:
            canvas = apply_redaction(canvas, blur_boxes, RedactionMode.BLUR)

        # Optional safety check on what would be published: the REDACTED canvas.
        if safety_checker is not None:
            _run_safety_check(safety_checker, canvas, index)

        redacted_images.append(canvas)
        total_boxes += len(box_boxes) + len(blur_boxes)
        # Kept so an admin re-scan can rebuild this rendition from the stored original
        # plus whatever the re-scan adds, without re-running detection.
        page_boxes.append({
            "box": [to_bbox(b) for b in box_boxes],
            "blur": [to_bbox(b) for b in blur_boxes],
        })

        for entity in entities:
            shifted = dict(entity)
            if isinstance(shifted.get("start"), int):
                shifted["start"] += base
            if isinstance(shifted.get("end"), int):
                shifted["end"] += base
            shifted["page"] = index
            all_entities.append(shifted)

        # Visual findings have no offsets into the document text - there may be no
        # text at all - so they are reported with their page and geometry instead.
        # The description stays out of the entities (they reach the job status).
        by_picture: Dict[object, Dict[str, object]] = {}
        # The same list objects as each by_picture entry's "types", typed for appends.
        picture_types: Dict[object, List[str]] = {}
        for item in visual:
            all_entities.append({
                "type": item.get("type", "OTHER"),
                "text": "",
                "page": index,
                "source": "vision",
                "boxes": [list(b) for b in (item.get("boxes") or [])],
            })
            key = item.get("picture", id(item))
            if key not in by_picture:
                picture_types[key] = []
                by_picture[key] = {
                    "page": index, "types": picture_types[key],
                    "description": item.get("description"),
                    "box": list((item.get("boxes") or [[]])[0]),
                }
            picture_types[key].append(str(item.get("type") or "OTHER"))
        pictures.extend(by_picture.values())
        for item in per_page_described[index]:
            described_pictures.append({
                "page": index, "description": item.get("description"),
                "box": list((item.get("boxes") or [[]])[0]), "kind": item.get("kind"),
            })

        page_text_starts.append(base)
        page_text_sources.append(str(getattr(page, "text_source", "") or ""))
        text_parts.append(page.text)
        base += len(page.text) + 2  # blank-line joiner below

    return RedactionResult(
        text="\n\n".join(text_parts),
        entities=all_entities,
        page_images=redacted_images,
        boxes_redacted=total_boxes,
        pages_ocred=pages_ocred,
        pages_vision_scanned=pages_vision_scanned,
        page_boxes=page_boxes,
        verification=verification_totals,
        pictures=pictures,
        described_pictures=described_pictures,
        page_text_starts=page_text_starts,
        page_text_sources=page_text_sources,
        cleared_spans=cleared_spans,
    )


def _timed_visual_call(visual_detector: VisualDetector, image, index: int,
                       pictures: Optional[PdfPictures] = None,
                       ) -> Tuple[List[dict], bool, str, float, List[dict]]:
    """The checked call, timed, with the described (not redacted) pictures apart:
    ``(findings, ok, failure, seconds, described)``."""
    started = time.time()
    described: List[dict] = []

    def keep_described(page_image, page_pictures=None):
        found = [dict(v) for v in visual_detector(page_image, page_pictures)]
        described.extend(f for f in found if f.get("described"))
        return found

    findings, ok, failure = _call_visual_detector_checked(keep_described, image, index,
                                                          pictures)
    return findings, ok, failure, time.time() - started, described if ok else []


def _visual_counts(visual: Sequence[dict]) -> str:
    from redactor.visual_pii import type_counts

    return type_counts([str(item.get("type") or "OTHER") for item in visual])


def _run_safety_check(safety_checker: "SafetyChecker", canvas, index: int) -> None:
    """Run the safety check on one REDACTED page; raise unless it is clean."""
    from redactor.visual_pii import VisionUnavailable, type_counts

    started = time.time()
    # Fail the page, never publish it unchecked: VisionUnavailable and the listed
    # errors by the except clauses, an error of any other type by the finally clause.
    checked = False
    try:
        verdict = safety_checker(canvas)
        checked = True
    except VisionUnavailable as exc:
        checked = True
        logger.warning("Page %d fails as unverifiable: the vision safety check is on and "
                       "its call failed (%s).", index, exc.public_message)
        raise PageUnverifiable(
            index, f"the vision safety check is on and its call failed ({exc.public_message})"
        ) from exc
    except _LOOKUP_ERRORS as exc:
        checked = True
        why = f"the vision safety check is on and its call failed ({type(exc).__name__})"
        logger.warning("Page %d fails as unverifiable: %s.", index, why)
        raise PageUnverifiable(index, why) from exc
    finally:
        if not checked:
            error = sys.exc_info()[1]
            why = f"the vision safety check is on and its call failed ({type(error).__name__})"
            logger.warning("Page %d fails as unverifiable: %s.", index, why)
            raise PageUnverifiable(index, why) from error
    seconds = time.time() - started
    clean = bool(getattr(verdict, "clean", False))
    types = [str(t) for t in (getattr(verdict, "types", None) or [])]
    logger.info("Page %d: safety check prompt ran in %.1fs: %s (%s).", index, seconds,
                "clean" if clean else "not clean", type_counts(types))
    if clean:
        return
    reason = str(getattr(verdict, "reason", "") or "the safety check did not clear the page")
    if reason == "the safety check reported a leak":
        why = (f"the vision safety check found personal data still visible on the "
               f"redacted page ({', '.join(sorted(set(types))) or 'type not given'})")
        logger.warning("Page %d fails as unverifiable: %s.", index, why)
        raise PageLeakSuspected(index, why, types, getattr(verdict, "box", None))
    why = f"the vision safety check did not clear the page: {reason}"
    logger.warning("Page %d fails as unverifiable: %s.", index, why)
    raise PageLeakSuspected(index, why, types, getattr(verdict, "box", None))
