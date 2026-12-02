# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The stage and percentage of an upload job.

* :class:`UploadProgress` weighs the stages (reading 5, text 35, pictures 35, checks
  20, publishing 5), never decreases, reaches 100 only on ``complete`` and keeps its
  values when nothing completes it;
* ``redact_document`` reports reading, each page's text work and each page's picture
  work (a page with none counts as done), in increasing counts also with two pages of
  visual detection at once, and a raising callback does not end the redaction;
* ``_upload_layer_checks`` reports per text chunk and per page image;
* ``_process_upload`` records stage and percentage on the job, 100 with status
  complete, and a failed job keeps the last values;
* ``GET /upload/{job_id}`` returns both fields.

Synthetic documents only.
"""
from __future__ import annotations

import io
import threading
import time
from typing import List, Tuple

import fitz
import orchestrator.app as app_module
import pytest
from fastapi.testclient import TestClient
from orchestrator import upload_progress
from orchestrator.upload_progress import STAGES, WEIGHTS, UploadProgress
from PIL import Image
from redactor.redact import redact_document
from test_upload_layers import REFUSAL, upload

__all__ = ["upload"]


# --------------------------------------------------------------------------- #
# UploadProgress
# --------------------------------------------------------------------------- #
class _Sink:
    def __init__(self) -> None:
        self.values: List[Tuple[str, int]] = []

    def __call__(self, stage: str, percent: int) -> None:
        self.values.append((stage, percent))


def _assert_monotonic(values: List[Tuple[str, int]]) -> None:
    percents = [p for _s, p in values]
    assert percents == sorted(percents), percents
    order = [STAGES.index(s) for s, _p in values]
    assert order == sorted(order), [s for s, _p in values]


def test_the_weights_cover_one_hundred_in_stage_order():
    assert STAGES == ("reading", "text", "pictures", "checks", "publishing")
    assert [WEIGHTS[s] for s in STAGES] == [5, 35, 35, 20, 5]
    assert sum(WEIGHTS.values()) == 100


def test_progress_follows_the_stage_weights_and_the_first_unfinished_stage():
    sink = _Sink()
    tracker = UploadProgress(sink)
    tracker.report("reading", 1, 1)
    assert (tracker.stage, tracker.progress) == ("text", 5)
    tracker.report("text", 1, 2)
    assert (tracker.stage, tracker.progress) == ("text", 22)
    tracker.report("pictures", 2, 2)          # pictures finished before the text
    assert (tracker.stage, tracker.progress) == ("text", 57)
    tracker.report("text", 2, 2)
    assert (tracker.stage, tracker.progress) == ("checks", 75)
    tracker.report("checks", 3, 4)
    assert (tracker.stage, tracker.progress) == ("checks", 90)
    tracker.finish("checks")
    assert (tracker.stage, tracker.progress) == ("publishing", 95)
    _assert_monotonic(sink.values)


def test_progress_never_decreases_and_stays_below_100_until_complete():
    sink = _Sink()
    tracker = UploadProgress(sink)
    for stage in STAGES:
        tracker.finish(stage)
    assert tracker.progress == 99
    tracker.report("text", 0, 3)              # a lower count of a finished stage
    tracker.report("reading", 0, 1)
    assert tracker.progress == 99 and tracker.stage == "publishing"
    assert all(p < 100 for _s, p in sink.values)
    tracker.complete()
    assert sink.values[-1] == ("publishing", 100)
    tracker.report("checks", 0, 1)            # ignored after complete
    assert sink.values[-1] == ("publishing", 100)
    _assert_monotonic(sink.values)


def test_unknown_stages_are_ignored_and_a_total_of_zero_means_done():
    tracker = UploadProgress(_Sink())
    tracker.report("unknown", 1, 1)
    assert (tracker.stage, tracker.progress) == ("reading", 0)
    tracker.report("reading", 0, 0)
    assert (tracker.stage, tracker.progress) == ("text", 5)


def test_a_raising_sink_is_logged_by_class_name_and_does_not_raise(caplog):
    def sink(_stage, _percent):
        raise RuntimeError("secret value 12345")

    tracker = UploadProgress(sink)
    tracker.report("reading", 1, 1)
    tracker.complete()
    assert tracker.progress == 100
    assert "RuntimeError" in caplog.text
    assert "secret value" not in caplog.text


def test_reports_from_several_threads_stay_monotonic():
    sink = _Sink()
    tracker = UploadProgress(sink)

    def work(stage):
        for n in range(1, 51):
            tracker.report(stage, n, 50)

    threads = [threading.Thread(target=work, args=(s,)) for s in ("text", "pictures")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    _assert_monotonic(sink.values)
    assert tracker.progress == 70


# --------------------------------------------------------------------------- #
# redact_document
# --------------------------------------------------------------------------- #
def _photo_png(seed: int) -> bytes:
    image = Image.new("RGB", (240, 300), (200, 170, 140))
    for x in range(0, 240, 6):
        for y in range(0, 300, 6):
            image.putpixel((x, y), ((x * 3 + seed) % 255, (y * 2) % 255, 120))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _pdf(photo_pages: Tuple[bool, ...]) -> bytes:
    """Text pages; the ones marked True embed a photo, so they need visual detection."""
    doc = fitz.open()
    for index, photo in enumerate(photo_pages):
        page = doc.new_page()
        page.insert_text((72, 60), f"Sayfa {index + 1}", fontsize=14)
        if photo:
            page.insert_image(fitz.Rect(60, 100, 210, 290), stream=_photo_png(index))
    data = doc.tobytes()
    doc.close()
    return data


class _SlowFaces:
    """A visual detector: one FACE box per page, later calls finishing first."""

    def __init__(self) -> None:
        self.calls = 0
        self.lock = threading.Lock()

    def __call__(self, _image, _pictures=None):
        with self.lock:
            self.calls += 1
            delay = max(0.0, 0.05 - 0.01 * self.calls)
        time.sleep(delay)
        return [{"type": "FACE", "text": "", "boxes": [(10.0, 10.0, 60.0, 60.0)]}]


class _Recorder:
    def __init__(self) -> None:
        self.calls: List[Tuple[str, int, int]] = []
        self.lock = threading.Lock()

    def __call__(self, stage: str, done: int, total: int) -> None:
        with self.lock:
            self.calls.append((stage, done, total))

    def of(self, stage: str) -> List[int]:
        return [done for s, done, _t in self.calls if s == stage]


@pytest.mark.parametrize("concurrency", [1, 2])
def test_redact_document_reports_every_page_in_increasing_counts(concurrency):
    pages = (True, False, True, True, False)
    recorder = _Recorder()
    detector = _SlowFaces()
    redact_document(_pdf(pages), "application/pdf", lambda _text: [],
                    visual_detector=detector, vision_page_concurrency=concurrency,
                    progress=recorder)
    assert detector.calls == 3
    assert recorder.calls[0] == ("reading", 1, 1)
    assert recorder.of("text") == [1, 2, 3, 4, 5]
    # Pages without a photo count as done, so the count reaches every page.
    assert recorder.of("pictures") == [1, 2, 3, 4, 5]
    assert {t for s, _d, t in recorder.calls if s != "reading"} == {len(pages)}


def test_redact_document_without_a_visual_detector_counts_every_page_as_pictures_done():
    recorder = _Recorder()
    redact_document(_pdf((False, False)), "application/pdf", lambda _text: [],
                    progress=recorder)
    assert recorder.of("text") == [1, 2]
    assert recorder.of("pictures") == [1, 2]


def test_a_raising_progress_callback_does_not_end_the_redaction(caplog):
    def raising(_stage, _done, _total):
        raise ValueError("document text")

    result = redact_document(_pdf((True, False)), "application/pdf", lambda _text: [],
                             visual_detector=_SlowFaces(), vision_page_concurrency=2,
                             progress=raising)
    assert len(result.page_images) == 2
    assert "ValueError" in caplog.text
    assert "document text" not in caplog.text


# --------------------------------------------------------------------------- #
# The upload job
# --------------------------------------------------------------------------- #
def _record_job(upload) -> List[dict]:
    """Every update of the job store, as the stage, progress and status after it."""
    store = app_module.job_store
    seen: List[dict] = []
    real_update = store.update

    def update(job_id, **fields):
        real_update(job_id, **fields)
        job = store.get(job_id) or {}
        seen.append({"stage": job.get("stage"), "progress": job.get("progress"),
                     "status": job.get("status")})

    upload.monkeypatch.setattr(store, "update", update)
    return seen


def test_a_complete_upload_moves_through_the_stages_and_ends_at_100(upload):
    seen = _record_job(upload)
    job = upload.run()
    assert job["status"] == "complete", job.get("error")
    assert (job["stage"], job["progress"]) == ("publishing", 100)
    pairs = [(s["stage"], s["progress"]) for s in seen]
    _assert_monotonic(pairs)
    # No visual detector here: each page's picture work is done when the page is
    # dispatched, so the pictures stage finishes before the text stage does.
    assert {"text", "checks", "publishing"} <= {stage for stage, _p in pairs}
    assert all(s["status"] == "complete" for s in seen if s["progress"] == 100)
    assert all(s["progress"] < 100 for s in seen if s["status"] == "processing")
    # Two pages of text and two page images: the checks moved in quarters.
    check_values = sorted({p for stage, p in pairs if stage == "checks"})
    assert check_values == [75, 80, 85, 90]


def test_a_failed_upload_keeps_its_last_stage_and_progress(upload):
    seen = _record_job(upload)
    upload.bedrock.reply = lambda _prompt, images: REFUSAL if images else "CLEAN"
    job = upload.run()
    assert job["status"] == "failed"
    last_running = [s for s in seen if s["status"] == "processing"][-1]
    assert (job["stage"], job["progress"]) == (last_running["stage"],
                                               last_running["progress"])
    assert (job["stage"], job["progress"]) == ("checks", 85)


def test_the_layer_checks_report_per_chunk_and_page_image_and_survive_a_raising_callback(
        upload):
    calls: List[Tuple[str, int, int]] = []

    def progress(stage, done, total):
        calls.append((stage, done, total))
        raise KeyError("stage")

    blocked = app_module._upload_layer_checks(
        "job-c", [(1, "first page"), (2, "second page"), (3, "  ")],
        [Image.new("RGB", (40, 40), (255, 255, 255))], progress=progress)
    assert blocked is None
    assert calls == [("checks", 1, 3), ("checks", 2, 3), ("checks", 3, 3)]


def test_the_status_endpoint_returns_stage_and_progress(upload):
    app_module.job_store.create("job-s")
    client = TestClient(app_module.app)
    body = client.get("/upload/job-s").json()
    assert (body["stage"], body["progress"]) == (upload_progress.INITIAL_STAGE, 0)
    app_module.job_store.update("job-s", stage="pictures", progress=42)
    body = client.get("/upload/job-s").json()
    assert (body["stage"], body["progress"]) == ("pictures", 42)
