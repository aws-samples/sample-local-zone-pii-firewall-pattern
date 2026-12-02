# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Endpoint tests for ``POST /upload/{job_id}/rescan`` (Case 2 of the QA loop).

WHY THIS FILE EXISTS
--------------------
The re-scan is the only write path that mutates an already-completed job's stored
rendition, and it is reached by an admin who has just found PII leaking out of a
document. The properties worth pinning down are therefore about not making things
worse:

* it is ADDITIVE -- the first pass's boxes are carried into the rebuilt rendition, so a
  re-scan can never un-redact the page it was called for;
* it rebuilds from the stored ORIGINAL, not from the previous rendition, so repeated
  re-scans do not compound raster loss;
* it refuses clearly when the pieces it needs are missing (no original, vision model
  not configured, job not finished) instead of silently producing an unchanged file
  that looks like a successful re-scan.

Cognito is unset, matching the dev posture in ``test_admin_api.py``, so
``require_admin`` allows the call; the group-enforcement path is covered elsewhere.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from fastapi.testclient import TestClient

import orchestrator.app as app_module


_JOB = "job-under-test"


class _FakeStorage:
    """Captures writes so a test can assert on the rebuilt rendition."""

    def __init__(self):
        self.objects = {"orig/doc.png": b"original-bytes"}
        self.writes = []

    def get_bytes(self, key):
        if key not in self.objects:
            raise KeyError(key)
        return self.objects[key]

    def put_bytes(self, key, data, content_type):
        self.writes.append((key, data, content_type))
        self.objects[key] = data
        return key

    def presigned_url(self, key, expires=3600):
        return f"https://example.invalid/{key}"

    def s3_uri(self, key):
        return f"s3://amzn-s3-demo-bucket/{key}"


@pytest.fixture
def ctx(monkeypatch):
    monkeypatch.setattr(app_module, "authenticator", None)  # dev: admin allowed
    storage = _FakeStorage()
    monkeypatch.setattr(app_module, "storage", storage)
    monkeypatch.setattr(app_module, "job_store", app_module.JobStore())
    app_module.job_store.create(
        _JOB,
        status="complete",
        original_key="orig/doc.png",
        source_content_type="image/png",
        redacted_key="red/doc.png",
        page_boxes=[{"box": [[10.0, 10.0, 20.0, 20.0]], "blur": []}],
        boxes_redacted=1,
        page_count=1,
    )
    # The vision model "finds" one item inside whatever region it is given.
    monkeypatch.setattr(
        app_module, "_build_visual_detector",
        lambda: (lambda image, pictures=None: [{"type": "TR_PHONE", "text": "",
                                 "boxes": [(1.0, 1.0, 11.0, 6.0)]}]),
    )
    monkeypatch.setattr(
        app_module, "_serialize_pages",
        lambda images, ct: (b"rebuilt-bytes", "image/png", "png"),
    )
    import redactor.redact as redact_mod
    monkeypatch.setattr(
        redact_mod, "rasterize",
        lambda *a, **k: [redact_mod.Page(image=_FakePage(), words=[], text="")],
    )
    monkeypatch.setattr(redact_mod, "apply_redaction", lambda image, boxes, mode=None: image)
    return SimpleNamespace(client=TestClient(app_module.app), storage=storage)


class _FakePage:
    def __init__(self, width=900, height=420):
        self.size = (width, height)
        self.width = width
        self.height = height

    def convert(self, _mode):
        return self

    def crop(self, box):
        return _FakePage(int(box[2] - box[0]), int(box[3] - box[1]))


# --------------------------------------------------------------------------- #
def test_rescan_adds_boxes_and_keeps_the_originals(ctx):
    resp = ctx.client.post(
        f"/upload/{_JOB}/rescan",
        json={"page": 0, "region": [400, 120, 600, 200], "note": "phone still legible"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    # 1 original box + 1 from the re-scan. If this were 1, the rebuild dropped the
    # first pass's geometry and the page just got LESS redacted.
    assert body["boxes_redacted"] == 2
    stored = app_module.job_store.get(_JOB)["page_boxes"][0]["box"]
    assert [10.0, 10.0, 20.0, 20.0] in stored, "first-pass geometry must survive"
    # crop-local (1,1,11,6) translated by the region origin (400,120)
    assert [401.0, 121.0, 411.0, 126.0] in stored


def test_rescan_rebuilds_from_the_stored_original(ctx):
    ctx.client.post(f"/upload/{_JOB}/rescan", json={"page": 0})
    # The rendition was overwritten...
    assert ctx.storage.writes, "the rebuilt rendition was never stored"
    key, data, _ct = ctx.storage.writes[-1]
    assert key == "red/doc.png"
    assert data == b"rebuilt-bytes"
    # ...and the original is untouched, so the next re-scan starts from clean pixels.
    assert ctx.storage.objects["orig/doc.png"] == b"original-bytes"


def test_rescan_records_an_audit_entry(ctx):
    resp = ctx.client.post(
        f"/upload/{_JOB}/rescan",
        json={"page": 0, "region": [400, 120, 600, 200], "note": "TC visible"},
    )
    entry = resp.json()["rescans"][-1]
    assert entry["note"] == "TC visible"
    assert entry["page"] == 0
    assert entry["region"] == [400.0, 120.0, 600.0, 200.0]
    assert entry["boxes_added"] == 1
    assert entry["types"] == ["TR_PHONE"]


def test_repeated_rescans_accumulate(ctx):
    ctx.client.post(f"/upload/{_JOB}/rescan", json={"page": 0})
    resp = ctx.client.post(f"/upload/{_JOB}/rescan", json={"page": 0})
    body = resp.json()
    assert body["boxes_redacted"] == 3  # 1 original + 2 re-scans
    assert len(body["rescans"]) == 2


def test_rescan_without_a_region_scans_the_whole_page(ctx):
    resp = ctx.client.post(f"/upload/{_JOB}/rescan", json={"page": 0})
    assert resp.status_code == 200
    assert resp.json()["rescans"][-1]["region"] is None


# -- refusals --------------------------------------------------------------- #
def test_unknown_job_is_404(ctx):
    assert ctx.client.post("/upload/nope/rescan", json={"page": 0}).status_code == 404


def test_incomplete_job_is_409(ctx):
    app_module.job_store.create("pending", status="processing")
    resp = ctx.client.post("/upload/pending/rescan", json={"page": 0})
    assert resp.status_code == 409


def test_job_without_a_stored_original_is_409(ctx):
    """Pre-dates the feature: say so rather than returning an unchanged file."""
    app_module.job_store.create("legacy", status="complete")
    resp = ctx.client.post("/upload/legacy/rescan", json={"page": 0})
    assert resp.status_code == 409
    assert "original" in resp.json()["detail"].lower()


def test_missing_vision_model_is_503(ctx, monkeypatch):
    monkeypatch.setattr(app_module, "_build_visual_detector", lambda: None)
    resp = ctx.client.post(f"/upload/{_JOB}/rescan", json={"page": 0})
    assert resp.status_code == 503


def test_out_of_range_page_is_400(ctx):
    resp = ctx.client.post(f"/upload/{_JOB}/rescan", json={"page": 9})
    assert resp.status_code == 400


def test_region_off_the_page_is_400(ctx):
    resp = ctx.client.post(
        f"/upload/{_JOB}/rescan", json={"page": 0, "region": [9000, 9000, 9100, 9100]}
    )
    assert resp.status_code == 400


def test_a_malformed_region_is_rejected_by_validation(ctx):
    resp = ctx.client.post(f"/upload/{_JOB}/rescan", json={"page": 0, "region": [1, 2]})
    assert resp.status_code == 422


def test_negative_page_is_rejected_by_validation(ctx):
    resp = ctx.client.post(f"/upload/{_JOB}/rescan", json={"page": -1})
    assert resp.status_code == 422
