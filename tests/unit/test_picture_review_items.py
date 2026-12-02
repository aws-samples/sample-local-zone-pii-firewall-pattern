# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Redacted pictures become VISION review items with a masked description.

* the description is masked with the Layer 1 detector ([TYPE]) and every run of four
  or more digits becomes [NUMBER];
* a detector failure withholds the description instead of storing it unmasked;
* an upload with a redacted picture stores one VISION item per picture; the raw
  description is never logged and never reaches the job status.
"""
from __future__ import annotations

import io
from types import SimpleNamespace

import pytest

import orchestrator.app as app_module
from upload_check_fakes import install_clean_bedrock
from orchestrator import review_queue
from rulesdb import models
from rulesdb.client import RulesDBClient
from test_layer1_fail_closed import _RecordingStorage

NAME = "Ahmet Yilmaz"
DESCRIPTION = f"badge of {NAME} with number 1234 5678"


def _detect_name(text):
    start = text.find(NAME)
    return [] if start < 0 else [{"type": "person", "text": NAME, "start": start,
                                  "end": start + len(NAME)}]


def test_a_description_is_masked_with_the_detector_and_digit_runs():
    masked = review_queue.mask_description(DESCRIPTION, _detect_name)
    assert masked == "badge of [NAME] with number [NUMBER]"


def test_short_numbers_stay():
    assert review_queue.mask_description("page 12 of 3", lambda _t: []) == "page 12 of 3"


def test_a_detector_failure_withholds_the_description():
    def boom(_text):
        raise RuntimeError("GLiNER unreachable")

    assert review_queue.mask_description(DESCRIPTION, boom) == \
        review_queue.DESCRIPTION_WITHHELD


def test_no_description_is_said_so():
    assert review_queue.mask_description(None, _detect_name) == "(no description)"


def test_the_review_layer_exists_in_the_schema():
    assert "VISION" in models.REVIEW_LAYERS
    assert "'VISION'" in models.create_all_sql()


class _Detector:
    configured = True

    def detect(self, text):
        return [{"type": "person", "text": e["text"], "start": e["start"], "end": e["end"],
                 "score": 0.99} for e in _detect_name(text)]

    def describe(self):
        return {"configured": True}


def _png() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (400, 300), "white").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def upload(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "layer1_rules",
                        app_module.Layer1RuleEngine(rules.load_layer1_rules))
    storage = _RecordingStorage()
    monkeypatch.setattr(app_module, "storage", storage)
    install_clean_bedrock(monkeypatch, app_module)
    monkeypatch.setattr(app_module, "job_store", app_module.JobStore())
    monkeypatch.setattr(app_module, "redaction_pipeline_store",
                        app_module.RedactionPipelineStore())
    monkeypatch.setattr(app_module, "session_store", None)
    monkeypatch.setattr(app_module, "detector", _Detector())
    monkeypatch.setattr(app_module, "_build_region_verifier", lambda: None)
    monkeypatch.setattr(app_module, "_get_ocr_engine",
                        lambda: (lambda _img: [("Randevu saati 14:30", (10, 10, 200, 40))]))
    monkeypatch.setattr(app_module, "_vision_settings_last", {"safety_check": False})

    def visual(_image, _pictures=None):
        return [{"type": "FACE", "text": "", "boxes": [(20, 20, 120, 140)], "picture": 0,
                 "labels": ["FACE"], "description": DESCRIPTION}]

    monkeypatch.setattr(app_module, "_build_visual_detector", lambda: visual)

    def run():
        app_module.job_store.create("job-pic")
        app_module._process_upload("job-pic", _png(), "scan.png", "image/png", "sess-1",
                                   "hybrid")
        return app_module.job_store.get("job-pic")

    return SimpleNamespace(run=run, rules=rules)


def test_a_redacted_picture_is_one_vision_review_item(upload, caplog):
    with caplog.at_level("DEBUG"):
        job = upload.run()
    assert job["status"] == "complete"
    items = [i for i in upload.rules.list_review_items() if i["layer"] == "VISION"]
    assert len(items) == 1
    item = items[0]
    assert item["entity_type"] == "FACE" and item["matched_text"] is None
    assert "Picture on page 1 of upload job-pic (FACE)" in item["context_excerpt"]
    assert "[NAME]" in item["context_excerpt"] and "[NUMBER]" in item["context_excerpt"]
    assert NAME not in item["context_excerpt"] and "1234" not in item["context_excerpt"]
    assert not any(NAME in r.getMessage() or "badge" in r.getMessage()
                   for r in caplog.records), "the description was logged"
    # The description reaches the job status only de-identified, as the picture's line
    # in the document text (orchestrator.picture_refs): the name tokenized, the number
    # masked.
    assert NAME not in str(job) and "1234" not in str(job)
    line = next(l for l in job["tokenized_text"].splitlines() if l.startswith("[Picture "))
    assert "<PII:IMAGE:" in line and "<PII:NAME:" in line and "[NUMBER]" in line
    assert "Redacted in the Local Zone: FACE (blurred)" in line
    assert job["pictures"] == [{"number": 0, "key": "job-pic/pictures/0.png", "page": 0,
                                "types": ["FACE"]}]
