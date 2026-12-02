# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Tests for the redaction pipeline A/B switch (admin console + upload routing).

WHY THIS FILE EXISTS
--------------------
The switch exists to answer one question -- how much does each detection source find
that the other misses? -- by running the same document down one source at a time. That
only works if each mode is genuinely what it claims, so the routing is asserted stage by
stage rather than trusting the labels:

* ``ocr_only`` must pass NO visual detector and NO region verifier, and set the vision
  policy to NEVER. If any of those leaked through, the "OCR only" output would quietly
  contain VLM geometry and the comparison would be meaningless.
* ``vlm_only`` must suppress the text DETECTOR and nothing else. OCR still runs on a
  page without a text layer (:func:`test_every_mode_passes_the_ocr_engine`). The vision
  model looks for visual PII only, so this mode redacts faces and signatures and no
  text PII.
* ``vlm_only`` must also force the vision policy to ALWAYS, because the needs-based gate
  would otherwise SKIP a clean text-layer page and there would be nothing to measure.

Two safety properties matter as much as the routing. Two of the three modes disable a
detection source, so an unrecognised value must fall back to the full-coverage default
rather than to whichever mode happened to be requested; and a mode is recorded on each
job, because a comparison that cannot say which mode produced which output is worthless.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from fastapi.testclient import TestClient

import orchestrator.app as app_module
from upload_check_fakes import install_clean_bedrock
from orchestrator.app import RedactionPipelineStore
from redactor.redact import VisionPolicy


@pytest.fixture
def admin(monkeypatch):
    monkeypatch.setattr(app_module, "authenticator", None)  # dev: admin allowed
    monkeypatch.setattr(app_module, "redaction_pipeline_store", RedactionPipelineStore())
    return SimpleNamespace(client=TestClient(app_module.app), app=app_module)


# --------------------------------------------------------------------------- #
# The store
# --------------------------------------------------------------------------- #
def test_the_default_is_the_full_coverage_mode():
    """Anything else as a default would silently ship with a path disabled."""
    assert RedactionPipelineStore().mode == RedactionPipelineStore.HYBRID


@pytest.mark.parametrize("mode", ["hybrid", "ocr_only", "vlm_only"])
def test_every_named_mode_round_trips(mode):
    store = RedactionPipelineStore()
    assert store.update({"mode": mode})["mode"] == mode


@pytest.mark.parametrize("bad", ["", "  ", None, "OCR", "vlm", "tesseract", 7])
def test_an_unrecognised_mode_falls_back_to_hybrid(bad):
    """Fail toward MORE coverage, never toward less."""
    store = RedactionPipelineStore()
    store.update({"mode": "ocr_only"})
    assert store.update({"mode": bad})["mode"] == RedactionPipelineStore.HYBRID


def test_mode_is_case_insensitive():
    store = RedactionPipelineStore()
    assert store.update({"mode": "OCR_ONLY"})["mode"] == "ocr_only"


# --------------------------------------------------------------------------- #
# The admin endpoints
# --------------------------------------------------------------------------- #
def test_get_returns_the_current_mode(admin):
    resp = admin.client.get("/admin/redaction-pipeline")
    assert resp.status_code == 200
    assert resp.json() == {"mode": "hybrid"}


def test_put_switches_the_mode(admin):
    resp = admin.client.put("/admin/redaction-pipeline", json={"mode": "vlm_only"})
    assert resp.status_code == 200
    assert resp.json()["mode"] == "vlm_only"
    assert admin.client.get("/admin/redaction-pipeline").json()["mode"] == "vlm_only"


def test_put_with_a_bad_mode_does_not_reduce_coverage(admin):
    admin.client.put("/admin/redaction-pipeline", json={"mode": "hybrid"})
    resp = admin.client.put("/admin/redaction-pipeline", json={"mode": "nonsense"})
    assert resp.json()["mode"] == "hybrid"


def test_switching_to_a_reduced_mode_raises_an_admin_notification(admin, monkeypatch):
    """Disabling a detection path should not be a silent change."""
    seen = []
    monkeypatch.setattr(app_module, "_notify_admin",
                        lambda event, sid, detail: seen.append((event, detail)))
    admin.client.put("/admin/redaction-pipeline", json={"mode": "ocr_only"})
    assert seen and seen[0][0] == "redaction_pipeline_mode"
    assert "ocr_only" in seen[0][1]


def test_setting_the_same_mode_twice_is_not_re_notified(admin, monkeypatch):
    seen = []
    monkeypatch.setattr(app_module, "_notify_admin",
                        lambda event, sid, detail: seen.append(event))
    admin.client.put("/admin/redaction-pipeline", json={"mode": "ocr_only"})
    admin.client.put("/admin/redaction-pipeline", json={"mode": "ocr_only"})
    assert len(seen) == 1


# --------------------------------------------------------------------------- #
# Routing: what each mode actually passes to redact_document
# --------------------------------------------------------------------------- #
class _ConfiguredDetector:
    configured = True

    def detect(self, text):
        return []


@pytest.fixture
def captured_call(monkeypatch, tmp_path):
    """Run _process_upload with the pipeline stubbed, and capture its kwargs."""
    calls = {}

    def fake_redact(data, content_type, detector, **kwargs):
        calls["detector"] = detector
        calls.update(kwargs)
        return SimpleNamespace(
            text="", entities=[], page_images=[object()], boxes_redacted=0,
            pages_ocred=0, pages_vision_scanned=0, page_boxes=[], verification={},
            pictures=[],
        )

    import redactor.redact as redact_mod
    monkeypatch.setattr(redact_mod, "redact_document", fake_redact)
    monkeypatch.setattr(app_module, "_serialize_pages",
                        lambda images, ct: (b"out", "application/pdf", "pdf"))
    monkeypatch.setattr(app_module, "storage", SimpleNamespace(
        put_bytes=lambda *a, **k: "k", s3_uri=lambda k: "s3://amzn-s3-demo-bucket/k",
        presigned_url=lambda k, expires=3600: "https://x/k",
    ))
    install_clean_bedrock(monkeypatch, app_module, stub_images=True)
    monkeypatch.setattr(app_module, "job_store", app_module.JobStore())
    monkeypatch.setattr(app_module, "redaction_pipeline_store", RedactionPipelineStore())
    monkeypatch.setattr(app_module, "_get_ocr_engine", lambda: "OCR_ENGINE")
    monkeypatch.setattr(app_module, "_build_visual_detector", lambda: "VISUAL")
    monkeypatch.setattr(app_module, "_build_region_verifier", lambda: "VERIFIER")
    monkeypatch.setattr(app_module, "session_store", None)
    # A configured Layer 1 detector; without one the text-detector modes fail closed
    # before redact_document is reached.
    monkeypatch.setattr(app_module, "detector", _ConfiguredDetector())

    def run(mode=""):
        calls.clear()
        app_module.job_store.create("job-1")
        app_module._process_upload("job-1", b"%PDF-1.4", "d.pdf", "application/pdf",
                                   "", mode)
        return calls, app_module.job_store.get("job-1")

    return run


def test_hybrid_passes_every_stage(captured_call):
    calls, job = captured_call("hybrid")
    assert calls["ocr"] == "OCR_ENGINE"
    assert calls["visual_detector"] == "VISUAL"
    assert calls["region_verifier"] == "VERIFIER"
    assert calls["vision_policy"] is VisionPolicy.AUTO
    assert job["redaction_pipeline_mode"] == "hybrid"


def test_ocr_only_disables_every_vision_stage(captured_call):
    """Any vision geometry leaking in would invalidate the comparison."""
    calls, job = captured_call("ocr_only")
    assert calls["ocr"] == "OCR_ENGINE"
    assert calls["visual_detector"] is None
    assert calls["region_verifier"] is None
    assert calls["vision_policy"] is VisionPolicy.NEVER
    assert job["redaction_pipeline_mode"] == "ocr_only"


@pytest.mark.parametrize("mode", ["hybrid", "ocr_only", "vlm_only"])
def test_every_mode_passes_the_ocr_engine(captured_call, mode):
    """OCR is not a detection source: a mode selects WHICH detector runs, and every
    mode still reads a page without a text layer."""
    calls, _job = captured_call(mode)
    assert calls["ocr"] == "OCR_ENGINE", f"{mode} withheld the OCR engine"


def test_vlm_only_suppresses_the_text_detector_and_only_the_text_detector(captured_call):
    """The detector is replaced by a no-op; OCR keeps running.

    A page with a text layer still yields word boxes, which is correct: they are
    geometry, not detections, and nothing is redacted from them unless a detector flags
    a span -- which the no-op never does.
    """
    calls, job = captured_call("vlm_only")
    assert calls["detector"] is app_module._no_text_detection
    assert calls["detector"]("Ahmet Yilmaz 12345678901") == []
    assert calls["ocr"] == "OCR_ENGINE"
    assert calls["visual_detector"] == "VISUAL"
    assert job["redaction_pipeline_mode"] == "vlm_only"


def test_vlm_only_forces_vision_on_every_page(captured_call):
    """The needs-based gate would skip a clean text-layer page, leaving nothing to
    measure -- which is the whole point of the mode."""
    calls, _job = captured_call("vlm_only")
    assert calls["vision_policy"] is VisionPolicy.ALWAYS


def test_vlm_only_does_not_run_the_verifier(captured_call):
    """There are no text-path detections to second-opinion."""
    calls, _job = captured_call("vlm_only")
    assert calls["region_verifier"] is None


def test_an_empty_override_uses_the_admin_setting(captured_call):
    app_module.redaction_pipeline_store.update({"mode": "ocr_only"})
    calls, job = captured_call("")
    assert calls["vision_policy"] is VisionPolicy.NEVER
    assert job["redaction_pipeline_mode"] == "ocr_only"


def test_an_override_beats_the_admin_setting(captured_call):
    """This is what makes a race-free A/B run possible."""
    app_module.redaction_pipeline_store.update({"mode": "ocr_only"})
    calls, job = captured_call("vlm_only")
    assert calls["vision_policy"] is VisionPolicy.ALWAYS
    assert job["redaction_pipeline_mode"] == "vlm_only"


def test_an_unknown_override_falls_back_to_hybrid(captured_call):
    calls, job = captured_call("tesseract_only")
    assert calls["vision_policy"] is VisionPolicy.AUTO
    assert job["redaction_pipeline_mode"] == "hybrid"


def test_vlm_only_fails_loudly_when_no_vision_model_is_configured(
    captured_call, monkeypatch
):
    """Silently redacting nothing would look like a clean document."""
    monkeypatch.setattr(app_module, "_build_visual_detector", lambda: None)
    _calls, job = captured_call("vlm_only")
    assert job["status"] == "failed"
    assert "vision model" in (job.get("error") or "").lower()


# --------------------------------------------------------------------------- #
# What the vlm_only wiring actually produces on a page
# --------------------------------------------------------------------------- #
def test_vlm_only_redacts_visual_geometry_and_no_text_pii():
    """Measured on a page: OCR reads a name, the model reports a face. Only the face
    is redacted, because the text detector is off and the model is not asked for text."""
    pytest.importorskip("PIL")
    import io

    from PIL import Image

    from redactor.redact import redact_document

    def ocr(_image):
        return [("Ahmet Yilmaz", (20, 20, 300, 45))]

    def vision(_image, _pictures=None):
        return [{"type": "FACE", "text": "", "boxes": [(400, 300, 600, 500)]}]

    buf = io.BytesIO()
    Image.new("RGB", (800, 600), "white").save(buf, format="PNG")

    result = redact_document(
        buf.getvalue(), "image/png",
        app_module._no_text_detection,          # vlm_only: detector off
        ocr=ocr,                                # vlm_only: OCR still on
        visual_detector=vision,
        vision_policy=VisionPolicy.ALWAYS,
    )
    assert result.pages_ocred == 1, "OCR did not run on a page with no text layer"
    assert [e["type"] for e in result.entities] == ["FACE"]
    assert result.page_boxes[0]["box"] == []
    assert len(result.page_boxes[0]["blur"]) == 1


# --------------------------------------------------------------------------- #
# The upload endpoint
# --------------------------------------------------------------------------- #
@pytest.fixture
def upload_client(monkeypatch):
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module, "job_store", app_module.JobStore())
    monkeypatch.setattr(app_module, "redaction_pipeline_store", RedactionPipelineStore())
    seen = {}

    def fake_process(job_id, data, filename, content_type, session_id="",
                     mode_override=""):
        seen["mode_override"] = mode_override

    monkeypatch.setattr(app_module, "_process_upload", fake_process)
    monkeypatch.setattr(app_module, "detector", _ConfiguredDetector())
    return SimpleNamespace(client=TestClient(app_module.app), seen=seen)


def _post(client, **data):
    return client.post(
        "/upload",
        files={"file": ("d.pdf", b"%PDF-1.4 x", "application/pdf")},
        data=data or None,
    )


def test_the_mode_form_field_reaches_the_worker(upload_client):
    resp = _post(upload_client.client, mode="vlm_only")
    assert resp.status_code == 202
    assert upload_client.seen["mode_override"] == "vlm_only"


def test_omitting_the_mode_field_is_fine(upload_client):
    assert _post(upload_client.client).status_code == 202
    assert upload_client.seen["mode_override"] == ""


def test_an_invalid_mode_is_rejected_before_any_work_happens(upload_client):
    resp = _post(upload_client.client, mode="turbo")
    assert resp.status_code == 400
    assert "turbo" in resp.json()["detail"]
    assert "mode_override" not in upload_client.seen


def test_the_job_reports_its_mode_before_the_worker_runs(upload_client):
    """A poll that lands early must not report the wrong mode."""
    upload_client.client.put  # (admin route not needed; store is default hybrid)
    resp = _post(upload_client.client, mode="ocr_only")
    job_id = resp.json()["job_id"]
    status = upload_client.client.get(f"/upload/{job_id}").json()
    assert status["redaction_pipeline_mode"] == "ocr_only"
