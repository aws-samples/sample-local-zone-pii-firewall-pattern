# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Layers 2 and 3 on an upload, rule spans winning the merge, and checker review items.

An upload goes through the same three layers as /chat before anything is published:

* the TOKENIZED text: Layer 1, then Layer 2 (the guardrail) and Layer 3 (the model
  policy) in one ``bedrock.invoke`` call per chunk;
* the REDACTED page images: Layer 1, then Layer 3 in one call per page.

The pipeline runs for real on generated PDFs (PyMuPDF and Pillow); only the GLiNER
host, the span checker and Bedrock are replaced by recording fakes.
"""
from __future__ import annotations

import re
from types import SimpleNamespace
from typing import List, Optional, Tuple

import pytest
from fastapi.testclient import TestClient

import orchestrator.app as app_module
from orchestrator import turkish_patterns
from orchestrator.bedrock_client import (BedrockClient, BedrockError,
                                         GuardrailInterventionError, TEXT_ONLY_MODELS,
                                         load_layer3_system_prompt)
from orchestrator.layer1_rules import Layer1RuleEngine, merge_detections
from orchestrator.tokenizer import find_tokens
from rulesdb.client import RulesDBClient
from rulesdb.models import Action
from test_layer1_fail_closed import _RecordingStorage
from upload_check_fakes import RecordingBedrock

fitz = pytest.importorskip("fitz")
pytest.importorskip("PIL")

NAME = "Ayse Kaya"
EMAIL = "ayse.kaya@example.com"
TCKN = "10000000146"  # synthetic, check-digit valid
REFUSAL = "PII_DETECTED: request refused under data-sovereignty policy."


def _pdf(pages: List[List[str]]) -> bytes:
    doc = fitz.open()
    for lines in pages:
        page = doc.new_page()
        for row, line in enumerate(lines):
            page.insert_text((72, 72 + 18 * row), line)
    data = doc.tobytes()
    doc.close()
    return data


_TWO_PAGES = [[f"Patient: {NAME}", f"E-mail: {EMAIL}"],
              [f"TC Kimlik No: {TCKN}", "Follow-up in two weeks."]]
# The name in running text, not after a name label: the label pattern
# (layer1_patterns NAME) would make it a deterministic span the checker never sees.
_UNLABELLED_NAME_PAGE = [[f"Seen today by {NAME}", f"E-mail: {EMAIL}"]]


class _Gliner:
    """GLiNER stand-in: every occurrence of each ``(value, type, score)``."""

    configured = True

    def __init__(self, values: List[Tuple[str, str, float]]) -> None:
        self.values = values

    def detect(self, text: str) -> List[dict]:
        found = []
        for value, etype, score in self.values:
            for m in re.finditer(re.escape(value), text):
                found.append({"type": etype, "text": value, "start": m.start(),
                              "end": m.end(), "score": score, "raw_type": etype.lower()})
        return sorted(found, key=lambda e: e["start"])

    def describe(self):
        return {"configured": True}


_DEFAULT_GLINER = [(NAME, "NAME", 0.93), (EMAIL, "EMAIL", 0.95)]


@pytest.fixture
def upload(monkeypatch):
    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)  # dev: admin allowed
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "layer1_rules", Layer1RuleEngine(rules.load_layer1_rules))
    storage = _RecordingStorage()
    monkeypatch.setattr(app_module, "storage", storage)
    monkeypatch.setattr(app_module, "job_store", app_module.JobStore())
    monkeypatch.setattr(app_module, "redaction_pipeline_store",
                        app_module.RedactionPipelineStore())
    monkeypatch.setattr(app_module, "session_store", None)
    monkeypatch.setattr(app_module, "_get_ocr_engine", lambda: None)
    monkeypatch.setattr(app_module, "_build_visual_detector", lambda: None)
    monkeypatch.setattr(app_module, "_vision_safety_check_enabled", lambda: False)
    state = SimpleNamespace(verifier=None, checked=[], results=[], alerts=[])
    monkeypatch.setattr(app_module, "_build_region_verifier", lambda: state.verifier)
    monkeypatch.setattr(app_module, "detector", _Gliner(_DEFAULT_GLINER))
    fake = RecordingBedrock()
    monkeypatch.setattr(app_module, "bedrock", fake)

    import redactor.redact as redact_mod
    real_redact = redact_mod.redact_document

    def capturing(*args, **kwargs):
        result = real_redact(*args, **kwargs)
        state.results.append(result)
        return result

    monkeypatch.setattr(redact_mod, "redact_document", capturing)

    real_notify = app_module._notify_admin

    def notify(event, session_id, detail, **kwargs):
        # Records how many review items existed when the alert went out.
        state.alerts.append((event, len(rules.list_review_items(None))))
        real_notify(event, session_id, detail, **kwargs)

    monkeypatch.setattr(app_module, "_notify_admin", notify)

    def run(data: Optional[bytes] = None, job_id: str = "job-up"):
        payload = data if data is not None else _pdf(_TWO_PAGES)
        app_module.job_store.create(job_id)
        app_module._process_upload(job_id, payload, "doc.pdf", "application/pdf", "",
                                   "hybrid")
        return app_module.job_store.get(job_id)

    return SimpleNamespace(run=run, rules=rules, storage=storage, bedrock=fake,
                           state=state, redact=redact_mod, monkeypatch=monkeypatch)


def _published(storage) -> bool:
    return any("/redacted/" in key for key in storage.keys)


def _items(rules, layer=None):
    rows = rules.list_review_items(None)
    return [r for r in rows if layer is None or r["layer"] == layer]


def _guardrail_on_email(prompt, _images):
    if EMAIL in prompt:
        return GuardrailInterventionError(
            "PII_DETECTED: blocked", source="INPUT",
            assessments={"gr": {"sensitiveInformationPolicy": {"piiEntities": [
                {"type": "EMAIL", "match": EMAIL, "action": "BLOCKED"}]}}})
    return None


# --------------------------------------------------------------------------- #
# Text: Layer 2 and Layer 3
# --------------------------------------------------------------------------- #
def test_every_clean_chunk_and_page_completes_the_job(upload):
    job = upload.run()
    assert job["status"] == "complete", job.get("error")
    assert _published(upload.storage)
    # One text call per page (each page is far below the chunk size), one per image.
    assert len(upload.bedrock.text_calls) == 2
    assert len(upload.bedrock.image_calls) == 2
    for call in upload.bedrock.text_calls:
        assert call["prompt"] == app_module.UPLOAD_TEXT_CHECK_INSTRUCTION
        assert call["guard_text"]
    for call in upload.bedrock.image_calls:
        assert call["prompt"] == app_module.UPLOAD_IMAGE_CHECK_INSTRUCTION
        assert call["kwargs"]["guard_images"] is True


def test_the_text_check_goes_through_the_chat_bedrock_path_with_policy_and_guardrail(
        upload, monkeypatch):
    sent, guarded = [], []

    class _Converse:
        def converse(self, **kwargs):
            sent.append(kwargs)
            return {"output": {"message": {"content": [{"text": "CLEAN"}]}},
                    "stopReason": "end_turn"}

        def apply_guardrail(self, **kwargs):
            guarded.append(kwargs)
            return {"action": "NONE", "outputs": [], "assessments": [{}]}

    client = BedrockClient(model_id="eu.anthropic.claude-opus-4-8", region="eu-central-1",
                           guardrail_id="gr-1", guardrail_version="3", client=_Converse())
    monkeypatch.setattr(app_module, "bedrock", client)
    job = upload.run()
    assert job["status"] == "complete", job.get("error")
    assert len(sent) == 4
    # Layer 2 runs as its own checks with the stack's guardrail, input and reply.
    assert len(guarded) == 8
    assert {(g["guardrailIdentifier"], g["guardrailVersion"]) for g in guarded} == \
        {("gr-1", "3")}
    assert [g["source"] for g in guarded] == ["INPUT", "OUTPUT"] * 4
    inputs = [g["content"] for g in guarded if g["source"] == "INPUT"]
    assert [len(c) for c in inputs] == [1, 1, 1, 1]
    assert ["text" in c[0] for c in inputs] == [True, True, False, False]
    assert all(c[0]["image"]["format"] in ("png", "jpeg") for c in inputs[2:])
    # The instruction is never guarded.
    assert not any(app_module.UPLOAD_TEXT_CHECK_INSTRUCTION in str(c) or
                   app_module.UPLOAD_IMAGE_CHECK_INSTRUCTION in str(c) for c in inputs)
    for g in guarded:
        if g["source"] == "OUTPUT":
            assert g["content"] == [{"text": {"text": "CLEAN"}}]
    for kwargs in sent:
        assert "guardrailConfig" not in kwargs
        assert kwargs["system"][0]["text"] == client.system_policy
        # The policy file both /chat and the upload checks load, without its header.
        assert kwargs["system"][0]["text"] == load_layer3_system_prompt()
        assert not kwargs["system"][0]["text"].startswith("#")
    contents = [k["messages"][-1]["content"] for k in sent]
    assert not any("guardContent" in b for c in contents for b in c)
    text_calls = [c for c in contents if "text" in c[1]]
    image_calls = [c for c in contents if "image" in c[1]]
    assert len(text_calls) == 2 and len(image_calls) == 2
    # The model sees the instruction and the chunk; the guardrail saw the chunk only,
    # with the tokens minted for the upload written without their codes.
    for content, checked in zip(text_calls, inputs[:2]):
        assert content[0] == {"text": app_module.UPLOAD_TEXT_CHECK_INSTRUCTION}
        assert len(content) == 2
        view = re.sub(r"<PII:([A-Z0-9_]+):[0-9a-f]+>", r"<PII:\1:x>", content[1]["text"])
        assert checked == [{"text": {"text": view}}]
    for content, checked in zip(image_calls, inputs[2:]):
        assert content[0] == {"text": app_module.UPLOAD_IMAGE_CHECK_INSTRUCTION}
        assert content[1]["image"]["format"] in ("png", "jpeg")
        assert checked == [content[1]]


def test_a_guardrail_intervention_fails_the_job_with_an_l2_upload_item(upload):
    upload.rules.add_rule("EMAIL", action=Action.IGNORE)  # Layer 1 leaves it in the text
    upload.bedrock.raises = _guardrail_on_email
    job = upload.run()
    assert job["status"] == "failed"
    assert "Bedrock Guardrail check (Layer 2)" in job["error"]
    assert "page 1" in job["error"]
    assert not _published(upload.storage)
    assert not job.get("tokenized_text") and not job.get("redacted_url")
    items = _items(upload.rules, "L2")
    assert [(i["source"], i["entity_type"]) for i in items] == [("UPLOAD", "EMAIL")]
    item = items[0]
    assert item["matched_text"] == EMAIL
    assert item["context_excerpt"].startswith("Upload job-up, page 1 (text): ")
    assert EMAIL not in item["context_excerpt"] and "[EMAIL]" in item["context_excerpt"]
    rows = upload.rules.get_audit_log(limit=20)["rows"]
    assert any(r["action"] == Action.BLOCK and r["layer"] == 2 for r in rows)
    # The alert goes out after the review item is written.
    assert upload.state.alerts == [("layer2_block", 1)]
    # No image was sent once the text failed.
    assert upload.bedrock.image_calls == []


def test_approving_an_upload_l2_item_creates_a_layer1_rule(upload):
    upload.rules.add_rule("EMAIL", action=Action.IGNORE)
    upload.bedrock.raises = _guardrail_on_email
    upload.run()
    item = _items(upload.rules, "L2")[0]
    client = TestClient(app_module.app)
    resp = client.post(f"/admin/review-queue/{item['id']}/approve", json={"kind": "literal"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "pattern_created" and body["entity_type"] == "EMAIL"
    patterns = upload.rules.list_custom_patterns_admin()
    assert any(p["id"] == body["pattern_id"] and "Layer 2 UPLOAD" in (p["source"] or "")
               for p in patterns)


def test_a_mode1_refusal_fails_the_job_with_an_l3_upload_item(upload):
    upload.bedrock.reply = lambda prompt, images: (
        REFUSAL if not images and "Follow-up" in prompt else "CLEAN")
    job = upload.run()
    assert job["status"] == "failed"
    assert "model policy check (Layer 3)" in job["error"] and "page 2" in job["error"]
    items = _items(upload.rules, "L3")
    assert [(i["source"], i["entity_type"]) for i in items] == [("UPLOAD", "UNKNOWN")]
    assert items[0]["context_excerpt"].startswith("Upload job-up, page 2 (text): ")
    assert TCKN not in items[0]["context_excerpt"]
    assert upload.state.alerts == [("layer3_block", 1)]
    assert not _published(upload.storage)


def test_an_upload_l3_text_item_stores_the_strict_excerpt(upload, monkeypatch):
    # Layer 1 detects the e-mail only, so the name and the date reach Layer 3 raw.
    monkeypatch.setattr(app_module, "detector", _Gliner([(EMAIL, "EMAIL", 0.95)]))
    calls = []
    monkeypatch.setattr(app_module.review_queue, "strict_excerpt",
                        _recording(app_module.review_queue.strict_excerpt, calls))
    upload.bedrock.reply = lambda prompt, images: REFUSAL if not images else "CLEAN"
    job = upload.run(_pdf([[f"Hasta adi {NAME}", f"e-posta {EMAIL}",
                            "dogum tarihi 12.03.1985"]]))
    assert job["status"] == "failed"
    (item,) = _items(upload.rules, "L3")
    excerpt = item["context_excerpt"]
    assert excerpt.startswith("Upload job-up, page 1 (text): ")
    for marker in (NAME, "Ayse", "Kaya", EMAIL, "12.03.1985", "1985"):
        assert marker not in excerpt, marker
    assert re.search(r"<PII:EMAIL:[0-9a-f]{8,64}>", excerpt)
    assert "adi" in excerpt and "dogum tarihi" in excerpt
    assert calls, "the upload L3 text path did not use strict_excerpt"


def _recording(func, calls):
    def wrapper(*args, **kwargs):
        calls.append(1)
        return func(*args, **kwargs)
    return wrapper


def test_an_unexpected_answer_fails_closed_as_layer3(upload):
    upload.bedrock.reply = "Here is a summary of the document."
    job = upload.run()
    assert job["status"] == "failed"
    assert "Layer 3" in job["error"]
    assert [i["entity_type"] for i in _items(upload.rules, "L3")] == ["UNKNOWN"]
    assert not _published(upload.storage)


@pytest.mark.parametrize("reply", ["CLEAN", "clean", "CLEAN.", "**CLEAN**", " CLEAN\n"])
def test_clean_is_read_tolerantly_and_nothing_else_is(reply):
    assert app_module._check_verdict(reply) == "clean"


@pytest.mark.parametrize("reply", ["", "CLEAN, but the name is visible", "Not CLEAN",
                                   "OK",
                                   # The shapes the live model gave before the strict
                                   # format: an explanation around the verdict.
                                   "I examined the image. All personal data fields are "
                                   "covered by black boxes.\n\nCLEAN",
                                   "The redacted fields are covered. However, two values "
                                   "appear in the clear.\n\n" + REFUSAL,
                                   '{"entities": [{"type": "FACE"}]}'])
def test_anything_but_clean_or_the_refusal_is_unexpected(reply):
    assert app_module._check_verdict(reply) == "unexpected"


@pytest.mark.parametrize("reply, types", [
    (REFUSAL, ["UNKNOWN"]),
    (REFUSAL + ' {"entities": [{"type": "STUDENT_ID"}]}', ["STUDENT_ID"]),
    (REFUSAL + ' {"entities": [{"type": "IMEI"}, {"type": "FACE"}]}', ["IMEI", "FACE"]),
])
def test_the_refusal_line_is_refused_and_its_types_are_read(reply, types):
    assert app_module._check_verdict(reply) == "refused"
    assert [t for t, _m in app_module.review_queue.sentinel_findings(reply)] == types


def test_the_image_instruction_asks_for_exactly_the_format_the_parser_accepts():
    # One line, CLEAN or the refusal, nothing else: what _check_verdict accepts.
    instruction = app_module.UPLOAD_IMAGE_CHECK_INSTRUCTION
    assert "exactly one line and nothing else" in instruction
    assert "CLEAN" in instruction and "Mode 1 refusal" in instruction
    assert "Do not" in instruction and "explain" in instruction


def test_the_text_instruction_asks_for_the_raw_list_then_the_verdict():
    instruction = app_module.UPLOAD_TEXT_CHECK_INSTRUCTION
    assert '{"raw": ["TYPE", ...]}' in instruction
    assert "CLEAN if the list is empty" in instruction and "Mode 1 refusal" in instruction
    assert "Do not explain" in instruction


@pytest.mark.parametrize("reply, verdict, types", [
    ('{"raw": []}\nCLEAN', "clean", []),
    ("CLEAN", "clean", []),
    ('{"raw": ["TC_KIMLIK"]}\n' + REFUSAL, "refused", ["TC_KIMLIK"]),
    ('{"raw": ["NAME", "PHONE"]}\nCLEAN', "refused", ["NAME", "PHONE"]),
    ('{"raw": []}\n' + REFUSAL, "refused", ["UNKNOWN"]),
    (REFUSAL, "refused", ["UNKNOWN"]),
    ('{"raw": []}', "unexpected", ["UNKNOWN"]),
    ("Here is a summary of the document.", "unexpected", ["UNKNOWN"]),
    ('{"raw": []}\nThe page is fine.\nCLEAN', "clean", []),
    ('I checked it.\nCLEAN', "unexpected", ["UNKNOWN"]),
])
def test_the_text_answer_is_refused_on_any_listed_type_and_clean_only_on_an_empty_list(
        reply, verdict, types):
    got, findings = app_module._text_check_verdict(reply)
    assert got == verdict
    assert [t for t, _m in findings] == types


def test_the_image_instruction_example_is_parsed_as_a_refusal_with_types():
    example = app_module.UPLOAD_IMAGE_CHECK_INSTRUCTION.split("for example: ", 1)[1]
    example = example.split("\n", 1)[0]
    assert example.startswith(REFUSAL)
    assert app_module._check_verdict(example) == "refused"
    assert app_module.review_queue.sentinel_findings(example) == [("FACE", None)]


def test_a_bedrock_error_fails_the_job_without_a_review_item(upload):
    upload.bedrock.raises = BedrockError("Bedrock converse call failed")
    job = upload.run()
    assert job["status"] == "failed"
    assert job["error"] == ("The document was not published: the Layer 2 and Layer 3 "
                            "checks could not be completed.")
    assert _items(upload.rules) == []
    rows = upload.rules.get_audit_log(limit=20)["rows"]
    assert any("BedrockError" in (r["reason"] or "") for r in rows)
    assert not _published(upload.storage)


def test_the_deadline_fails_the_job(upload, monkeypatch):
    monkeypatch.setattr(app_module, "UPLOAD_CHECK_DEADLINE_S", -1.0)
    job = upload.run()
    assert job["status"] == "failed"
    assert upload.bedrock.calls == []
    rows = upload.rules.get_audit_log(limit=20)["rows"]
    assert any("deadline" in (r["reason"] or "") for r in rows)


def test_long_text_is_chunked_and_every_chunk_must_pass(upload, monkeypatch):
    monkeypatch.setattr(app_module, "UPLOAD_TEXT_CHUNK_CHARS", 300)
    monkeypatch.setattr(app_module, "UPLOAD_TEXT_CHUNK_OVERLAP", 40)
    lines = [f"Line {n}: the clinic opens at nine and closes at five." for n in range(40)]
    data = _pdf([lines])
    job = upload.run(data)
    assert job["status"] == "complete", job.get("error")
    chunks = [c["guard_text"] for c in upload.bedrock.text_calls]
    assert len(chunks) >= 6
    assert all(len(c) <= 300 for c in chunks)
    # A text-layer page is checked as one run of words (its line breaks as spaces).
    text = job["tokenized_text"].replace("\n", " ")
    assert all(c in text for c in chunks)
    assert chunks[0] == text[:len(chunks[0])] and text.endswith(chunks[-1])

    # A refusal on one middle chunk only still fails the job.
    upload.bedrock.calls.clear()
    target = chunks[len(chunks) // 2]
    upload.bedrock.reply = lambda prompt, _images: REFUSAL if target in prompt else "CLEAN"
    job = upload.run(data, job_id="job-two")
    assert job["status"] == "failed"


# --------------------------------------------------------------------------- #
# Images: Layer 3
# --------------------------------------------------------------------------- #
def test_a_face_on_page_2_fails_the_job_with_an_l3_upload_image_item(upload):
    def reply(_prompt, images):
        if images and len(upload.bedrock.image_calls) == 2:
            return REFUSAL + ' {"entities": [{"type": "FACE", "text": "a smiling man"}]}'
        return "CLEAN"

    upload.bedrock.reply = reply
    job = upload.run()
    assert job["status"] == "failed"
    assert "image of page 2" in job["error"]
    items = _items(upload.rules, "L3")
    assert [(i["source"], i["entity_type"]) for i in items] == [("UPLOAD_IMAGE", "FACE")]
    assert items[0]["matched_text"] is None
    assert items[0]["context_excerpt"] == "Upload job-up, page 2 (image): "
    assert "smiling" not in str(items[0])
    assert not _published(upload.storage)
    assert upload.state.alerts == [("layer3_block", 1)]


def test_a_model_without_image_input_fails_the_page(upload, monkeypatch):
    calls = []

    class _Converse:
        def converse(self, **kwargs):
            calls.append(kwargs)
            return {"output": {"message": {"content": [{"text": "CLEAN"}]}}}

        def apply_guardrail(self, **kwargs):
            return {"action": "NONE", "outputs": [], "assessments": [{}]}

    text_only = sorted(TEXT_ONLY_MODELS)[0]
    monkeypatch.setattr(app_module, "bedrock", BedrockClient(
        model_id=text_only, region="eu-central-1", guardrail_id="gr", client=_Converse()))
    job = upload.run()
    assert job["status"] == "failed"
    assert not _published(upload.storage)
    assert all(not any("image" in b or "image" in b.get("guardContent", {})
                       for b in k["messages"][-1]["content"]) for k in calls)
    rows = upload.rules.get_audit_log(limit=20)["rows"]
    assert any("image of page 1" in (r["reason"] or "") for r in rows)


# --------------------------------------------------------------------------- #
# What leaves the Local Zone
# --------------------------------------------------------------------------- #
def test_only_tokenized_text_and_redacted_renditions_are_sent(upload):
    data = _pdf(_TWO_PAGES)
    job = upload.run(data)
    assert job["status"] == "complete", job.get("error")
    result = upload.state.results[-1]
    originals = upload.redact.rasterize(data, "application/pdf",
                                        dpi=app_module.settings.raster_dpi)
    sent_images = [c["images"][0] for c in upload.bedrock.image_calls]
    assert len(sent_images) == len(result.page_images) == 2
    for index, (fmt, sent) in enumerate(sent_images):
        assert (fmt, sent) == app_module._page_check_image(result.page_images[index])
        assert sent != app_module._page_check_image(originals[index].image)[1]
        assert data not in sent
    for call in upload.bedrock.text_calls:
        for raw in (NAME, EMAIL, TCKN):
            assert raw not in call["prompt"] and raw not in call["guard_text"]
    for call in upload.bedrock.calls:
        sent = (call["prompt"] or "") + (call["guard_text"] or "")
        assert data not in sent.encode("utf-8", "ignore")


def test_page_check_image_falls_back_to_jpeg_and_fails_when_too_large(monkeypatch):
    from PIL import Image

    image = Image.new("RGB", (64, 64), "black")
    fmt, data = app_module._page_check_image(image)
    assert fmt == "png" and data.startswith(b"\x89PNG")
    monkeypatch.setattr(app_module, "MAX_IMAGE_BYTES", 1)
    with pytest.raises(ValueError):
        app_module._page_check_image(image)


# --------------------------------------------------------------------------- #
# Rule spans win the merge
# --------------------------------------------------------------------------- #
def test_a_turkish_pattern_wins_an_overlap_with_a_higher_scoring_gliner_span():
    assert turkish_patterns.tckn_valid(TCKN)
    text = f"Kimlik No {TCKN} kayitli"
    start = text.index(TCKN)
    gliner = [{"type": "NATIONAL_ID", "start": start - 3, "end": start + 11,
               "score": 0.995, "raw_type": "national id"}]
    merged = merge_detections(text, gliner, turkish_patterns.detect(text))
    assert len(merged) == 1
    span = merged[0]
    assert span["type"] == "TC_KIMLIK"
    assert span["raw_type"] == "TR_PATTERN:TCKN"
    assert span["score"] == turkish_patterns.SCORE
    assert span["start"] == start - 3 and span["end"] == start + 11  # the union


def test_a_custom_pattern_wins_an_overlap_with_a_gliner_span():
    text = "Ref AB-1234 here"
    gliner = [{"type": "NAME", "start": 4, "end": 11, "score": 0.97, "raw_type": "person"}]
    rule = [{"type": "HEALTH_RECORD", "start": 4, "end": 11, "score": 1.0,
             "raw_type": "CUSTOM_PATTERN:7"}]
    merged = merge_detections(text, gliner, rule)
    assert [(m["type"], m["raw_type"], m["score"]) for m in merged] == [
        ("HEALTH_RECORD", "CUSTOM_PATTERN:7", 1.0)]


def test_two_gliner_spans_still_merge_by_score():
    text = "Ali Veli"
    a = {"type": "NAME", "start": 0, "end": 8, "score": 0.6, "raw_type": "person"}
    b = {"type": "ADDRESS", "start": 0, "end": 8, "score": 0.8, "raw_type": "address"}
    merged = merge_detections(text, [a], [b])
    assert [(m["type"], m["score"]) for m in merged] == [("ADDRESS", 0.8)]


def test_on_the_upload_path_the_pattern_type_and_certainty_win_and_skip_the_checker(
        upload, monkeypatch):
    def checker(_region, candidate):
        upload.state.checked.append(candidate.get("type"))
        return False

    upload.state.verifier = checker
    monkeypatch.setattr(app_module, "detector", _Gliner(
        _DEFAULT_GLINER + [(f"No: {TCKN}", "NATIONAL_ID", 0.64)]))
    job = upload.run()
    assert job["status"] == "complete", job.get("error")
    assert "TC_KIMLIK" in job["pii_summary"]
    assert "NATIONAL_ID" not in job["pii_summary"]
    assert job["pii_confidence"]["TC_KIMLIK"]["min_detector"] == turkish_patterns.SCORE
    assert "TC_KIMLIK" not in upload.state.checked
    assert TCKN not in job["tokenized_text"]


# --------------------------------------------------------------------------- #
# Feedback loop for the low-confidence checker
# --------------------------------------------------------------------------- #
def test_every_span_the_checker_clears_becomes_an_l1_check_item(upload, monkeypatch):
    def checker(_region, candidate):
        upload.state.checked.append(candidate.get("type"))
        return False  # "not PII"

    upload.state.verifier = checker
    monkeypatch.setattr(app_module, "detector", _Gliner(
        [(NAME, "NAME", 0.41), (EMAIL, "EMAIL", 0.95)]))
    job = upload.run(_pdf(_UNLABELLED_NAME_PAGE))
    assert job["status"] == "complete", job.get("error")
    assert upload.state.checked == ["NAME"]
    items = _items(upload.rules, "L1_CHECK")
    assert len(items) == 1
    item = items[0]
    assert item["source"] == "UPLOAD" and item["entity_type"] == "NAME"
    assert item["matched_text"] == NAME
    excerpt = item["context_excerpt"]
    assert excerpt.startswith("Upload job-up, page 1: the low-confidence check cleared "
                              "this span (GLiNER score 0.41): ")
    assert NAME not in excerpt and EMAIL not in excerpt
    assert "[NAME]" in excerpt and "[EMAIL]" in excerpt
    listed = TestClient(app_module.app).get("/admin/review-queue").json()["items"]
    assert NAME not in str(listed)


def test_a_cleared_span_item_can_be_allowlisted_or_turned_into_a_rule(upload, monkeypatch):
    upload.state.verifier = lambda _region, _candidate: False
    monkeypatch.setattr(app_module, "detector", _Gliner([(NAME, "NAME", 0.41)]))
    upload.run(_pdf(_UNLABELLED_NAME_PAGE))
    item = _items(upload.rules, "L1_CHECK")[0]
    client = TestClient(app_module.app)
    resp = client.post(f"/admin/review-queue/{item['id']}/approve", json={"kind": "literal"})
    assert resp.status_code == 200, resp.text
    pattern = next(p for p in upload.rules.list_custom_patterns_admin()
                   if p["id"] == resp.json()["pattern_id"])
    assert pattern["source"] == f"review item #{item['id']}, Layer 1 check UPLOAD"


def test_no_span_cleared_means_no_l1_check_item(upload):
    upload.state.verifier = lambda _region, _candidate: True
    job = upload.run()
    assert job["status"] == "complete", job.get("error")
    assert _items(upload.rules, "L1_CHECK") == []


# --------------------------------------------------------------------------- #
# Bedrock client image blocks
# --------------------------------------------------------------------------- #
class _Capture:
    def __init__(self):
        self.kwargs = None
        self.guarded = []

    def converse(self, **kwargs):
        self.kwargs = kwargs
        return {"output": {"message": {"content": [{"text": "CLEAN"}]}}}

    def apply_guardrail(self, **kwargs):
        self.guarded.append(kwargs)
        return {"action": "NONE", "outputs": [], "assessments": [{}]}


def test_invoke_adds_image_blocks_after_the_text():
    capture = _Capture()
    client = BedrockClient(model_id="eu.anthropic.claude-opus-4-8", region="eu-central-1",
                           client=capture)
    assert client.invoke("check", images=[("png", b"\x89PNG1")]) == "CLEAN"
    content = capture.kwargs["messages"][-1]["content"]
    assert content[0] == {"text": "check"}
    assert content[1] == {"image": {"format": "png", "source": {"bytes": b"\x89PNG1"}}}


@pytest.mark.parametrize("model, images", [
    ("eu.amazon.nova-micro-v1:0", [("png", b"x")]),
    ("eu.anthropic.claude-opus-4-8", [("bmp", b"x")]),
    ("eu.anthropic.claude-opus-4-8", [("png", b"")]),
])
def test_invoke_refuses_images_it_cannot_send_before_calling(model, images):
    capture = _Capture()
    client = BedrockClient(model_id=model, region="eu-central-1", client=capture)
    with pytest.raises(BedrockError):
        client.invoke("check", images=images)
    assert capture.kwargs is None


def test_invoke_refuses_an_image_over_the_converse_limit(monkeypatch):
    import orchestrator.bedrock_client as bc

    monkeypatch.setattr(bc, "MAX_IMAGE_BYTES", 4)
    client = BedrockClient(model_id="eu.anthropic.claude-opus-4-8", region="eu-central-1",
                           client=_Capture())
    with pytest.raises(BedrockError):
        client.invoke("check", images=[("png", b"12345")])


def test_offsets_map_through_the_text_policy_replacements():
    edits = [(2, 5, 10), (8, 9, 1)]
    assert app_module._map_offset(0, edits) == 0
    assert app_module._map_offset(5, edits) == 12
    assert app_module._map_offset(9, edits) == 16


def test_text_segments_fall_back_to_the_whole_text():
    result = SimpleNamespace(page_text_starts=[], page_images=[object()])
    assert app_module._upload_text_segments(result, "abc", []) == [(1, "abc")]
    result = SimpleNamespace(page_text_starts=[0, 50], page_images=[1, 2])
    assert app_module._upload_text_segments(result, "short", []) == [(None, "short")]


def test_review_sources_and_layers_accept_uploads():
    from rulesdb import models

    assert {"UPLOAD", "UPLOAD_IMAGE"} <= set(models.REVIEW_SOURCES)
    assert "L1_CHECK" in models.REVIEW_LAYERS
    sql = models.ALTER_LAYER_REVIEW_ITEMS_LAYERS
    assert "DROP CONSTRAINT IF EXISTS layer_review_items_source_check" in sql
    assert "'UPLOAD_IMAGE'" in sql and "'L1_CHECK'" in sql


def test_invoke_guards_only_the_given_text_and_images():
    capture = _Capture()
    client = BedrockClient(model_id="eu.anthropic.claude-opus-4-8", region="eu-central-1",
                           guardrail_id="gr", client=capture)
    client.invoke("instruction", guard_text="document")
    assert capture.kwargs["messages"][-1]["content"] == [
        {"text": "instruction"}, {"text": "document"}]
    assert capture.guarded[0]["source"] == "INPUT"
    assert capture.guarded[0]["content"] == [{"text": {"text": "document"}}]
    image = {"format": "jpeg", "source": {"bytes": b"\xff\xd8j"}}
    client.invoke("instruction", images=[("jpeg", b"\xff\xd8j")], guard_images=True)
    assert capture.kwargs["messages"][-1]["content"] == [
        {"text": "instruction"}, {"image": image}]
    assert capture.guarded[2]["source"] == "INPUT"
    assert capture.guarded[2]["content"] == [{"image": image}]
    assert "guardrailConfig" not in capture.kwargs


def test_invoke_without_a_guardrail_keeps_the_guard_content_blocks():
    capture = _Capture()
    client = BedrockClient(model_id="eu.anthropic.claude-opus-4-8", region="eu-central-1",
                           client=capture)
    client.default_guardrail_id = None
    client.invoke("instruction", guard_text="document")
    assert capture.kwargs["messages"][-1]["content"] == [
        {"text": "instruction"}, {"guardContent": {"text": {"text": "document"}}}]
    assert capture.guarded == [] and "guardrailConfig" not in capture.kwargs


def test_a_guarded_image_must_be_png_or_jpeg():
    capture = _Capture()
    client = BedrockClient(model_id="eu.anthropic.claude-opus-4-8", region="eu-central-1",
                           client=capture)
    with pytest.raises(BedrockError):
        client.invoke("check", images=[("webp", b"x")], guard_images=True)
    assert capture.kwargs is None


# --------------------------------------------------------------------------- #
# Upload Layer 2 review items: mapped type and masked excerpt
# --------------------------------------------------------------------------- #
def _guardrail_on(value: str, guardrail_type: str):
    def raises(prompt, _images):
        if value in prompt:
            return GuardrailInterventionError(
                "PII_DETECTED: blocked", source="INPUT",
                assessments={"gr": {"sensitiveInformationPolicy": {"piiEntities": [
                    {"type": guardrail_type, "match": value, "action": "BLOCKED"}]}}})
        return None
    return raises


@pytest.mark.parametrize("guardrail_type, canonical", [
    ("EMAIL", "EMAIL"), ("CREDIT_DEBIT_CARD_CVV", "CREDIT_CARD_CVV"),
    ("MAC_ADDRESS", "MAC_ADDRESS"), ("INTERNATIONAL_BANK_ACCOUNT_NUMBER", "IBAN"),
])
def test_an_upload_l2_item_has_the_mapped_type_and_a_masked_excerpt(
        upload, guardrail_type, canonical):
    upload.rules.add_rule("EMAIL", action=Action.IGNORE)
    upload.bedrock.raises = _guardrail_on(EMAIL, guardrail_type)
    job = upload.run()
    assert job["status"] == "failed"
    (item,) = _items(upload.rules, "L2")
    assert item["entity_type"] == canonical
    excerpt = item["context_excerpt"]
    assert excerpt and excerpt.startswith("Upload job-up, page 1 (text): ")
    assert f"[{canonical}]" in excerpt
    for raw in (EMAIL, NAME):
        assert raw not in excerpt
    listed = TestClient(app_module.app).get("/admin/review-queue").json()["items"]
    assert listed[0]["context_excerpt"] == excerpt
    assert EMAIL not in str(listed)


def test_a_content_filter_block_is_typed_by_its_filter_with_an_excerpt(upload):
    upload.bedrock.raises = GuardrailInterventionError(
        "PII_DETECTED: blocked", source="INPUT",
        assessments={"gr": {"contentPolicy": {"filters": [
            {"type": "PROMPT_ATTACK", "confidence": "LOW", "action": "BLOCKED"}]}}})
    job = upload.run()
    assert job["status"] == "failed"
    (item,) = _items(upload.rules, "L2")
    assert item["entity_type"] == "PROMPT_ATTACK"
    assert item["context_excerpt"].startswith("Upload job-up, page 1 (text): ")
    assert NAME not in item["context_excerpt"] and EMAIL not in item["context_excerpt"]


def test_the_upload_text_keeps_no_digit_of_a_masked_identifier(upload):
    job = upload.run()
    assert job["status"] == "complete", job.get("error")
    text = job["tokenized_text"]
    assert TCKN not in text
    line = next(seg for seg in text.splitlines() if seg.startswith("TC Kimlik No"))
    assert not any(ch.isdigit() for ch in line), line


def test_upload_layer2_knows_the_tokens_of_this_jobs_text_policies(upload):
    job = upload.run()
    assert job["status"] == "complete", job.get("error")
    minted = frozenset(find_tokens(job["tokenized_text"]))
    assert minted
    assert upload.bedrock.calls
    for call in upload.bedrock.calls:
        assert call["kwargs"]["known_tokens"] == minted


def test_text_layer_pages_are_checked_as_one_run_of_words_and_ocr_pages_with_lines():
    """Layer 1 sees the text-layer lines; Layers 2 and 3 see a text-layer page as one
    run of words (a short label line before a token reads as a name to the guardrail).
    OCR pages keep their lines for the checks."""
    tokenized = "Öğrenci / Student\n<PII:NAME:ab>\nTC\n\nScan line one\nline two"
    result = SimpleNamespace(page_text_starts=[0, 36], page_images=[1, 2],
                             page_text_sources=["text_layer", "ocr"])
    assert app_module._upload_text_segments(result, tokenized, []) == [
        (1, "Öğrenci / Student <PII:NAME:ab> TC"), (2, "Scan line one\nline two")]
    result.page_text_sources = []
    assert app_module._upload_text_segments(result, tokenized, []) == [
        (1, "Öğrenci / Student\n<PII:NAME:ab>\nTC"), (2, "Scan line one\nline two")]
