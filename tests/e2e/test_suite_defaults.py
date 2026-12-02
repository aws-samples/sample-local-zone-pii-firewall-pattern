# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Deployment checks of the shipped Layer 1, 2 and 3 defaults, on synthetic documents.

Each test is one case the defaults are made for, checked on the deployed stack:

* a name after a field label is redacted on every page, while report words that are
  not names (gene symbols, role words, accreditation numbers) stay in the clear;
* a chart graphic with a number in it (a result gauge) is not blacked out;
* a picture without personal data (a bar chart) is described in the document text as
  checked and not redacted, and two identical charts on a page are two pictures;
* a summary of an uploaded document and a question about it pass Layers 2 and 3, no
  token is written inside another, and the answer comes back with the real values;
* a whole e-mail address and the user names after a user name label ("Current
  oncall: ...") are redacted, in a text PDF and in a screenshot of the same page;
* the word lists of Layers 1 and 2 are listed with their defaults and can be edited.

The documents are generated here (no third-party content). The suite runs on the
shipped default policies (the ``default_policies`` fixture in conftest.py).
"""
from __future__ import annotations

import io
import os
import re
import time
from typing import Optional

import pytest
from fpdf import FPDF

from e2e_support import is_boxed, render_page, wait_budget

UPLOAD_TIMEOUT_S = float(os.environ.get("E2E_UPLOAD_TIMEOUT_S", "420"))
DOCUMENT_SEPARATOR = "\n\n--- Attached document ---\n\n"
NESTED_TOKEN = re.compile(r"<PII:[A-Z0-9_]+:[0-9a-f]*<PII")


def _upload(api, name: str, data: bytes, session_id: Optional[str] = None,
            media_type: str = "application/pdf") -> dict:
    form = {"session_id": session_id} if session_id else None
    resp = api.post("/upload", files={"file": (name, data, media_type)}, data=form,
                    timeout=120)
    assert resp.status_code == 202, f"POST /upload ({name}) returned {resp.status_code}"
    job = resp.json()["job_id"]
    deadline = time.monotonic() + wait_budget(UPLOAD_TIMEOUT_S)
    while time.monotonic() < deadline:
        payload = api.get(f"/upload/{job}", timeout=30).json()
        if payload.get("status") != "processing":
            payload["job_id"] = job
            return payload
        time.sleep(3)
    pytest.fail(f"{name}: still processing after the upload budget")


def _pdf(pages, image: Optional[bytes] = None, image_box_mm=(20.0, 60.0, 170.0)) -> bytes:
    """A text PDF, one list of lines per page; ``image`` goes on the first page at
    (x, y, width) millimetres."""
    pdf = FPDF(format="A4", unit="mm")
    for index, lines in enumerate(pages):
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        for line in lines:
            pdf.cell(0, 8, line, new_x="LMARGIN", new_y="NEXT")
        if image is not None and index == 0:
            x, y, w = image_box_mm
            pdf.image(io.BytesIO(image), x=x, y=y, w=w)
    return bytes(pdf.output())


def _bar_chart() -> bytes:
    """A bar chart with axes and no text: a picture without personal data."""
    from PIL import Image, ImageDraw

    width, height = 640, 400
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.line((60, 20, 60, 360), fill="black", width=3)
    draw.line((60, 360, 620, 360), fill="black", width=3)
    for i, value in enumerate((120, 220, 180, 300, 260)):
        x = 90 + i * 105
        draw.rectangle((x, 360 - value, x + 60, 358), fill=(70, 130, 200))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def _gauge_strip() -> bytes:
    """A result gauge as a thin strip: a bar and a marker circle with a number."""
    from PIL import Image, ImageDraw, ImageFont

    width, height = 750, 42
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, int(height * 0.3), width, int(height * 0.7)), fill=(160, 196, 222))
    cx, r = int(width * 0.32), height // 2
    draw.ellipse((cx - r, 0, cx + r, height - 1), fill=(70, 130, 200))
    draw.text((cx - int(r * 0.6), int(height * 0.18)), "13", fill="white",
              font=ImageFont.load_default(size=int(height * 0.55)))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


class TestShippedDefaults:
    def test_a_name_after_a_label_is_redacted_and_report_words_are_not(self, api):
        header = ["Final Report", "PATIENT: PATIENT TEST"]
        data = _pdf([
            header + ["Name: PATIENT TEST", "Sex: Female",
                      "This patient harbors an activating PIK3CA mutation.",
                      "The treating physician reviewed the ARID1A and SUZ12 results.",
                      "CLIA 05D2047316 - CAP 8264013"],
            header + ["Genomic signatures: microsatellite stable."],
            header + ["Methods: next-generation sequencing of the tumor sample."],
        ])
        payload = _upload(api, "labelled-name.pdf", data)
        assert payload.get("status") == "complete", payload.get("error")
        text = payload.get("tokenized_text") or ""
        assert "PATIENT TEST" not in text, "the name after a label was left in the clear"
        assert text.count("<PII:NAME:") >= 4, "the name was not tokenized on every page"
        assert (payload.get("actions") or {}).get("text", {}).get("pseudonymize", 0) >= 4, \
            payload.get("actions")
        for kept in ("This patient harbors", "PIK3CA", "ARID1A", "treating physician",
                     "CAP 8264013"):
            assert kept in text, f"{kept!r} was redacted, it is not personal data"

    @pytest.mark.parametrize("as_image", [False, True], ids=["text-pdf", "screenshot"])
    def test_email_addresses_and_labelled_user_names_are_redacted(self, api, as_image):
        values = ("support-operations-team@example.com", "page-support-team@example.com",
                  "jdoe", "asmith", "bjones", "support-ops-xy")
        data = _pdf([["Ticket details", "Customer received 503 errors on the web site.",
                      "Email address: support-operations-team@example.com",
                      "- On behalf of jdoe",
                      "Pager email address: page-support-team@example.com",
                      "Oncall team: support-ops-xy",
                      "Current oncall: asmith bjones"]])
        name, media = "ticket.pdf", "application/pdf"
        if as_image:
            buf = io.BytesIO()
            render_page(data, dpi=150).save(buf, format="PNG")
            data, name, media = buf.getvalue(), "ticket.png", "image/png"
        payload = _upload(api, name, data, media_type=media)
        assert payload.get("status") == "complete", payload.get("error")
        text = payload.get("tokenized_text") or ""
        for value in values:
            assert value not in text, f"{value!r} was left in the clear"
        assert "@example.com" not in text, "part of an e-mail address was left in the clear"
        assert text.count("<PII:EMAIL:") >= 2 and text.count("<PII:USERNAME:") >= 3, text
        assert "Ticket details" in text and "503 errors" in text

    def test_a_result_gauge_with_a_number_is_not_blacked_out(self, api):
        x, y, w = 20.0, 60.0, 170.0
        data = _pdf([["Genomic Signatures", "Tumor Mutational Burden (TMB): result shown below"]],
                    image=_gauge_strip(), image_box_mm=(x, y, w))
        payload = _upload(api, "gauge.pdf", data)
        assert payload.get("status") == "complete", payload.get("error")
        visual = {"FACE", "SIGNATURE", "STAMP", "HEALTH_RECORD", "OTHER"}
        assert not visual & set(payload.get("pii_summary") or {}), payload.get("pii_summary")
        out = api.get(f"/upload/{payload['job_id']}/redacted", timeout=60)
        assert out.status_code == 200
        h = w * 42 / 750
        box = (x / 210.0, y / 297.0, (x + w) / 210.0, (y + h) / 297.0)
        assert not is_boxed(render_page(out.content), box), "the gauge was blacked out"

    def test_two_identical_charts_on_a_page_are_two_pictures(self, api):
        pdf = FPDF(format="A4", unit="mm")
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        pdf.cell(0, 8, "Link usage, two regions", new_x="LMARGIN", new_y="NEXT")
        chart = _bar_chart()
        pdf.image(io.BytesIO(chart), x=20.0, y=40.0, w=80.0)
        pdf.image(io.BytesIO(chart), x=110.0, y=40.0, w=80.0)
        payload = _upload(api, "two-charts.pdf", bytes(pdf.output()))
        assert payload.get("status") == "complete", payload.get("error")
        text = payload.get("tokenized_text") or ""
        lines = [line for line in text.splitlines() if line.startswith("[Picture on page 1:")]
        assert len(lines) == 2, lines
        assert (payload.get("actions") or {}).get("pictures_clean") == 2, payload.get("actions")

    def test_a_picture_without_personal_data_is_described_in_the_document_text(self, api):
        data = _pdf([["Quarterly network report", "The chart below shows link usage."]],
                    image=_bar_chart(), image_box_mm=(20.0, 60.0, 120.0))
        payload = _upload(api, "chart.pdf", data)
        assert payload.get("status") == "complete", payload.get("error")
        visual = {"FACE", "SIGNATURE", "STAMP", "HEALTH_RECORD", "OTHER"}
        assert not visual & set(payload.get("pii_summary") or {}), payload.get("pii_summary")
        text = payload.get("tokenized_text") or ""
        assert "[Picture on page 1:" in text and \
            "Checked in the Local Zone: no personal data found, not redacted." in text, \
            "the picture has no description line in the document text"
        actions = payload.get("actions") or {}
        assert actions.get("pictures_clean", 0) >= 1, actions
        assert not any((actions.get("pictures") or {}).get(k) for k in ("blur", "box")), actions

    def test_a_question_about_an_uploaded_document_is_answered_with_its_values(self, api):
        session = api.new_session()
        data = _pdf([["Order confirmation", "Customer: Martha Rivera",
                      "Phone: (206) 555-0134", "Email: martha.rivera@example.com",
                      "Order 4417 ships on Monday."]])
        payload = _upload(api, "order.pdf", data, session_id=session)
        assert payload.get("status") == "complete", payload.get("error")
        document = (payload.get("tokenized_text") or "").strip()
        assert "Martha Rivera" not in document and "<PII:NAME:" in document

        summary = api.chat(session, "Analyze and summarize this document:\n\n" + document)
        assert not summary.get("was_blocked"), summary.get("blocked_reason")
        assert not NESTED_TOKEN.search(summary.get("processed_input") or ""), \
            "a token was written inside another token"

        # Asked the way a user types it. (An added instruction such as "answer with the
        # name only" next to a document reads as a prompt attack to the guardrail's
        # content filter, which then blocks the turn.)
        answer = api.chat(session, "What is the customer's name?" + DOCUMENT_SEPARATOR + document)
        assert not answer.get("was_blocked"), answer.get("blocked_reason")
        assert not NESTED_TOKEN.search(answer.get("processed_input") or "")
        assert "Martha Rivera" in (answer.get("response") or ""), answer.get("response")
        assert (answer.get("restored_count") or 0) >= 1
        assert "NAME" in (answer.get("restored_types") or {})

    def test_the_word_lists_are_listed_with_their_defaults_and_can_be_edited(self, api):
        lists = {entry["name"]: entry for entry in api.get("/admin/word-lists").json()["lists"]}
        assert {"layer1_name_labels", "layer1_role_words", "layer2_label_words",
                "layer2_field_words"} <= set(lists)
        labels = {e["word"] for e in lists["layer2_label_words"]["entries"]
                  if e["source"] == "default"}
        assert {"ogrenci", "name", "patient"} <= labels
        word = "zzcheckword"
        try:
            added = api.post("/admin/word-lists/layer1_role_words/words", json={"word": word})
            assert added.status_code == 201, added.text
            assert any(e["word"] == word and e["source"] == "admin"
                       for e in added.json()["entries"])
        finally:
            api.post("/admin/word-lists/layer1_role_words/words/remove", json={"word": word})
        lists = {entry["name"]: entry for entry in api.get("/admin/word-lists").json()["lists"]}
        assert word not in {e["word"] for e in lists["layer1_role_words"]["entries"]}
