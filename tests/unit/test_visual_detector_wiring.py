# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The seam between the vision model and the redactor (``_build_visual_detector``).

Pictures are found without a model; each is cropped and classified with one call. A
picture with any label comes back as a whole-rectangle finding on the full-resolution
page; an unreadable answer comes back as a black-box finding; a failed call raises.
"""
from __future__ import annotations

import base64
import importlib.util
import io

import pytest
from PIL import Image

import orchestrator.app as app_module
from orchestrator import litellm_client as lc
from redactor.redact import PdfPictures
from redactor.visual_pii import TooManyPictures, VisionUnavailable
from throwaway import _throwaway_secret

pytestmark = pytest.mark.skipif(importlib.util.find_spec("cv2") is None,
                                reason="picture finding needs opencv-python-headless")

FULL = (1654, 2339)            # an A4 page at 200 DPI
PHOTO = (900, 1200, 1300, 1700)  # full-resolution pixels


def _page() -> Image.Image:
    page = Image.new("RGB", FULL, (250, 250, 250))
    x0, y0, x1, y1 = PHOTO
    for x in range(x0, x1, 4):
        for y in range(y0, y1, 4):
            shade = 40 + ((x * 7 + y * 13) % 120)
            page.paste((shade, shade, shade + 20), (x, y, x + 4, y + 4))
    return page


@pytest.fixture()
def detector(monkeypatch):
    """``_build_visual_detector`` wired to one scripted answer per picture call."""
    sent = []

    def build(answer="[]", fail=False):
        monkeypatch.setattr(app_module.vision_client, "base_url", "http://vl/v1")
        monkeypatch.setattr(app_module.vision_client, "api_key", _throwaway_secret())

        def fake(payload):
            sent.append(payload)
            if fail:
                raise TimeoutError("VL host timed out")
            return answer

        monkeypatch.setattr(app_module.vision_client, "_completion_fn", fake)
        return app_module._build_visual_detector()

    build.sent = sent
    return build


def _sent_image(payload) -> Image.Image:
    url = payload["messages"][0]["content"][0]["image_url"]["url"]
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


def test_no_vision_model_means_no_detector(monkeypatch):
    monkeypatch.setattr(app_module.vision_client, "base_url", "")
    assert app_module._build_visual_detector() is None


def test_each_picture_is_one_call_with_the_picture_prompt(detector):
    detect = detector('{"labels": [], "description": "grey pattern"}')
    found = detect(_page(), None)
    # Clean pictures come back described only, never as something to redact.
    assert found and all(f.get("described") and f["description"] == "grey pattern"
                         for f in found)
    assert detector.sent, "no picture was classified"
    for payload in detector.sent:
        assert payload["messages"][0]["content"][1]["text"] == lc.PICTURE_PROMPT
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        assert 448 <= max(_sent_image(payload).size) <= 896


def test_a_face_redacts_the_whole_picture_on_the_full_page(detector):
    detect = detector('{"labels": ["FACE"], "description": "portrait"}')
    findings = detect(_page(), None)
    faces = [f for f in findings if f["type"] == "FACE"]
    assert faces and all(f["text"] == "" and len(f["boxes"]) == 1 for f in faces)
    x0, y0, x1, y1 = PHOTO
    assert any(b[0] <= x0 and b[1] <= y0 and b[2] >= x1 and b[3] >= y1
               for f in faces for b in f["boxes"]), [f["boxes"] for f in faces]
    assert all(f["description"] == "portrait" for f in faces)


@pytest.mark.parametrize("label, etype", [("STAMP", "STAMP"), ("PHI", "HEALTH_RECORD"),
                                          ("SIGNATURE", "SIGNATURE")])
def test_labels_map_to_their_policy_types(detector, label, etype):
    findings = detector(f'{{"labels": ["{label}"], "description": "x"}}')(_page(), None)
    assert findings and {f["type"] for f in findings} == {etype}


def test_an_unreadable_answer_is_a_black_box_over_the_picture(detector):
    findings = detector("I am not sure.")(_page(), None)
    assert findings and all(f["type"] == "OTHER" and f["treatment"] == "box"
                            and f["unreadable"] for f in findings)


def test_a_failed_call_raises(detector):
    with pytest.raises(VisionUnavailable):
        detector(fail=True)(_page(), None)


def test_pdf_placements_are_the_candidates(detector):
    detect = detector('{"labels": ["FACE"], "description": "id photo"}')
    zoom = 200 / 72
    box = (350 * zoom, 80 * zoom, 470 * zoom, 240 * zoom)
    findings = detect(Image.new("RGB", FULL, (255, 255, 255)), PdfPictures([box], zoom))
    assert len(detector.sent) == 1
    (x0, y0, x1, y1), = findings[0]["boxes"]
    assert x0 <= box[0] and y0 <= box[1] and x1 >= box[2] and y1 >= box[3]
    assert x1 - box[2] < 3 and box[0] - x0 < 3


def test_a_page_with_too_many_pictures_raises(detector, monkeypatch):
    monkeypatch.setenv("VISION_MAX_PICTURES_PER_PAGE", "2")
    detect = detector('{"labels": []}')
    zoom = 200 / 72
    boxes = [(100.0 * i, 100.0, 100.0 * i + 90, 190.0) for i in range(1, 5)]
    with pytest.raises(TooManyPictures):
        detect(Image.new("RGB", FULL, (255, 255, 255)), PdfPictures(boxes, zoom))
    assert detector.sent == [], "nothing is classified on a page over the limit"


def test_descriptions_are_never_logged(detector, caplog):
    detect = detector('{"labels": ["FACE"], "description": "badge of Ahmet Yilmaz"}')
    with caplog.at_level("DEBUG"):
        detect(_page(), None)
    assert not any("Ahmet" in r.getMessage() for r in caplog.records)
