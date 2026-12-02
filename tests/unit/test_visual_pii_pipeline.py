# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Picture detection and the vision safety check inside ``redact_document``.

Uses a fake vision transport behind the real ``LiteLLMClient`` parsing, so the model's
answer goes through exactly the code a deployed Backend runs:

* each picture on an image page is classified with one call;
* a FACE picture is blurred whole (the default image policy) and published, a STAMP
  picture is boxed whole;
* an unreadable answer boxes the whole picture and the page is still published;
* a failed call leaves the page unverifiable;
* a text-layer page without images never reaches the model;
* redacted pictures come back in ``result.pictures`` with their description, which
  the entities do not carry;
* safety check off: never called; on: called with the REDACTED page, and only
  ``{"leak": false}`` publishes; a failed call fails the page closed.
"""
from __future__ import annotations

import importlib.util
import io
import threading
import time

import pytest
from PIL import Image

import orchestrator.app as app_module
from redactor.redact import (
    PageLeakSuspected,
    PageUnverifiable,
    redact_document,
)
from throwaway import _throwaway_secret

pytestmark = pytest.mark.skipif(importlib.util.find_spec("cv2") is None,
                                reason="picture finding needs opencv-python-headless")

SIZE = (600, 800)
FACE = '{"labels": ["FACE"], "description": "portrait photo"}'
NONE = '{"labels": [], "description": "pattern"}'


def _photo_png() -> bytes:
    """A synthetic, non-uniform 'photo' so a blur is measurable."""
    image = Image.new("RGB", SIZE, (240, 240, 240))
    for x in range(150, 450):
        for y in range(200, 400):
            if (x // 6 + y // 6) % 2:
                image.putpixel((x, y), (20, 20, 20))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


class FakeVision:
    """Answers the picture question and the safety check, and records each call
    with the image it was shown."""

    def __init__(self, picture=NONE, safety='{"leak": false}', fail_picture=False,
                 fail_safety=False):
        from orchestrator import litellm_client as lc

        self.picture, self.safety = picture, safety
        self.fail_picture, self.fail_safety = fail_picture, fail_safety
        self.picture_prompt = lc.PICTURE_PROMPT
        self.calls = []  # (kind, decoded PIL image)

    def __call__(self, payload):
        import base64

        content = payload["messages"][0]["content"]
        url = content[0]["image_url"]["url"]
        image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
        kind = "picture" if content[1]["text"] == self.picture_prompt else "safety"
        self.calls.append((kind, image))
        if kind == "picture":
            if self.fail_picture:
                raise TimeoutError("VL host timed out")
            return self.picture
        if self.fail_safety:
            raise TimeoutError("VL host timed out")
        return self.safety

    def kinds(self):
        return [k for k, _ in self.calls]


@pytest.fixture
def vision(monkeypatch):
    def install(fake: FakeVision):
        client = app_module.vision_client
        monkeypatch.setattr(client, "base_url", "http://vl/v1")
        monkeypatch.setattr(client, "api_key", _throwaway_secret())
        monkeypatch.setattr(client, "_completion_fn", fake)
        monkeypatch.setattr(app_module, "_record_unmapped_safely", lambda *a, **k: None)
        return fake

    return install


def _run(fake_vision_installed, data=None, content_type="image/png", *, safety=False,
         detector=lambda _t: [], ocr=None, policy_resolver=None):
    return redact_document(
        data if data is not None else _photo_png(), content_type, detector,
        visual_detector=app_module._build_visual_detector(),
        safety_checker=app_module._build_safety_checker() if safety else None,
        ocr=ocr or (lambda _image: []),
        policy_resolver=policy_resolver,
    )


# --------------------------------------------------------------------------- #
# Picture detection
# --------------------------------------------------------------------------- #
def test_a_face_picture_on_an_image_page_is_blurred_whole_and_published(vision):
    fake = vision(FakeVision(picture=FACE))
    result = _run(fake)
    page = result.page_images[0]
    assert set(fake.kinds()) == {"picture"}
    assert "FACE" in [e["type"] for e in result.entities]
    # Blurred, not boxed: the checkerboard inside is smoothed to mid-grey.
    lo, hi = page.crop((200, 250, 400, 350)).convert("L").getextrema()
    assert hi - lo < 80, "the face region was not blurred"
    assert page.getpixel((300, 300)) != (0, 0, 0), "a face is blurred, not boxed"
    # The whole picture is covered: its corners are inside a blurred rectangle.
    assert any(b[0] <= 150 and b[1] <= 200 and b[2] >= 449 and b[3] >= 399
               for b in result.page_boxes[0]["blur"]), result.page_boxes[0]


def test_a_stamp_picture_is_boxed_by_default(vision):
    fake = vision(FakeVision(picture='{"labels": ["STAMP"], "description": "seal"}'))
    result = _run(fake, policy_resolver=app_module._build_image_policy_resolver())
    assert result.page_boxes[0]["box"] and not result.page_boxes[0]["blur"]
    assert result.page_images[0].getpixel((300, 300)) == (0, 0, 0)


def test_the_model_is_shown_crops_of_the_clean_original(vision):
    fake = vision(FakeVision(picture=FACE))
    _run(fake)
    for _kind, shown in fake.calls:
        assert 448 <= max(shown.size) <= 896
        lo, hi = shown.convert("L").getextrema()
        assert hi - lo > 150, "the model saw a modified picture"


def test_an_unreadable_answer_boxes_the_whole_picture_and_publishes(vision):
    fake = vision(FakeVision(picture="I see a person."))
    result = _run(fake)
    assert result.page_images and result.page_boxes[0]["box"]
    assert {e["type"] for e in result.entities} == {"OTHER"}
    assert result.page_images[0].getpixel((300, 300)) == (0, 0, 0)


def test_a_failed_picture_call_makes_the_page_unverifiable(vision):
    fake = vision(FakeVision(fail_picture=True))
    with pytest.raises(PageUnverifiable, match="vision model call failed"):
        _run(fake)


def test_no_visual_pii_publishes_the_page_unchanged(vision):
    fake = vision(FakeVision(picture=NONE))
    result = _run(fake)
    assert result.page_images and result.boxes_redacted == 0
    assert result.pictures == []


def test_redacted_pictures_carry_their_description_outside_the_entities(vision):
    fake = vision(FakeVision(picture=FACE))
    result = _run(fake)
    assert result.pictures and all(p["description"] == "portrait photo"
                                   for p in result.pictures)
    assert all(p["page"] == 0 and "FACE" in p["types"] and len(p["box"]) == 4
               for p in result.pictures)
    assert not any("description" in e for e in result.entities)


def test_a_text_layer_page_without_images_never_calls_the_model(vision):
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    doc.new_page().insert_text((72, 100), "Hasta: Ahmet Yilmaz", fontsize=14)
    data = doc.tobytes()
    doc.close()
    fake = vision(FakeVision(picture=FACE))
    result = _run(fake, data, "application/pdf")
    assert fake.calls == [] and result.pages_vision_scanned == 0


def test_a_text_layer_page_classifies_only_its_embedded_image(vision):
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Hasta: Ahmet Yilmaz", fontsize=14)
    page.insert_image(fitz.Rect(350, 80, 470, 230), stream=_photo_png())
    placed = [v * 200 / 72 for v in page.get_image_info()[0]["bbox"]]
    data = doc.tobytes()
    doc.close()
    fake = vision(FakeVision(picture=FACE))
    result = _run(fake, data, "application/pdf")
    assert fake.kinds() == ["picture"]
    (x0, y0, x1, y1), = result.page_boxes[0]["blur"]
    assert x0 <= placed[0] and y0 <= placed[1] and x1 >= placed[2] and y1 >= placed[3]
    assert max(placed[0] - x0, placed[1] - y0, x1 - placed[2], y1 - placed[3]) < 3


# --------------------------------------------------------------------------- #
# Concurrency (the visual call overlaps the text path)
# --------------------------------------------------------------------------- #
def test_the_vision_call_overlaps_the_text_path():
    def ocr(_image):
        time.sleep(0.3)
        return [("Ahmet Yilmaz", (0, 0, 200, 40))]

    def visual(_image, _pictures=None):
        time.sleep(0.3)
        return []

    started = time.time()
    redact_document(_photo_png(), "image/png", lambda _t: [], ocr=ocr,
                    visual_detector=visual)
    assert time.time() - started < 0.55, "the two paths ran serially"


def test_the_vision_call_runs_on_another_thread():
    seen = {}

    def visual(_image, _pictures=None):
        seen["thread"] = threading.current_thread().name
        return []

    redact_document(_photo_png(), "image/png", lambda _t: [], visual_detector=visual)
    assert seen["thread"] != threading.current_thread().name


# --------------------------------------------------------------------------- #
# Safety check on the redacted page
# --------------------------------------------------------------------------- #
def test_the_safety_check_off_is_never_called(vision):
    fake = vision(FakeVision(picture=FACE))
    _run(fake, safety=False)
    assert "safety" not in fake.kinds()


def test_the_safety_check_on_is_called_with_the_redacted_page(vision):
    fake = vision(FakeVision(picture=FACE))
    result = _run(fake, safety=True)
    assert fake.kinds()[-1] == "safety" and fake.kinds().count("safety") == 1
    _kind, shown = fake.calls[-1]
    lo, hi = shown.crop((200, 250, 400, 350)).convert("L").getextrema()
    assert hi - lo < 80, "the safety check was shown the original, not the redaction"
    assert result.page_images


def test_the_safety_check_runs_on_a_text_layer_page_too(vision):
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    doc.new_page().insert_text((72, 100), "Randevu saati 14:30", fontsize=14)
    data = doc.tobytes()
    doc.close()
    fake = vision(FakeVision())
    _run(fake, data, "application/pdf", safety=True)
    assert fake.kinds() == ["safety"]


def test_a_reported_leak_fails_the_page_with_its_types(vision):
    fake = vision(FakeVision(safety='{"leak": true, "types": ["face"], '
                                    '"box": [0.2, 0.2, 0.4, 0.4]}'))
    with pytest.raises(PageLeakSuspected) as raised:
        _run(fake, safety=True)
    assert raised.value.types == ["FACE"]
    assert raised.value.box == (0.2, 0.2, 0.4, 0.4)
    assert "still visible" in str(raised.value)


@pytest.mark.parametrize("answer", ['Sure: {"leak": false}', '{"leak": "no"}', "{}",
                                    '{"leak": false, "types": ["NAME"]}'])
def test_any_answer_other_than_a_valid_no_leak_blocks_the_page(vision, answer):
    fake = vision(FakeVision(safety=answer))
    with pytest.raises(PageLeakSuspected, match="did not clear"):
        _run(fake, safety=True)


def test_unknown_safety_types_are_reported_as_other(vision):
    fake = vision(FakeVision(safety='{"leak": true, "types": ["Ahmet Yilmaz"]}'))
    with pytest.raises(PageLeakSuspected) as raised:
        _run(fake, safety=True)
    assert raised.value.types == ["OTHER"], "model text never becomes a type label"


def test_a_failed_safety_call_fails_the_page_closed(vision):
    fake = vision(FakeVision(fail_safety=True))
    with pytest.raises(PageUnverifiable, match="safety check is on and its call failed") \
            as raised:
        _run(fake, safety=True)
    assert not isinstance(raised.value, PageLeakSuspected)


def test_the_safety_check_on_without_a_vision_model_fails_the_page(monkeypatch):
    monkeypatch.setattr(app_module.vision_client, "base_url", "")
    with pytest.raises(PageUnverifiable, match="no vision model is configured"):
        redact_document(_photo_png(), "image/png", lambda _t: [],
                        ocr=lambda _i: [("Randevu", (0, 0, 100, 30))],
                        safety_checker=app_module._build_safety_checker())
