"""Pictures the vision model checked and found no personal data in: described in the
document text, never redacted."""
from types import SimpleNamespace

from PIL import Image

from orchestrator import entity_policy, picture_refs
from redactor import redact, visual_pii
from redactor.visual_pii import PictureAnswer, STATUS_NONE, STATUS_OK


def _page():
    image = Image.new("RGB", (800, 1000), "white")
    image.paste(Image.new("RGB", (300, 220), (90, 120, 160)), (100, 100))
    return image


PDF_BOXES = [(100, 100, 400, 320)]


def _detect(answer):
    return visual_pii.detect_pictures(_page(), lambda _png: answer, pdf_boxes=PDF_BOXES,
                                      pdf_zoom=1.0)


def test_a_clean_picture_with_a_description_comes_back_described():
    found = _detect(PictureAnswer(STATUS_NONE, description="a slide with a network diagram"))
    assert len(found) == 1
    item = found[0]
    assert item["described"] is True and item["type"] == visual_pii.DESCRIBED_TYPE
    assert item["description"] == "a slide with a network diagram" and item["boxes"]


def test_a_clean_picture_without_a_description_comes_back_as_nothing():
    assert _detect(PictureAnswer(STATUS_NONE)) == []


def test_a_labelled_picture_is_not_described():
    found = _detect(PictureAnswer(STATUS_OK, frozenset({"FACE"}), "headshot"))
    assert [f.get("described") for f in found] == [None]


def test_the_redactor_never_redacts_a_described_picture():
    described = {"type": visual_pii.DESCRIBED_TYPE, "described": True, "text": "",
                 "boxes": [[1, 2, 3, 4]], "picture": 0, "description": "a chart"}
    face = {"type": "FACE", "text": "", "boxes": [[5, 6, 7, 8]], "picture": 1}

    def detector(_image, _pictures=None):
        return [described, face]

    findings, ok, _failure, _seconds, kept = redact._timed_visual_call(detector, _page(), 0)
    assert ok and [f["type"] for f in findings] == ["FACE"]
    assert [k["description"] for k in kept] == ["a chart"]
    checked, ok2, _ = redact._call_visual_detector_checked(detector, _page(), 0)
    assert ok2 and [f["type"] for f in checked] == ["FACE"]


def test_described_lines_mask_long_numbers_and_respect_the_limit():
    pictures = [{"page": 0, "description": "a gauge showing 123456"},
                {"page": 2, "description": "a bar chart."},
                {"page": 3, "description": ""}]
    text = picture_refs.described_lines(pictures)
    assert text.splitlines() == [
        "[Picture on page 1: a gauge showing [NUMBER]. Checked in the Local Zone: no "
        "personal data found, not redacted.]",
        "[Picture on page 3: a bar chart. Checked in the Local Zone: no personal data "
        "found, not redacted.]"]
    assert picture_refs.described_lines(pictures, limit=1).count("\n") == 0
    assert picture_refs.described_lines(pictures, limit=0) == ""


def test_the_upload_text_carries_a_line_for_a_described_picture(monkeypatch):
    from orchestrator import app

    monkeypatch.setattr(app, "_layer1_document_detect", lambda text, rules=None: [])
    result = SimpleNamespace(pictures=[], page_images=[_page()],
                             described_pictures=[{"page": 0, "description": "a slide"}])
    text, refs, mappings = app._picture_reference_text("job1", result)
    assert refs == [] and mappings == []
    assert text == ("[Picture on page 1: a slide. Checked in the Local Zone: no personal "
                    "data found, not redacted.]")


def test_the_type_table_tells_the_model_how_to_answer_about_pictures():
    table = entity_policy.render_type_table()
    assert table.endswith(entity_policy.PICTURE_LINES_NOTE)
    assert "Do not mention tokens" in table


def test_one_photo_checked_as_region_and_whole_image_gets_one_line():
    pictures = [{"page": 0, "description": "close-up portrait of a tabby cat",
                 "box": [100, 50, 560, 700]},
                {"page": 0, "description": "a tabby cat looking at the camera",
                 "box": [0, 0, 620, 752]}]
    lines = picture_refs.described_lines(pictures).splitlines()
    assert lines == ["[Picture on page 1: a tabby cat looking at the camera. Checked in the "
                     "Local Zone: no personal data found, not redacted.]"]


def test_two_charts_with_the_same_description_at_different_places_keep_two_lines():
    pictures = [{"page": 0, "description": "A bar chart.", "box": [0, 0, 100, 100]},
                {"page": 0, "description": "a bar chart", "box": [300, 300, 400, 400]},
                {"page": 1, "description": "a bar chart", "box": [0, 0, 100, 100]}]
    assert len(picture_refs.described_lines(pictures).splitlines()) == 3


def test_a_clean_area_that_is_a_redacted_picture_gets_no_clean_line():
    redacted = [{"page": 0, "box": [0, 0, 640, 700], "types": ["FACE"]}]
    described = [{"page": 0, "description": "people at a booth", "box": [120, 60, 520, 640]},
                 {"page": 0, "description": "a bar chart", "box": [700, 0, 900, 200]}]
    lines = picture_refs.described_lines(described, redacted=redacted).splitlines()
    assert len(lines) == 1 and "a bar chart" in lines[0]


def test_a_clean_whole_image_around_a_redacted_face_gets_no_clean_line():
    redacted = [{"page": 0, "box": [100, 100, 400, 450], "types": ["FACE"]}]
    described = [{"page": 0, "description": "a photo of an office", "box": [0, 0, 420, 470]}]
    assert picture_refs.described_lines(described, redacted=redacted) == ""


def test_a_redacted_picture_on_another_page_does_not_hide_a_clean_one():
    redacted = [{"page": 1, "box": [0, 0, 100, 100], "types": ["FACE"]}]
    described = [{"page": 0, "description": "a chart", "box": [0, 0, 100, 100]}]
    assert len(picture_refs.described_lines(described, redacted=redacted).splitlines()) == 1


def test_separate_pictures_on_a_page_keep_their_lines():
    pictures = [{"page": 0, "description": "a bar chart", "box": [0, 0, 100, 100]},
                {"page": 0, "description": "a pie chart", "box": [300, 300, 400, 400]}]
    assert len(picture_refs.described_lines(pictures).splitlines()) == 2


def _redacted(page, box, types, description="headshot of a man in a suit"):
    return {"page": page, "box": box, "types": types, "description": description}


def test_one_photo_found_as_region_and_whole_image_is_one_redacted_picture():
    pictures = [_redacted(0, [120, 60, 520, 640], ["FACE"]),
                _redacted(0, [0, 0, 640, 700], ["FACE"])]
    merged = picture_refs.distinct_redacted(pictures)
    assert len(merged) == 1 and merged[0]["box"] == [0, 0, 640, 700]
    refs = picture_refs.references(pictures, [Image.new("RGB", (640, 700))], lambda t: "blur")
    assert len(refs) == 1 and refs[0]["redacted"] == "FACE (blurred)"


def test_merged_redacted_pictures_keep_every_type():
    pictures = [_redacted(0, [10, 10, 100, 100], ["SIGNATURE"]),
                _redacted(0, [0, 0, 200, 200], ["FACE"])]
    assert picture_refs.distinct_redacted(pictures)[0]["types"] == ["FACE", "SIGNATURE"]


def test_separate_redacted_pictures_and_pages_stay_separate():
    pictures = [_redacted(0, [0, 0, 100, 100], ["FACE"]),
                _redacted(0, [300, 300, 400, 400], ["FACE"]),
                _redacted(1, [0, 0, 100, 100], ["FACE"])]
    assert len(picture_refs.distinct_redacted(pictures)) == 3


def test_the_upload_card_counts_one_photo_once(monkeypatch):
    from orchestrator import app

    result = SimpleNamespace(pictures=[_redacted(0, [120, 60, 520, 640], ["FACE"]),
                                       _redacted(0, [0, 0, 640, 700], ["FACE"])],
                             described_pictures=[])
    actions = app._upload_actions({}, result, lambda t: "blur")
    assert actions["pictures"] == {"blur": 1, "box": 0, "ignore": 0}


def _bars(x0, page=0, descriptions=("a simple vertical gray bar", "a simple vertical bar chart",
                                     "a simple vertical gray bar", "a simple bar chart",
                                     "a simple vertical gray bar")):
    # Five bars of one chart on a scan, 50 px wide with 14 px gaps (as the picture
    # finder returns them), bottoms aligned.
    return [{"page": page, "description": d, "kind": "region",
             "box": [x0 + i * 64, 900 - 40 * i, x0 + i * 64 + 50, 1100]}
            for i, d in enumerate(descriptions)]


def test_the_bars_of_one_chart_on_a_scan_are_one_picture():
    lines = picture_refs.described_lines(_bars(146)).splitlines()
    assert lines == ["[Picture on page 1: a simple vertical gray bar. Checked in the Local Zone: "
                     "no personal data found, not redacted.]"]


def test_two_charts_side_by_side_are_two_pictures():
    lines = picture_refs.described_lines(_bars(146) + _bars(584)).splitlines()
    assert len(lines) == 2


def test_separate_pictures_far_apart_are_not_grouped():
    pictures = [{"page": 0, "description": "a logo", "box": [0, 0, 100, 100]},
                {"page": 0, "description": "a map", "box": [400, 0, 500, 100]},
                {"page": 0, "description": "a chart", "box": [0, 400, 100, 500]}]
    assert len(picture_refs.described_lines(pictures).splitlines()) == 3


def test_grouping_never_crosses_pages():
    pictures = _bars(146, page=0)[:2] + _bars(146, page=1)[:2]
    assert len(picture_refs.described_lines(pictures).splitlines()) == 2


def test_the_card_counts_a_scanned_chart_once():
    from orchestrator import app

    result = SimpleNamespace(pictures=[], described_pictures=_bars(146) + _bars(584))
    assert app._upload_actions({}, result, lambda t: "blur")["pictures_clean"] == 2


def test_two_embedded_pdf_charts_side_by_side_are_two_pictures():
    # Two 80 mm charts 10 mm apart on an A4 page at 150 dpi (as the E2E document).
    pictures = [{"page": 0, "description": "bar chart with five vertical bars",
                 "kind": "pdf_image", "box": [118, 236, 591, 531]},
                {"page": 0, "description": "bar chart with five vertical bars",
                 "kind": "pdf_image", "box": [650, 236, 1122, 531]}]
    assert len(picture_refs.described_lines(pictures).splitlines()) == 2


def test_scanned_regions_further_apart_than_the_gap_cap_stay_separate():
    pictures = [{"page": 0, "description": "a chart", "kind": "region", "box": [0, 0, 300, 300]},
                {"page": 0, "description": "a chart", "kind": "region", "box": [350, 0, 650, 300]}]
    assert len(picture_refs.described_lines(pictures).splitlines()) == 2
