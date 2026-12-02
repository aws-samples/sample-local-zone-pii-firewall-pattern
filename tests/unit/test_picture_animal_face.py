"""A FACE-only picture answer whose own description names an animal and no person is
not redacted (redactor.visual_pii.clear_animal_face)."""
import pytest

from orchestrator import litellm_client as lc
from redactor.visual_pii import (STATUS_NONE, STATUS_OK, STATUS_UNREADABLE, PictureAnswer,
                                 clear_animal_face, parse_picture_answer)


def _face(description):
    return PictureAnswer(STATUS_OK, frozenset({"FACE"}), description)


@pytest.mark.parametrize("description", [
    "close-up portrait of a tabby cat", "A brown dog lying on grass",
    "Dark-furred primate sitting on leaf litter in a forest", "two kittens on a sofa",
    "A cow in a field", "Close-up of a chimpanzee's face",
])
def test_an_animal_only_description_clears_a_face_answer(description):
    answer = clear_animal_face(_face(description))
    assert answer.status == STATUS_NONE and not answer.labels and not answer.redact
    assert answer.animal_cleared and answer.description == description


@pytest.mark.parametrize("description", [
    "Black and white portrait of a woman holding a dog", "a man walking his dog",
    "child hugging a puppy", "A girl with her cat", "Headshot of a man smiling slightly",
    "A presentation setup with a screen and various equipment",  # no animal word
    "portrait of someone next to a horse", "a hand holding a kitten",
    "Portrait photo on an identity card with a cat logo", "", None,
])
def test_a_person_word_or_no_animal_word_keeps_the_face(description):
    answer = clear_animal_face(_face(description))
    assert answer.status == STATUS_OK and answer.labels == frozenset({"FACE"})
    assert not answer.animal_cleared


@pytest.mark.parametrize("answer", [
    PictureAnswer(STATUS_OK, frozenset({"FACE", "SIGNATURE"}), "a cat and a signature"),
    PictureAnswer(STATUS_OK, frozenset({"STAMP"}), "a stamp with a cat"),
    PictureAnswer(STATUS_UNREADABLE, description="a cat"),
    PictureAnswer(STATUS_NONE, description="a cat"),
])
def test_other_answers_are_unchanged(answer):
    assert clear_animal_face(answer) is answer


def test_words_are_matched_whole():
    # "catalogue" is not "cat", "dogma" is not "dog".
    assert clear_animal_face(_face("a catalogue cover about dogma")).labels == frozenset({"FACE"})


class _Client(lc.LiteLLMClient):
    def __init__(self, answers):
        self._answers, self.picture_max_tokens = list(answers), 64

    def _vision_answer(self, payload, what):
        return self._answers.pop(0)

    def _image_payload(self, *a, **k):
        return {}

    def _picture_payload(self, *a, **k):
        return {}


def test_classify_picture_does_not_redact_a_cat():
    answer = _Client(['{"labels": ["FACE"], "description": "close-up portrait of a tabby cat"}']
                     ).classify_picture(b"png")
    assert not answer.redact and answer.animal_cleared
    assert answer.description == "close-up portrait of a tabby cat"


def test_classify_picture_still_redacts_a_person_with_a_pet():
    answer = _Client(['{"labels": ["FACE"], "description": "a woman holding a cat"}']
                     ).classify_picture(b"png")
    assert answer.redact and answer.labels == frozenset({"FACE"})


def test_parse_then_clear_on_the_live_answer_format():
    raw = '```json\n{"labels": ["FACE"], "description": "close-up portrait of a tabby cat"}\n```'
    assert not clear_animal_face(parse_picture_answer(raw)).redact
