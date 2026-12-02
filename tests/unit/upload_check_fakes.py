# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""A recording stand-in for ``bedrock`` in upload tests (Layers 2 and 3 on an upload).

``_process_upload`` sends the tokenized text and every redacted page image through
``bedrock.invoke`` before it publishes anything. Upload tests that are about something
else install :class:`RecordingBedrock` so those checks answer CLEAN without AWS.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Union

Reply = Union[str, Callable[[str, Optional[list]], str]]


class RecordingBedrock:
    """Answers every call with ``reply`` (a string, or ``reply(prompt, images)``),
    or raises ``raises`` (an exception instance or a callable returning one), and
    records each call's prompt and image blocks."""

    def __init__(self, reply: Reply = "CLEAN", raises: Any = None,
                 model_id: str = "eu.anthropic.claude-opus-4-8") -> None:
        self.reply = reply
        self.raises = raises
        self.model_id = model_id
        self.calls: List[Dict[str, Any]] = []

    def invoke(self, prompt: str, system_prompt: Optional[str] = None,
               guardrail_id: Any = None, **kwargs: Any) -> str:
        """Record the call, then raise or answer as configured."""
        images = kwargs.get("images")
        guarded = kwargs.get("guard_text")
        self.calls.append({"prompt": prompt, "images": images, "guard_text": guarded,
                           "system_prompt": system_prompt, "guardrail_id": guardrail_id,
                           "kwargs": kwargs})
        # The callables see everything the model would: the prompt and the guarded text.
        seen = prompt if guarded is None else f"{prompt}\n{guarded}"
        if self.raises is not None:
            error = self.raises(seen, images) if callable(self.raises) else self.raises
            if error is not None:
                raise error
        if callable(self.reply):
            return self.reply(seen, images)
        return self.reply

    @property
    def text_calls(self) -> List[Dict[str, Any]]:
        """The calls that carried no image."""
        return [c for c in self.calls if not c["images"]]

    @property
    def image_calls(self) -> List[Dict[str, Any]]:
        """The calls that carried a page image."""
        return [c for c in self.calls if c["images"]]


def install_clean_bedrock(monkeypatch, app_module, *, stub_images: bool = False
                          ) -> RecordingBedrock:
    """Patch ``app_module.bedrock`` with a CLEAN-answering recorder.

    ``stub_images`` replaces the page encoder for fixtures whose fake redaction
    result carries placeholder objects instead of images.
    """
    fake = RecordingBedrock()
    monkeypatch.setattr(app_module, "bedrock", fake)
    if stub_images:
        monkeypatch.setattr(app_module, "_page_check_image",
                            lambda _image: ("png", b"\x89PNG-redacted-page"))
    return fake
