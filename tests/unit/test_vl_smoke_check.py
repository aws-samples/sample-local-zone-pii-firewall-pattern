# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""scripts/backend-checks/vl_smoke_check.py: one picture classification and one
embedding through the VL host's middleware, with the app's own clients.

The HTTP calls are answered by a fake ``requests.post``; the check must PASS only on
a JSON picture answer with a ``labels`` list and a 768-float embedding, and report a
reason without any value otherwise.
"""
from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest
import requests

import check_common
from throwaway import _throwaway_secret

_CHECK = Path(__file__).resolve().parents[2] / "scripts" / "backend-checks" / "vl_smoke_check.py"
_ARGS = ["http://10.0.2.30:8000", "gemma-4-e2b-it", "nomic-embed-text-v1.5"]


class _Resp:
    def __init__(self, payload, status=200):
        self._payload, self.status_code = payload, status

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def _run(monkeypatch, capsys, picture_answer, embedding, args=None):
    sent = []

    def fake_post(url, data=None, **_kw):
        body = json.loads(data.decode("utf-8"))
        sent.append((url, body))
        if url.endswith("/v1/chat/completions"):
            return _Resp({"choices": [{"message": {"content": picture_answer}}]})
        return _Resp({"data": [{"embedding": embedding}]})

    monkeypatch.setattr(check_common, "prepare_backend", lambda: None)
    monkeypatch.setenv("LITELLM_MASTER_KEY", _throwaway_secret())
    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(sys, "argv", [str(_CHECK), *(args or _ARGS)])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(_CHECK), run_name="__main__")
    return stopped.value.code, capsys.readouterr().out.strip(), sent


def test_a_json_picture_answer_and_a_768_float_embedding_pass(monkeypatch, capsys):
    code, out, sent = _run(monkeypatch, capsys,
                           '{"labels": [], "description": "two shapes"}', [0.1] * 768)
    assert code == 0
    assert out == "VL_SMOKE=PASS picture_labels=0 embedding_dim=768"
    (chat_url, chat), (embed_url, embed) = sent
    assert chat_url == "http://10.0.2.30:8000/v1/chat/completions"
    assert chat["model"] == "gemma-4-e2b-it"
    assert chat["chat_template_kwargs"] == {"enable_thinking": False}
    assert chat["messages"][0]["content"][0]["type"] == "image_url"
    assert embed_url == "http://10.0.2.30:8000/v1/embeddings"
    assert embed == {"model": "nomic-embed-text-v1.5", "input": "ping"}


@pytest.mark.parametrize("answer, reason", [
    ("FACE", "picture-answer-not-json"),
    ('["FACE"]', "picture-answer-without-labels"),
    ('{"description": "x"}', "picture-answer-without-labels"),
])
def test_a_picture_answer_that_is_not_json_with_labels_fails(monkeypatch, capsys, answer,
                                                             reason):
    code, out, _ = _run(monkeypatch, capsys, answer, [0.1] * 768)
    assert code == 1 and out == f"VL_SMOKE=FAIL reason={reason}"


def test_an_embedding_of_another_width_fails(monkeypatch, capsys):
    code, out, _ = _run(monkeypatch, capsys, '{"labels": []}', [0.1] * 384)
    assert code == 1 and out == "VL_SMOKE=FAIL reason=embedding-call-failed"


def test_a_model_name_with_shell_characters_is_refused(monkeypatch, capsys):
    code, out, sent = _run(monkeypatch, capsys, "{}", [], args=[_ARGS[0], "x;y", _ARGS[2]])
    assert code == 1 and out == "VL_SMOKE=FAIL reason=model-name" and sent == []
