# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Static guard: raw user text must not reach Bedrock before tokenization.

A Layer 1 detector built on Bedrock would send every raw chat message and every page
of document text out of the Local Zone before anything was tokenized. These checks
read the backend source (AST, no imports) and fail if that shape appears:

* the Bedrock detector module or class reappears, or any ``*Detector`` is built from
  or refers to a Bedrock client;
* ``app.detector`` is built from anything other than the GLiNER factory;
* ``/chat`` passes anything other than the tokenized ``outbound`` text to
  ``bedrock.invoke``, or calls it before detection;
* the upload check sends anything other than the tokenized text (after the Layer 1
  text policies) and the redacted page images;
* a new ``.invoke(...)`` on a Bedrock client appears anywhere in the backend outside
  the reviewed call sites listed in ``_ALLOWED_BEDROCK_INVOKES``.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterator, List, Tuple

BACKEND = Path(__file__).resolve().parents[2] / "backend"
APP = BACKEND / "orchestrator" / "app.py"

# (module path relative to backend/, enclosing function) for every reviewed call that
# sends text to Bedrock. Adding to this list needs a reason in review:
#   app.py chat                       -> the tokenized ``outbound`` text (checked below)
#   app.py _upload_layer_checks       -> an upload's tokenized text and its redacted
#                                          page images (checked below)
_ALLOWED_BEDROCK_INVOKES = {
    ("orchestrator/app.py", "chat"),
    ("orchestrator/app.py", "_upload_layer_checks"),
}


def _modules() -> Iterator[Tuple[Path, ast.Module]]:
    for path in sorted(BACKEND.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        yield path, ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _rel(path: Path) -> str:
    return path.relative_to(BACKEND).as_posix()


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def _functions(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def test_the_bedrock_detector_is_gone():
    assert not (BACKEND / "orchestrator" / "detector.py").exists()
    offenders: List[str] = []
    for path, tree in _modules():
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Name):
                names = [node.id]
            elif isinstance(node, ast.Attribute):
                names = [node.attr]
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names]
                if isinstance(node, ast.ImportFrom) and node.module:
                    names.append(node.module)
            elif isinstance(node, ast.ClassDef):
                names = [node.name]
            for name in names:
                if name == "PIIDetector" or name.endswith("orchestrator.detector") \
                        or name == "detector" and isinstance(node, ast.ImportFrom):
                    offenders.append(f"{_rel(path)}:{node.lineno} {name}")
    assert not offenders, offenders


def test_no_detector_is_built_from_or_holds_a_bedrock_client():
    offenders: List[str] = []
    for path, tree in _modules():
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name.endswith("Detector"):
                body = ast.get_source_segment(source, node) or ""
                if "bedrock" in body.lower():
                    offenders.append(f"{_rel(path)}:{node.lineno} class {node.name}")
            if isinstance(node, ast.Call):
                callee = _dotted(node.func).rsplit(".", 1)[-1]
                if callee.endswith("Detector"):
                    for arg in list(node.args) + [k.value for k in node.keywords]:
                        if "bedrock" in _dotted(arg).lower():
                            offenders.append(f"{_rel(path)}:{node.lineno} {callee}(bedrock)")
                    for kw in node.keywords:
                        if kw.arg and "bedrock" in kw.arg.lower():
                            offenders.append(f"{_rel(path)}:{node.lineno} {callee}({kw.arg}=)")
    gliner = (BACKEND / "orchestrator" / "gliner_detector.py").read_text(encoding="utf-8")
    assert "bedrock_client" not in gliner and "boto3" not in gliner
    assert not offenders, offenders


def test_app_detector_is_the_gliner_factory():
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    assigned = [
        node.value for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "detector" for t in node.targets)
    ]
    assert len(assigned) == 1, "app.py must assign the module-level detector exactly once"
    value = assigned[0]
    assert isinstance(value, ast.Call)
    assert _dotted(value.func) in ("detector_from_env", "GlinerDetector")
    assert not value.args and not value.keywords


def _chat_function() -> ast.FunctionDef:
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    for fn in _functions(tree):
        if fn.name == "chat":
            return fn
    raise AssertionError("chat() not found in app.py")


def test_chat_sends_bedrock_only_the_tokenized_outbound_text_after_detection():
    fn = _chat_function()
    invokes = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
               and _dotted(n.func) == "bedrock.invoke"]
    assert len(invokes) == 1, "exactly one Bedrock call is expected in /chat"
    call = invokes[0]
    assert call.args and isinstance(call.args[0], ast.Name) and call.args[0].id == "outbound"
    for arg in list(call.args) + [k.value for k in call.keywords]:
        for sub in ast.walk(arg):
            assert _dotted(sub) != "request.message", "raw message passed to Bedrock"

    outbound_sources = [
        n.value for n in ast.walk(fn)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "outbound" for t in n.targets)
    ]
    assert len(outbound_sources) == 1
    assert _dotted(outbound_sources[0]) == "decision.outbound_text"

    detect_calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
                    and _dotted(n.func) == "_detect_or_refuse"]
    assert len(detect_calls) == 1
    assert _dotted(detect_calls[0].args[0]) == "request.message"
    assert detect_calls[0].lineno < call.lineno


def test_detect_or_refuse_raises_instead_of_returning_empty():
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    fn = next(f for f in _functions(tree) if f.name == "_detect_or_refuse")
    for node in ast.walk(fn):
        if isinstance(node, ast.ExceptHandler):
            assert _dotted(node.type) == "DetectionUnavailable"
            assert any(isinstance(n, ast.Raise) for n in ast.walk(node))
            assert not any(isinstance(n, ast.Return) for n in ast.walk(node))
        assert "bedrock" not in _dotted(node).lower()


def test_no_unreviewed_bedrock_invoke_in_the_backend():
    found = set()
    unexpected: List[str] = []
    for path, tree in _modules():
        if _rel(path) == "orchestrator/bedrock_client.py":
            continue
        for fn in _functions(tree):
            for node in ast.walk(fn):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                    continue
                if node.func.attr != "invoke":
                    continue
                target = _dotted(node.func.value).lower()
                if "bedrock" not in target:
                    continue
                key = (_rel(path), fn.name)
                found.add(key)
                if key not in _ALLOWED_BEDROCK_INVOKES:
                    unexpected.append(f"{key[0]}:{node.lineno} in {fn.name}()")
    assert not unexpected, f"unreviewed Bedrock calls: {unexpected}"
    assert found == _ALLOWED_BEDROCK_INVOKES


def test_the_upload_check_sends_only_tokenized_text_and_redacted_pages():
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    fn = next(f for f in _functions(tree) if f.name == "_upload_layer_checks")
    invokes = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
               and _dotted(n.func) == "bedrock.invoke"]
    assert len(invokes) == 2, "one text call and one image call are expected"
    text_call, image_call = sorted(invokes, key=lambda n: n.lineno)
    # Text: the fixed instruction and, guarded, a chunk cut from the tokenized pages.
    assert _dotted(text_call.args[0]) == "UPLOAD_TEXT_CHECK_INSTRUCTION"
    assert [(k.arg, _dotted(k.value)) for k in text_call.keywords] == [
        ("guard_text", "chunk"), ("known_tokens", "known_tokens")]
    # Image: the fixed instruction and the encoded redacted page (guarded), nothing else.
    assert _dotted(image_call.args[0]) == "UPLOAD_IMAGE_CHECK_INSTRUCTION"
    assert [k.arg for k in image_call.keywords] == ["images", "guard_images", "known_tokens"]
    encoders = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
                and _dotted(n.func) == "_page_check_image"]
    assert len(encoders) == 1 and _dotted(encoders[0].args[0]) == "image"

    upload = next(f for f in _functions(tree) if f.name == "_process_upload")
    checks = [n for n in ast.walk(upload) if isinstance(n, ast.Call)
              and _dotted(n.func) == "_upload_layer_checks"]
    assert len(checks) == 1
    segments, pages = checks[0].args[1], checks[0].args[2]
    # The checked text is the page segments of the tokenized text, plus the picture
    # lines (orchestrator.picture_refs) when the document has redacted pictures.
    assert _dotted(segments) == "text_segments"
    built = [n for n in ast.walk(upload) if isinstance(n, ast.Assign)
             and any(_dotted(t) == "text_segments" for t in n.targets)]
    first = next(n.value for n in built if isinstance(n.value, ast.Call))
    assert _dotted(first.func) == "_upload_text_segments"
    assert _dotted(first.args[1]) == "tokenized_text"
    assert all("picture_text" in ast.unparse(n.value) for n in built if n.value is not first)
    assert _dotted(pages) == "result.page_images"
    stores = [n for n in ast.walk(upload) if isinstance(n, ast.Call)
              and _dotted(n.func) == "storage.put_bytes"
              and ("redacted" in ast.unparse(n.args[0]) or "picture" in ast.unparse(n.args[0])
                   or _dotted(n.args[0]) == "key")]
    assert len(stores) >= 2 and all(s.lineno > checks[0].lineno for s in stores), \
        "the redacted rendition and pictures must be stored only after the Layer 2/3 checks"
