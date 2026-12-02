# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Amazon Bedrock Runtime wrapper (Converse API).

Responsibilities
----------------
* Always inject the mandatory Layer 3 system prompt from
  ``src/config/system_prompt.txt`` on generation calls.
* Optionally run the Layer 2 Bedrock Guardrail (fail-closed PII block) as separate
  ``ApplyGuardrail`` checks on the input before the model call and on the reply
  after it.
* Convert a guardrail intervention into :class:`GuardrailInterventionError` so
  the orchestrator can fail closed and notify an admin.

The Converse API is authorized by the ``bedrock:InvokeModel`` IAM action and
``ApplyGuardrail`` by ``bedrock:ApplyGuardrail`` on the stack's guardrail; the
Backend instance role grants both (see ``infra/pii-firewall-stack.yaml``).
All traffic reaches Bedrock over the PrivateLink interface endpoint.
"""

from __future__ import annotations

import copy
import logging
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple

import boto3
import botocore.exceptions

from orchestrator.entity_policy import TYPE_TABLE_PLACEHOLDER, NAME_TYPE, render_type_table
from orchestrator.field_labels import in_colon_label, only_label_words
from orchestrator.layer1_filters import accreditation_values, only_common_words
from orchestrator.gliner_detector import split_windows
from orchestrator.masker import only_mask_characters
from orchestrator.tokenizer import TOKEN_RE

logger = logging.getLogger(__name__)

# src/orchestrator/bedrock_client.py -> src/config/system_prompt.txt
_SYSTEM_PROMPT_PATH = Path(__file__).resolve().parent.parent / "config" / "system_prompt.txt"

_DEFAULT_MODEL_ID = "eu.anthropic.claude-opus-4-8"
_DEFAULT_REGION = "eu-central-1"

# ---------------------------------------------------------------------------
# Allowlist of user-selectable models (model_id -> human-readable label).
#
# SECURITY: /chat accepts an OPTIONAL, client-supplied ``model`` override so the
# chat UI can switch models per message. Because that value crosses the trust
# boundary (browser -> API), it MUST be constrained to a known-good set: an
# unconstrained ``modelId`` would let a caller invoke arbitrary or unapproved
# models (cost, data-residency and policy-bypass risk). This dict is the single
# source of truth -- the /chat handler validates against it and the chat UI's
# model selector is populated from it (injected via the page runtime config).
#
# The non-Amazon entries are EU cross-region inference profiles (``eu.*``) to keep
# inference inside the sovereign (EU) boundary, matching the default region. The
# server-configured default (BEDROCK_MODEL_ID) is trusted and is NOT required to
# appear here; only the per-request override is constrained.
#
# NOTE: this list is curated for BREADTH of choice, so membership here does NOT
# guarantee a model is enabled/accessible in this account+region -- nor that the
# id string is exact for preview/unreleased entries (e.g. the GPT-5.x "Sol"/"Terra"
# ids are conceptual placeholders). If a selected profile is not available, Bedrock
# returns an error at invoke time (surfaced as BedrockError) and the selector simply
# degrades for that option rather than hiding it. Kimi K2 is omitted deliberately:
# it is only offered via a Marketplace-deployed endpoint (account-specific ARN), so
# there is no stable public model id to allowlist.
# ---------------------------------------------------------------------------
ALLOWED_MODELS = {
    # Anthropic Claude — EU profiles
    "eu.anthropic.claude-opus-5": "Claude Opus 5",
    "eu.anthropic.claude-opus-4-8": "Claude Opus 4.8",
    "eu.anthropic.claude-opus-4-7": "Claude Opus 4.7",
    "eu.anthropic.claude-opus-4-6-v1": "Claude Opus 4.6",
    "eu.anthropic.claude-opus-4-5-20251101-v1:0": "Claude Opus 4.5",
    "eu.anthropic.claude-sonnet-5": "Claude Sonnet 5",
    "eu.anthropic.claude-sonnet-4-6": "Claude Sonnet 4.6",
    "eu.anthropic.claude-sonnet-4-5-20250929-v1:0": "Claude Sonnet 4.5",
    "eu.anthropic.claude-sonnet-4-20250514-v1:0": "Claude Sonnet 4",
    "eu.anthropic.claude-haiku-4-5-20251001-v1:0": "Claude Haiku 4.5",
    # Anthropic Claude — Global profiles
    "global.anthropic.claude-fable-5": "Claude Fable 5",
    # OpenAI — Global profiles
    "global.openai.gpt-5.6-sol": "GPT-5.6 Sol",
    "global.openai.gpt-5.6-terra": "GPT-5.6 Terra",
    "global.openai.gpt-5.6-luna": "GPT-5.6 Luna",
    # Amazon Nova — EU profiles
    "eu.amazon.nova-pro-v1:0": "Nova Pro",
    "eu.amazon.nova-lite-v1:0": "Nova Lite",
    "eu.amazon.nova-2-lite-v1:0": "Nova 2 Lite",
    "eu.amazon.nova-micro-v1:0": "Nova Micro",
    # Meta Llama — EU profiles
    "eu.meta.llama3-2-3b-instruct-v1:0": "Llama 3.2 3B",
    "eu.meta.llama3-2-1b-instruct-v1:0": "Llama 3.2 1B",
    # Mistral — EU profile
    "eu.mistral.pixtral-large-2502-v1:0": "Pixtral Large",
}

# Provider grouping for the selector, in the order the groups should appear in the
# UI dropdown. The provider is DERIVED from the model-id namespace so ALLOWED_MODELS
# stays a flat id->label allowlist (its validation/membership contract is unchanged)
# while the UI can render grouped headers. Each tuple is (group label, id namespace
# token); the first matching token wins.
_MODEL_PROVIDERS: List[tuple] = [
    ("Anthropic", "anthropic."),
    ("Amazon", "amazon."),
    ("OpenAI", "openai."),
    ("Meta", "meta."),
    ("Mistral", "mistral."),
    ("DeepSeek", "deepseek."),
]

# Public view of the provider order, injected into the UI runtime config so the
# selector renders groups in this sequence (unknown providers are appended last).
MODEL_PROVIDER_ORDER: List[str] = [label for label, _token in _MODEL_PROVIDERS]


def is_allowed_model(model_id: str) -> bool:
    """Return ``True`` if ``model_id`` is a user-selectable (allowlisted) model."""
    return model_id in ALLOWED_MODELS


# Allowlisted models that take text only (no image content block in Converse; see
# each model card under https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html).
# An upload's page images are checked by the configured model; with one of these the
# page check fails closed instead of being skipped.
TEXT_ONLY_MODELS = frozenset({
    "eu.amazon.nova-micro-v1:0",
    "eu.meta.llama3-2-3b-instruct-v1:0",
    "eu.meta.llama3-2-1b-instruct-v1:0",
})

# Converse image block formats and the per-image size limit (3.75 MB):
# https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ImageBlock.html
IMAGE_FORMATS = ("png", "jpeg", "gif", "webp")
# Formats a guarded image accepts (a Converse guardContent block or an ApplyGuardrail
# image block):
# https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_GuardrailConverseImageBlock.html
# https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_GuardrailImageBlock.html
GUARD_IMAGE_FORMATS = ("png", "jpeg")
MAX_IMAGE_BYTES = 3_750_000


def accepts_images(model_id: str) -> bool:
    """False for a model known to take text only; see :data:`TEXT_ONLY_MODELS`."""
    return model_id not in TEXT_ONLY_MODELS


def model_provider(model_id: str) -> str:
    """Human-readable provider group for a model id (for the UI's grouped menu)."""
    for label, token in _MODEL_PROVIDERS:
        if token in model_id:
            return label
    return "Other"

# Sentinel distinguishing "argument not supplied" (use the configured default
# guardrail) from an explicit ``None`` (disable the guardrail for this call).
_USE_DEFAULT = object()


class BedrockError(RuntimeError):
    """Generic Bedrock invocation failure."""


class GuardrailInterventionError(BedrockError):
    """Raised when a Bedrock Guardrail blocks the request or response.

    This is the fail-closed signal: the orchestrator maps it to
    ``was_blocked=True`` and notifies an admin. ``source`` is ``"INPUT"`` or
    ``"OUTPUT"`` depending on which side tripped the guardrail, and
    ``assessments`` is THAT side's part of the trace. ``model_output`` is the reply
    the guardrail withheld (OUTPUT only; from the trace's ``modelOutput``). It can
    hold the value that was flagged, so it must never be logged or returned; the
    review queue only cuts a masked excerpt from it.
    """

    def __init__(
        self,
        message: str,
        *,
        source: str = "unknown",
        assessments: Optional[list] = None,
        blocked_text: Optional[str] = None,
        model_output: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.source = source
        self.assessments = assessments or []
        self.blocked_text = blocked_text
        self.model_output = model_output


def strip_prompt_comments(text: str) -> str:
    """``text`` without its leading ``#`` comment lines, stripped.

    Only the lines at the TOP of the file are comments; a ``#`` further down is
    policy text and is sent as written.
    """
    lines = text.splitlines()
    while lines and lines[0].lstrip().startswith("#"):
        lines.pop(0)
    return "\n".join(lines).strip()


def render_type_table_line(template: str) -> str:
    """``template`` with each line that is only :data:`TYPE_TABLE_PLACEHOLDER` replaced
    by the token type table (``entity_policy.render_type_table``: one line per type,
    the accepted admin descriptions included). A template without the line is
    returned unchanged."""
    if TYPE_TABLE_PLACEHOLDER not in template:
        return template
    table = render_type_table()
    return "\n".join(table if line.strip() == TYPE_TABLE_PLACEHOLDER else line
                     for line in template.split("\n"))


def _load_layer3_template() -> str:
    """The policy file with its comment header removed; the placeholder stays."""
    try:
        return strip_prompt_comments(_SYSTEM_PROMPT_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.error(
            "Layer 3 system prompt not found at %s; using minimal fallback policy.",
            _SYSTEM_PROMPT_PATH,
        )
        return (
            "MANDATORY SECURITY POLICY: Never emit raw PII. Work only with "
            "<PII:TYPE:HASH> tokens. If raw PII is present in the input, respond "
            "with exactly 'PII_DETECTED: request refused under data-sovereignty policy.'"
        )


def load_layer3_system_prompt() -> str:
    """Load the mandatory Layer 3 policy: comment header removed and the token type
    table rendered in place of its placeholder line, with a safe minimal fallback."""
    return render_type_table_line(_load_layer3_template())


class BedrockClient:
    """Thin, testable wrapper around ``bedrock-runtime`` Converse."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        region: Optional[str] = None,
        guardrail_id: Optional[str] = None,
        guardrail_version: Optional[str] = None,
        max_tokens: int = 1024,
        client: Any = None,
    ) -> None:
        self.model_id = model_id or os.environ.get("BEDROCK_MODEL_ID", _DEFAULT_MODEL_ID)
        self.region = (
            region
            or os.environ.get("BEDROCK_REGION")
            or os.environ.get("AWS_REGION")
            or _DEFAULT_REGION
        )
        self.default_guardrail_id = guardrail_id or os.environ.get("BEDROCK_GUARDRAIL_ID")
        self.default_guardrail_version = (
            guardrail_version or os.environ.get("BEDROCK_GUARDRAIL_VERSION", "DRAFT")
        )
        self.max_tokens = int(max_tokens)
        self._layer3 = _load_layer3_template()

        if client is not None:
            self._client = client  # dependency injection for tests
        else:
            self._client = boto3.client("bedrock-runtime", region_name=self.region)

    @property
    def system_policy(self) -> str:
        """The mandatory Layer 3 policy currently prepended to generation calls.

        The type table is rendered on every read, so an accepted admin description
        applies from the next call (it arrives with the Layer 1 rule set)."""
        return render_type_table_line(self._layer3)

    def reload_system_policy(self) -> str:
        """Re-read ``config/system_prompt.txt`` and update the cached Layer 3 policy.

        Lets an admin edit the policy (via ``PUT /admin/system-prompt``) and have
        it take effect on the NEXT ``/chat`` call without restarting the process.
        Returns the reloaded policy text.
        """
        self._layer3 = _load_layer3_template()
        return self.system_policy

    def invoke(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        guardrail_id: Any = _USE_DEFAULT,
        *,
        guardrail_version: Optional[str] = None,
        include_system_policy: bool = True,
        history: Optional[List[Dict[str, str]]] = None,
        model_id: Optional[str] = None,
        images: Optional[Sequence[Tuple[str, bytes]]] = None,
        guard_text: Optional[str] = None,
        guard_images: bool = False,
        known_tokens: Collection[str] = (),
    ) -> str:
        """Invoke the model and return the assistant's text.

        Parameters
        ----------
        prompt:
            The user turn. For the ``/chat`` generation path this MUST already be
            tokenized (PII-free).
        system_prompt:
            Optional extra system guidance appended after the Layer 3 policy.
        guardrail_id:
            Omit to use the configured default guardrail; pass ``None`` to
            explicitly disable the guardrail for this call (used by the PII
            *detector*, which must not be blocked by the PII filter).
        include_system_policy:
            When ``True`` (default) the mandatory Layer 3 policy is prepended.
            The detector sets this ``False`` so the model extracts PII instead of
            refusing.
        history:
            Optional prior turns for multi-turn chat, oldest first, each
            ``{"role": "user"|"assistant", "content": <text>}``. Like ``prompt``,
            every turn MUST already be tokenized (PII-free) -- the orchestrator
            replays the STORED (tokenized) messages, so no raw PII is ever re-sent.
            Consecutive same-role turns are coalesced so the Converse alternation
            contract holds regardless of the supplied shape.
        model_id:
            Optional per-request model override (e.g. from the chat UI's model
            selector). When falsy, the server-configured default (``self.model_id``)
            is used. A non-empty override MUST be in :data:`ALLOWED_MODELS`, else
            :class:`BedrockError` is raised -- the fail-closed guard against
            arbitrary model-id injection across the browser -> API trust boundary.
        images:
            Optional ``(format, bytes)`` pairs added as image blocks to the final user
            turn, after its text (the upload page check sends one redacted page).
            ``format`` is one of :data:`IMAGE_FORMATS`. A model in
            :data:`TEXT_ONLY_MODELS`, an unknown format or an image over
            :data:`MAX_IMAGE_BYTES` raises :class:`BedrockError` before any call.
            The guardrail does not evaluate plain image blocks; it still evaluates
            the text and the reply.
        guard_text:
            Optional text added to the final user turn, after ``prompt``.
            ``guard_images`` marks ``images`` as guarded (PNG and JPEG only). When
            either is given, the guardrail evaluates ONLY ``guard_text`` and the
            guarded images on the input side (and the reply), not the other text:
            the upload check guards the document text or the page and leaves its
            constant instruction outside the evaluation. Without them the input side is
            the prompt plus every replayed history turn.
        known_tokens:
            The ``<PII:TYPE:code>`` tokens Layer 1 issued for this request. A
            sensitive-information finding whose matched text lies, at every
            occurrence, inside one of these tokens is not counted (see
            :meth:`_layer2_check`).

        Layer 2
        -------
        With a guardrail in effect, the guardrail runs as two ``ApplyGuardrail``
        calls with the same id and version: ``INPUT`` on the guarded content before
        the model call, ``OUTPUT`` on the reply after it. The Converse call itself
        carries no ``guardrailConfig``. With ``guardrail_id=None`` neither check runs.
        https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ApplyGuardrail.html

        Raises
        ------
        GuardrailInterventionError
            If a guardrail blocks the input or output (fail-closed).
        BedrockError
            For any other invocation failure, including a failed ``ApplyGuardrail``
            call (fail-closed).
        """
        system_blocks: List[Dict[str, str]] = []
        if include_system_policy:
            system_blocks.append({"text": self.system_policy})
        if system_prompt:
            system_blocks.append({"text": system_prompt})

        resolved_model = self._resolve_model_id(model_id)
        gid = self.default_guardrail_id if guardrail_id is _USE_DEFAULT else guardrail_id
        version = guardrail_version or self.default_guardrail_version
        messages = self._build_messages(prompt, history)
        # The input side of Layer 2: what the guardrail evaluates before the model call.
        guarded_input: List[Dict[str, Any]] = []
        if guard_text is None and not (images and guard_images):
            guarded_input = [{"text": {"text": block["text"]}}
                             for message in messages for block in message["content"]
                             if block.get("text", "").strip()]
        elif guard_text is not None and guard_text.strip():
            guarded_input.append({"text": {"text": guard_text}})
        if guard_text is not None:
            # Without a guardrail on the Converse call the text goes as a plain block.
            messages[-1]["content"].append(
                {"text": guard_text} if gid else
                {"guardContent": {"text": {"text": guard_text}}})
        if images:
            blocks = self._image_blocks(resolved_model, images, guarded=guard_images)
            if guard_images and gid:
                guarded_input.extend({"image": b["guardContent"]["image"]} for b in blocks)
                blocks = [{"image": b["guardContent"]["image"]} for b in blocks]
            messages[-1]["content"].extend(blocks)
        kwargs: Dict[str, Any] = {
            "modelId": resolved_model,
            "messages": messages,
            "inferenceConfig": {
                "maxTokens": self.max_tokens,
            },
        }
        if system_blocks:
            kwargs["system"] = system_blocks

        known = known_tokens or ()
        if gid:
            self._layer2_check(gid, version, "INPUT", guarded_input, known)

        try:
            response = self._client.converse(**kwargs)
        except GuardrailInterventionError:
            raise
        except (botocore.exceptions.ClientError, botocore.exceptions.BotoCoreError,
                OSError) as exc:  # a service, endpoint or credential error
            raise BedrockError(f"Bedrock converse call failed: {exc}") from exc

        if response.get("stopReason") == "guardrail_intervened":
            self._raise_guardrail(response)

        reply = self._extract_text(response)
        if gid and reply.strip():
            self._layer2_check(gid, version, "OUTPUT", [{"text": {"text": reply}}], known,
                               model_output=reply)
        return reply

    # -- internals ---------------------------------------------------------

    def _resolve_model_id(self, model_id: Optional[str]) -> str:
        """Resolve the effective ``modelId`` for a call, validating any override.

        ``None``/empty means "use the server-configured default" (``self.model_id``),
        which is trusted (set from BEDROCK_MODEL_ID at boot) and not constrained. A
        non-empty value is treated as a per-request, client-supplied override and
        MUST be allowlisted in :data:`ALLOWED_MODELS`; otherwise we fail closed with
        :class:`BedrockError` rather than invoke an unapproved model. An override
        equal to the configured default is always allowed (the default is trusted
        even if it is not itself listed).
        """
        if not model_id or model_id == self.model_id:
            return self.model_id
        if not is_allowed_model(model_id):
            raise BedrockError(
                f"Model id {model_id!r} is not in the allowed models list."
            )
        return model_id

    @staticmethod
    def _image_blocks(model_id: str, images: Sequence[Tuple[str, bytes]],
                      guarded: bool = False) -> List[Dict[str, Any]]:
        """Converse image blocks for ``images``, or :class:`BedrockError` (fail closed)."""
        if not accepts_images(model_id):
            raise BedrockError("The configured model does not accept image input.")
        allowed = GUARD_IMAGE_FORMATS if guarded else IMAGE_FORMATS
        blocks: List[Dict[str, Any]] = []
        for fmt, data in images:
            if fmt not in allowed:
                raise BedrockError("Unsupported image format for Converse.")
            if not data or len(data) > MAX_IMAGE_BYTES:
                raise BedrockError("The image is empty or larger than Converse accepts.")
            image = {"format": fmt, "source": {"bytes": bytes(data)}}
            blocks.append({"guardContent": {"image": image}} if guarded else {"image": image})
        return blocks

    @staticmethod
    def _build_messages(
        prompt: str, history: Optional[List[Dict[str, str]]]
    ) -> List[Dict[str, Any]]:
        """Assemble the Converse ``messages`` list from prior turns + the prompt.

        The Bedrock Converse API requires messages to start with the ``user`` role
        and to alternate roles, so consecutive same-role turns are coalesced into a
        single message (multiple text blocks) and any leading ``assistant`` turns
        are dropped. The current ``prompt`` is always appended as the final user
        turn.
        """
        turns: List[tuple] = []
        for turn in history or []:
            if not isinstance(turn, dict):
                continue
            role = turn.get("role")
            text = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and text:
                turns.append((role, text))
        turns.append(("user", prompt))

        messages: List[Dict[str, Any]] = []
        for role, text in turns:
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"].append({"text": text})  # coalesce same-role
            else:
                messages.append({"role": role, "content": [{"text": text}]})
        # Converse must begin with a user turn.
        while messages and messages[0]["role"] != "user":
            messages.pop(0)
        return messages

    @staticmethod
    def _extract_text(response: Dict[str, Any]) -> str:
        try:
            content = response["output"]["message"]["content"]
        except (KeyError, TypeError):
            return ""
        return "".join(
            block.get("text", "") for block in content if isinstance(block, dict)
        ).strip()

    def _layer2_check(self, gid: str, version: str, source: str,
                      content: List[Dict[str, Any]], known_tokens: Collection[str],
                      *, model_output: Optional[str] = None) -> None:
        """Run the guardrail on one side, on the token view of the text (:func:`_layer2_view`)
        and in windows when it is long (:func:`layer2_parts`); raise when any call blocks
        (fail closed)."""
        originals = [block["text"]["text"] for block in content or [] if "text" in block]
        content = _layer2_view(content, known_tokens) if content else content
        parts = layer2_parts(content) if content else []
        for index, part in enumerate(parts):
            if index:
                time.sleep(LAYER2_WINDOW_PAUSE_S)
            self._layer2_check_one(gid, version, source, part, known_tokens,
                                   model_output=model_output, originals=originals)

    def _layer2_check_one(self, gid: str, version: str, source: str,
                          content: List[Dict[str, Any]], known_tokens: Collection[str],
                          *, model_output: Optional[str] = None,
                          originals: Sequence[str] = ()) -> None:
        """Run the guardrail once; raise when it blocks (fail closed).

        A ``GUARDRAIL_INTERVENED`` result passes only when every finding in it is a
        sensitive-information finding (PII entity or regex) with a non-empty match
        whose every occurrence in the evaluated text lies inside a token in
        ``known_tokens``, or holds only mask characters (``*****``, all an irreversible
        Layer 1 mask leaves of a value), or is a NAME finding of field label words only
        (``orchestrator.field_labels``: ``Öğrenci / Student`` is a label, the name
        after it is not) or of a title beside a person-name token (``Dr.`` in
        ``Hekim Dr. <PII:NAME:...>``). Layer 1 tokens are opaque codes that the guardrail can
        read as an address, a MAC address or an IP address; a token this request
        did not issue (for example a forged ``<PII:...>`` string) is not one.
        Content filters (including PROMPT_ATTACK), denied topics, word filters, any
        other policy, a finding without a match and a match outside a known token
        all block. The stack's guardrail configures BLOCK for every sensitive type,
        so an ANONYMIZED finding is handled like a BLOCKED one. Only the counts and
        types of the findings not counted are logged, never a matched value.
        """
        if not content:
            return
        try:
            response = self._client.apply_guardrail(
                guardrailIdentifier=gid, guardrailVersion=version, source=source,
                content=content)
        except (botocore.exceptions.ClientError, botocore.exceptions.BotoCoreError,
                OSError) as exc:  # a service, endpoint or credential error
            raise BedrockError(f"Bedrock ApplyGuardrail call failed: {exc}") from exc
        action = str((response or {}).get("action") or "").upper()
        if action == "NONE":
            return
        if action != "GUARDRAIL_INTERVENED":
            raise BedrockError("Bedrock ApplyGuardrail returned an unexpected action.")
        # The evaluated view and the text as written: a finding counts as inside a token
        # only when every occurrence in both lies inside one.
        texts = [block["text"]["text"] for block in content if "text" in block] + list(originals)
        remaining, not_counted = _filter_findings(
            response.get("assessments") or [], texts, known_tokens)
        if not_counted:
            logger.info(
                "Layer 2 %s check: %d finding(s) inside this request's tokens, of mask "
                "characters, of field label words or of a title beside a name token "
                "not counted (%s).", source,
                sum(not_counted.values()),
                ", ".join(f"{t}={n}" for t, n in sorted(not_counted.items())))
            if remaining is None:
                return
        side = remaining if remaining is not None else response.get("assessments") or []
        assessments: Any = {gid: side} if source == "OUTPUT" else \
            {gid: side[0] if len(side) == 1 else side}
        blocked_text = "\n".join(
            str(o.get("text") or "") for o in response.get("outputs") or []
            if isinstance(o, dict) and o.get("text")).strip()
        logger.warning("Bedrock guardrail intervened (source=%s).", source)
        raise GuardrailInterventionError(
            "PII_DETECTED: request blocked by Bedrock guardrail (fail-closed).",
            source=source,
            assessments=assessments,
            blocked_text=blocked_text,
            model_output=model_output if source == "OUTPUT" else None,
        )

    def _raise_guardrail(self, response: Dict[str, Any]) -> None:
        """Raise for a ``guardrail_intervened`` response, with the side that fired.

        The Converse trace (``trace.guardrail``, a GuardrailTraceAssessment) carries
        ``inputAssessment`` as ``{guardrailId: GuardrailAssessment}`` and
        ``outputAssessments`` as ``{guardrailId: [GuardrailAssessment, ...]}``.
        https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_GuardrailTraceAssessment.html
        When the REPLY is blocked the trace has BOTH: the input assessment of the
        prompt that passed, and the output assessments that blocked. The side is the
        one with a BLOCKED action, and only that side's assessment is passed on, so an
        output-side block never hands over the clean input assessment.
        """
        guardrail_trace = (response.get("trace") or {}).get("guardrail") or {}
        input_assessment = guardrail_trace.get("inputAssessment") or {}
        output_assessments = guardrail_trace.get("outputAssessments") or {}
        if _has_blocked_action(output_assessments):
            source = "OUTPUT"
        elif _has_blocked_action(input_assessment):
            source = "INPUT"
        else:  # no BLOCKED action in the trace: the reply side was assessed last
            source = "OUTPUT" if output_assessments else "INPUT"
        assessments = output_assessments if source == "OUTPUT" else input_assessment
        model_output = None
        if source == "OUTPUT":
            parts = [str(t) for t in (guardrail_trace.get("modelOutput") or []) if t]
            model_output = "\n".join(parts) or None
        logger.warning("Bedrock guardrail intervened (source=%s).", source)
        raise GuardrailInterventionError(
            "PII_DETECTED: request blocked by Bedrock guardrail (fail-closed).",
            source=source,
            assessments=assessments,
            blocked_text=self._extract_text(response),
            model_output=model_output,
        )


def _has_blocked_action(node: Any) -> bool:
    """True when any policy entry in a guardrail assessment has action BLOCKED."""
    if isinstance(node, dict):
        if str(node.get("action") or "").upper() == "BLOCKED":
            return True
        return any(_has_blocked_action(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_blocked_action(v) for v in node)
    return False


# ---------------------------------------------------------------------------
# Layer 2 findings that are not counted
# ---------------------------------------------------------------------------
# Keys of a GuardrailAssessment that describe the call, not a finding.
_ASSESSMENT_METADATA = frozenset({"invocationMetrics", "appliedGuardrailDetails"})
# Policies whose entries carry an ``action``; any other policy in an intervened
# assessment blocks as soon as it is present.
_ACTION_POLICIES = frozenset({"topicPolicy", "contentPolicy", "wordPolicy",
                              "contextualGroundingPolicy"})
_SENSITIVE_LISTS = (("piiEntities", "type"), ("regexes", "name"))
_LOG_TYPE_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")


def _acted(entry: Any) -> bool:
    """True for a policy entry whose action is anything other than NONE."""
    return not isinstance(entry, dict) or \
        str(entry.get("action") or "NONE").upper() != "NONE"


def _has_intervention(node: Any) -> bool:
    """True when any entry under ``node`` carries an action other than NONE."""
    if isinstance(node, dict):
        if "action" in node and _acted(node):
            return True
        return any(_has_intervention(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_intervention(v) for v in node)
    return False


def _inside_known_tokens(texts: Sequence[str], match: str,
                         known_tokens: Collection[str]) -> bool:
    """True only when ``match`` occurs and EVERY occurrence lies inside a known token.

    The token spans are the whole ``<PII:TYPE:code>`` tokens of each text that are in
    ``known_tokens``; an occurrence that reaches past a token's edge does not count.
    """
    if not match or not known_tokens:
        return False
    seen = False
    for text in texts:
        spans = [(m.start(), m.end()) for m in TOKEN_RE.finditer(text)
                 if m.group(0) in known_tokens]
        spans += [(m.start(), m.end()) for m in _TOKEN_PLACEHOLDER_RE.finditer(text)]
        pos = text.find(match)
        while pos >= 0:
            seen = True
            end = pos + len(match)
            if not any(start <= pos and end <= stop for start, stop in spans):
                return False
            pos = text.find(match, pos + 1)
    return seen


# Layer 2 checks a long text in windows of this many characters (cut at whitespace, so a
# token is never split), the same size as the upload's text checks. On one long input
# the guardrail's sensitive-information model reports names it does not report on the
# same text in windows (an organization name in a 53,000-character document summary,
# measured); every character is still checked, and any window that blocks blocks the
# call. The windows are checked one after another with a short pause, which keeps the
# content-filter rate within the default quota (25 text units per second; a window of
# 10,000 characters is 10 units).
LAYER2_WINDOW_CHARS = max(2_000, int(os.environ.get("LAYER2_WINDOW_CHARS", "10000") or 10_000))
LAYER2_WINDOW_OVERLAP = 200
LAYER2_WINDOW_PAUSE_S = 0.4


def layer2_parts(content: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """The ApplyGuardrail calls for ``content``: one call when its text fits a window;
    otherwise the image blocks in one call and each text block in windows."""
    texts = [block for block in content if "text" in block]
    if sum(len(block["text"]["text"]) for block in texts) <= LAYER2_WINDOW_CHARS:
        return [content]
    parts: List[List[Dict[str, Any]]] = []
    others = [block for block in content if "text" not in block]
    if others:
        parts.append(others)
    for block in texts:
        text = block["text"]["text"]
        for start, end in split_windows(text, LAYER2_WINDOW_CHARS, LAYER2_WINDOW_OVERLAP):
            if text[start:end].strip():
                parts.append([{"text": {"text": text[start:end]}}])
    return parts


# Layer 2 evaluates a view of the text in which the code of each token minted for the
# request is replaced by "x" (<PII:TYPE:x>): a code is an opaque hash that carries no
# personal data, and its hex digits otherwise read to the guardrail as phone numbers,
# IDs or names. A placeholder that keeps the token's shape left the fewest findings
# around it (measured on the sample documents and a 16-page report, against <PII:TYPE>,
# [TYPE] and the code kept). The model receives the text unchanged. A token-shaped
# string that was not minted for the request keeps its code and is checked as written.
_TOKEN_PLACEHOLDER_RE = re.compile(r"<PII:[A-Z0-9_]+:x>")


def _layer2_view(content: List[Dict[str, Any]],
                 known_tokens: Collection[str]) -> List[Dict[str, Any]]:
    if not known_tokens:
        return content
    known = set(known_tokens)

    def placeholder(match: "re.Match[str]") -> str:
        return f"<PII:{match.group(1)}:x>" if match.group(0) in known else match.group(0)

    return [{"text": {"text": TOKEN_RE.sub(placeholder, block["text"]["text"])}}
            if "text" in block else block for block in content]


# Guardrail PII types whose finding is not counted when it holds only field label
# words, or only a title beside a person-name token.
_LABEL_CHECKED_TYPES = frozenset({"NAME"})


def _whole_words(text: str, start: int, end: int) -> Tuple[int, int]:
    """``(start, end)`` grown to whole words at both ends (a match can start or end
    inside a word: ``tu Öğrenci`` in ``Rehberlik Notu Öğrenci``)."""
    while start > 0 and text[start - 1].isalpha():
        start -= 1
    while end < len(text) and text[end].isalpha():
        end += 1
    return start, end


def _only_label_words(texts: Sequence[str], match: str) -> bool:
    """True only when ``match`` occurs and EVERY occurrence, grown to whole words, is a
    field label: label words only, or part of a ``Label:`` whose words are all field
    words (``orchestrator.field_labels``)."""
    if not match or not match.strip():
        return False
    seen = False
    for text in texts:
        pos = text.find(match)
        while pos >= 0:
            seen = True
            start, end = _whole_words(text, pos, pos + len(match))
            if not (only_label_words(text[start:end]) or in_colon_label(text, start, end)):
                return False
            pos = text.find(match, pos + 1)
    return seen


# An e-mail token in either view of the text (code kept or replaced by "x").
_EMAIL_TOKEN_START = re.compile(r"[ \t]*<PII:EMAIL:")


def _beside_email_token(texts: Sequence[str], match: str) -> bool:
    """True only when ``match`` has no "@", occurs, and EVERY occurrence is directly
    followed (spaces or tabs between) by an EMAIL token: the guardrail reads the word
    in front of a de-identified address as part of the address (``app:QInternalTicketAg
    <PII:EMAIL:...>``). Layer 1 tokenizes every whole e-mail address, so the word is not
    an address left in the clear."""
    if not match or not match.strip() or "@" in match:
        return False
    seen = False
    for text in texts:
        pos = text.find(match)
        while pos >= 0:
            seen = True
            if not _EMAIL_TOKEN_START.match(text, pos + len(match)):
                return False
            pos = text.find(match, pos + 1)
    return seen


# A person-name token in either view of the text (code kept or replaced by "x"), with
# the spaces, tabs and punctuation a title is separated from it by.
_NAME_TOKEN = r"<PII:" + NAME_TYPE + r":(?:x|[0-9a-f]{8,64})>"
_NAME_TOKEN_AFTER = re.compile(r"[ \t.,]*" + _NAME_TOKEN)
_NAME_TOKEN_BEFORE = re.compile(_NAME_TOKEN + r"[ \t.,]*$")


def _beside_name_token(texts: Sequence[str], match: str) -> bool:
    """True only when ``match`` occurs and EVERY occurrence is a title or credential
    (:func:`layer1_filters.only_common_words`) directly beside a person-name token.

    A title belongs to the name it is written with (``Dr. Ahmet Kaya``, ``Ahmet Kaya,
    MD``), and the guardrail reads it as a name of its own once that name is a token
    (``Hekim Dr. <PII:NAME:...>``). Layer 1 keeps a title outside the NAME span it
    tokenizes, because a title is not a value; next to the token it names nobody.
    """
    if not match or not only_common_words(match):
        return False
    seen = False
    for text in texts:
        pos = text.find(match)
        while pos >= 0:
            seen = True
            end = pos + len(match)
            if not (_NAME_TOKEN_AFTER.match(text, end)
                    or _NAME_TOKEN_BEFORE.search(text, 0, pos)):
                return False
            pos = text.find(match, pos + 1)
    return seen


def _inside_accreditation(texts: Sequence[str], match: str) -> bool:
    """True only when ``match`` occurs and EVERY occurrence lies inside an accreditation
    or facility label and its number (``CLIA 05D2047316``, ``CAP 8264013``): the value
    names a laboratory, not a person, and Layer 1 leaves it in the clear for the
    same reason (``layer1_filters.accreditation_values``)."""
    if not match or not match.strip():
        return False
    seen = False
    for text in texts:
        values = [(label, end) for label, _start, end in accreditation_values(text)]
        pos = text.find(match)
        while pos >= 0:
            seen = True
            end = pos + len(match)
            if not any(start <= pos and end <= stop for start, stop in values):
                return False
            pos = text.find(match, pos + 1)
    return seen


def _not_counted_reason(entry: Any, type_key: str, texts: Sequence[str],
                        known_tokens: Collection[str]) -> Optional[str]:
    """Why a sensitive-information entry is not counted, or None when it counts.

    ``"token"``: every occurrence of its match lies inside a token in
    ``known_tokens``. ``"mask"``: the match is only mask characters (``*****``), all an
    irreversible Layer 1 mask leaves of a value. ``"accreditation"``: every occurrence
    lies inside an accreditation
    or facility number after its label (``CLIA 05D2047316``). ``"email_neighbour"``: an
    EMAIL finding without "@" whose every occurrence directly precedes an EMAIL token.
    ``"title"``: a NAME finding of title or credential words only whose every
    occurrence is directly beside a person-name token (``Dr. <PII:NAME:...>``).
    ``"label"``: it is a NAME
    entity finding whose every occurrence holds field label words only (a form label
    such as ``Öğrenci / Student``, not the value after it).
    """
    if not isinstance(entry, dict) or not _acted(entry):
        return None
    match = entry.get("match")
    if not isinstance(match, str):
        return None
    if _inside_known_tokens(texts, match, known_tokens):
        return "token"
    if only_mask_characters(match):
        return "mask"
    if _inside_accreditation(texts, match):
        return "accreditation"
    if type_key == "type" and str(entry.get("type") or "").upper() == "EMAIL" \
            and _beside_email_token(texts, match):
        return "email_neighbour"
    if type_key == "type" and str(entry.get("type") or "").upper() in _LABEL_CHECKED_TYPES:
        if _only_label_words(texts, match):
            return "label"
        if _beside_name_token(texts, match):
            return "title"
    return None


def _log_type(value: Any) -> str:
    return _LOG_TYPE_UNSAFE.sub("", str(value or ""))[:64] or "UNKNOWN"


def _filter_findings(assessments: Any, texts: Sequence[str],
                     known_tokens: Collection[str]) -> Tuple[Optional[list], Counter]:
    """Split an intervened ApplyGuardrail result into what blocks and what does not.

    A sensitive-information entry is not counted when :func:`_not_counted_reason`
    gives a reason: its match lies inside this request's tokens, holds only mask
    characters, or is a NAME finding of field label words only or of a title beside a
    person-name token.

    Returns ``(assessments, not_counted)``. ``assessments`` is a copy of the input
    with the not-counted sensitive-information entries removed, or ``None`` when no
    finding remains. ``not_counted`` maps a finding type to how many entries were
    not counted. An intervened result in which no finding can be identified is
    returned whole, so it blocks.
    """
    items = assessments if isinstance(assessments, list) else [assessments]
    not_counted: Counter = Counter()
    blocking = 0
    filtered: list = []
    for assessment in items:
        if not isinstance(assessment, dict):
            blocking += 1
            filtered.append(assessment)
            continue
        out = copy.deepcopy(assessment)
        for key, policy in assessment.items():
            if key in _ASSESSMENT_METADATA:
                continue
            if key == "sensitiveInformationPolicy" and isinstance(policy, dict):
                for list_key, type_key in _SENSITIVE_LISTS:
                    kept = []
                    for entry in policy.get(list_key) or []:
                        reason = _not_counted_reason(entry, type_key, texts, known_tokens)
                        if reason is not None:
                            label = _log_type(entry.get(type_key))
                            suffix = {"label": "_LABEL_WORDS",
                                      "mask": "_MASK_ONLY",
                                      "title": "_TITLE_BESIDE_NAME_TOKEN",
                                      "accreditation": "_ACCREDITATION",
                                      "email_neighbour": "_BESIDE_EMAIL_TOKEN"}.get(reason, "")
                            not_counted[f"{label}{suffix}"] += 1
                            continue
                        if _acted(entry):
                            blocking += 1
                        kept.append(entry)
                    if list_key in policy:
                        out[key][list_key] = kept
                rest = {k: v for k, v in policy.items()
                        if k not in dict(_SENSITIVE_LISTS)}
                if _has_intervention(rest):
                    blocking += 1
            elif _has_intervention(policy) or (key not in _ACTION_POLICIES and policy):
                blocking += 1
        filtered.append(out)
    if not blocking and not not_counted:
        return list(items), not_counted
    return (filtered if blocking else None), not_counted
