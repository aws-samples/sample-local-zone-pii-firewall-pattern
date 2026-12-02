# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""PII Firewall backend orchestrator (Istanbul Bridge Pattern).

Layer 1 of the three-layer defense: in-zone PII detection (GLiNER), HMAC tokenization, and
document redaction happen here before any PII-free payload is sent to Amazon
Bedrock (protected additionally by Layer 2 Guardrails and the Layer 3 model
system prompt).
"""

__all__ = [
    "tokenizer",
    "gliner_detector",
    "bedrock_client",
]
