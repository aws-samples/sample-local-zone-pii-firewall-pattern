# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Rules DB / policy engine (PostgreSQL) for the PII Firewall.

Thresholds, an allowlist of known non-PII values, extra regex patterns, an audit
trail, and a Layer-3-driven feedback loop. Runs on the existing Vault-host
PostgreSQL. See ``rulesdb/client.py`` for the API and ``rulesdb/models.py`` for the
table schemas and row dataclasses.
"""

from .client import RulesDBClient
from .models import (
    Action,
    AuditLogEntry,
    CustomPattern,
    FeedbackRule,
    Rule,
    WhitelistEntry,
)

__all__ = [
    "RulesDBClient",
    "Action",
    "Rule",
    "WhitelistEntry",
    "AuditLogEntry",
    "FeedbackRule",
    "CustomPattern",
]
