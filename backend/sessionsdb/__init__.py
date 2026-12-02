# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Chat-session / conversation-history store (PostgreSQL) for the PII Firewall.

Per-user chat sessions and their (tokenized) message history. Runs on the same
Vault-host PostgreSQL as the Rules / Vector DBs. The session-scoped token map that
re-hydrates a conversation is NOT here: it lives in HashiCorp Vault
(``orchestrator/token_vault.py``). See ``sessionsdb/client.py``
for the API and ``sessionsdb/models.py`` for the table schemas and row dataclasses.
"""

from .client import SessionStore
from .models import Message, Role, Session

__all__ = [
    "SessionStore",
    "Session",
    "Message",
    "Role",
]
