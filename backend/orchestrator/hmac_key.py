# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Load the Layer 1 tokenization (HMAC) key.

Where the key comes from
------------------------
On a deployed Backend the key lives in HashiCorp Vault on the Vault host, at
``kv/pii-firewall/hmac`` (field ``key``): 32 random bytes, base64-encoded. The
Vault host's setup script (``scripts/vault/vault-setup.sh``) generates it there,
once, with a create-only write, so a redeploy never replaces it and every token
issued before a redeploy still matches the same value after it. The Backend reads
it at startup over TLS, with a Vault token obtained from its Cognito M2M token, and
keeps it in process memory only. The key is not in the CloudFormation template, an
SSM parameter, an env file, or on the Backend's disk, and it never leaves the
Local Zone.

``HMAC_SECRET`` (the raw value in the environment) is accepted ONLY in dev mode
(Cognito not configured, i.e. a local run or the unit tests). In dev mode with no
``HMAC_SECRET`` an ephemeral random key is used and a warning is logged.

Refusing to start
-----------------
Outside dev mode :func:`load_hmac_key` raises :class:`HmacKeyError` when Vault is not
configured or cannot be read, or when the stored key is missing, not base64, shorter
than 32 bytes once decoded, or equal to the placeholder string the template used to
ship. The caller logs the reason and exits non-zero. A weak tokenization key is
worse than no service: a low-entropy or public key lets anyone holding tokenized
text brute-force the tokens back to the original values.
"""
from __future__ import annotations

import base64
import binascii
import os
import secrets
from dataclasses import dataclass
from typing import Optional

# A public placeholder literal. Any key equal to it (or containing its marker) is
# refused.
LEGACY_PLACEHOLDER = "CHANGE_ME__PLACEHOLDER_ROTATE_BEFORE_PRODUCTION"
_PLACEHOLDER_MARKER = "CHANGE_ME"

MIN_KEY_BYTES = 32
# KV v2 path (under the ``kv`` mount) and field of the key in Vault.
VAULT_KEY_PATH = "pii-firewall/hmac"
VAULT_KEY_FIELD = "key"


class HmacKeyError(RuntimeError):
    """The tokenization key is missing or unacceptable; the app must not start."""


@dataclass(frozen=True)
class HmacKey:
    key: bytes
    # "vault", "env" (dev only) or "ephemeral" (dev only). Never the value.
    source: str

    @property
    def ephemeral(self) -> bool:
        return self.source == "ephemeral"


def decode_key(raw: object, where: str) -> bytes:
    """Validate and decode a base64 key; ``where`` names the source in errors."""
    if not isinstance(raw, str):
        raise HmacKeyError(f"HMAC key at {where} is not a string.")
    text = raw.strip()
    if not text:
        raise HmacKeyError(f"HMAC key at {where} is empty.")
    if _PLACEHOLDER_MARKER in text:
        raise HmacKeyError(f"HMAC key at {where} holds the public placeholder value.")
    try:
        decoded = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HmacKeyError(f"HMAC key at {where} is not valid base64.") from exc
    if len(decoded) < MIN_KEY_BYTES:
        raise HmacKeyError(
            f"HMAC key at {where} decodes to {len(decoded)} bytes; at least "
            f"{MIN_KEY_BYTES} are required."
        )
    return decoded


def load_hmac_key(*, dev_mode: bool, environ: Optional[dict] = None,
                  vault=None) -> HmacKey:
    """Resolve the tokenization key, or raise :class:`HmacKeyError`.

    ``dev_mode`` is True when Cognito is not configured (local run / tests).
    ``vault`` is an ``orchestrator.vault_client.VaultClient`` (anything with
    ``kv_read(path) -> dict | None``); it is required outside dev mode.
    """
    env = os.environ if environ is None else environ
    if not dev_mode:
        if vault is None:
            raise HmacKeyError(
                "HashiCorp Vault is not configured (VAULT_ADDR); the key is only "
                "read from Vault outside dev mode."
            )
        where = f"vault kv/{VAULT_KEY_PATH}"
        try:
            data = vault.kv_read(VAULT_KEY_PATH)
        except RuntimeError as exc:  # VaultError and friends; message has no value
            raise HmacKeyError(f"cannot read {where}: {exc}") from exc
        if not data or VAULT_KEY_FIELD not in data:
            raise HmacKeyError(f"{where} does not exist; run the Vault setup step.")
        return HmacKey(key=decode_key(data[VAULT_KEY_FIELD], where), source="vault")

    value = env.get("HMAC_SECRET") or ""
    if value:
        if _PLACEHOLDER_MARKER in value:
            raise HmacKeyError("HMAC_SECRET holds the public placeholder value.")
        return HmacKey(key=value.encode("utf-8"), source="env")
    return HmacKey(key=secrets.token_bytes(MIN_KEY_BYTES), source="ephemeral")
