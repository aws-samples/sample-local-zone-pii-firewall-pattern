# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Cognito app-client secrets, fetched at startup and held in memory only.

The Backend needs two client secrets:

* the browser client's (``COGNITO_CLIENT_ID``), to redeem a hosted-UI authorization
  code at ``/oauth2/token``;
* the machine-to-machine client's (``COGNITO_M2M_CLIENT_ID``), which it exchanges
  for short-lived access tokens on every internal hop (see ``cognito_m2m.py``).

Neither is written to disk. At startup the Backend calls
``cognito-idp:DescribeUserPoolClient`` for each client id with its own instance-role
credentials (``BackendRole`` is granted exactly that action on exactly this user
pool) and keeps the secrets in this module's dictionary. Nothing on the deploy
machine reads them and nothing sends them through SSM, so they never appear in SSM
command history, in UserData or in ``/etc/pii-firewall.env``.

If the call fails the caller refuses to start (fail closed): without the M2M secret
the Backend cannot authenticate to GLiNER or Vault, and without the
browser client secret no user can sign in.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from typing import Callable, Dict, Iterable, Optional

import botocore.exceptions

LOG = logging.getLogger("pii_firewall.cognito_secrets")

# Cognito user pool ids are "<region>_<suffix>", e.g. eu-central-1_AbC123.
_POOL_ID_RE = re.compile(r"^([a-z]{2}(?:-[a-z]+)+-\d+)_[A-Za-z0-9]+$")

_lock = threading.Lock()
_secrets: Dict[str, str] = {}


class CognitoSecretError(RuntimeError):
    """DescribeUserPoolClient failed or returned no secret."""


def region_from_pool_id(pool_id: str) -> Optional[str]:
    match = _POOL_ID_RE.match((pool_id or "").strip())
    return match.group(1) if match else None


def _default_client_factory(region: str):
    import boto3  # local import: dev mode and the unit tests never need it

    return boto3.client("cognito-idp", region_name=region)


def fetch(
    pool_id: str,
    client_ids: Iterable[str],
    *,
    region: Optional[str] = None,
    client=None,
    client_factory: Optional[Callable[[str], object]] = None,
) -> Dict[str, str]:
    """Call DescribeUserPoolClient for each id and store the secrets in memory.

    Returns the (client_id -> secret) mapping. Raises :class:`CognitoSecretError`
    on any failure; nothing is stored unless every id resolved.
    """
    pool_id = (pool_id or "").strip()
    ids = [c.strip() for c in client_ids if c and c.strip()]
    if not pool_id:
        raise CognitoSecretError("COGNITO_USER_POOL_ID is not set.")
    if not ids:
        raise CognitoSecretError("no Cognito app-client ids to resolve.")
    region = region or region_from_pool_id(pool_id)
    if not region:
        raise CognitoSecretError("cannot derive the Cognito region from the user pool id.")
    if client is None:
        client = (client_factory or _default_client_factory)(region)

    found: Dict[str, str] = {}
    for client_id in ids:
        try:
            desc = client.describe_user_pool_client(UserPoolId=pool_id, ClientId=client_id)
        except (botocore.exceptions.ClientError, botocore.exceptions.BotoCoreError,
                OSError) as exc:  # an SDK, credential or network error fails closed
            raise CognitoSecretError(
                f"DescribeUserPoolClient failed for client {client_id} "
                f"({type(exc).__name__})."
            ) from exc
        value = ((desc or {}).get("UserPoolClient") or {}).get("ClientSecret")
        if not value:
            raise CognitoSecretError(f"app client {client_id} returned no client secret.")
        found[client_id] = value
    with _lock:
        _secrets.update(found)
    LOG.info("Loaded %d Cognito app-client secret(s) into memory.", len(found))
    return found


def load_from_env(environ: Optional[dict] = None, **kwargs) -> Dict[str, str]:
    """:func:`fetch` for the browser and M2M client ids named in the environment."""
    env = os.environ if environ is None else environ
    ids = [env.get("COGNITO_CLIENT_ID", ""), env.get("COGNITO_M2M_CLIENT_ID", "")]
    return fetch(env.get("COGNITO_USER_POOL_ID", ""), ids, **kwargs)


def get(client_id: Optional[str]) -> Optional[str]:
    """The in-memory secret for ``client_id``, or None if it was never loaded."""
    if not client_id:
        return None
    with _lock:
        return _secrets.get(client_id.strip())


def put(client_id: str, value: str) -> None:
    """Store a secret directly. For tests and for callers that already fetched it."""
    with _lock:
        _secrets[client_id] = value


def reset() -> None:
    with _lock:
        _secrets.clear()
