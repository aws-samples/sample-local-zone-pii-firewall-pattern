# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Load the identity provider's client secrets into memory at startup.

The Backend holds two OAuth client secrets: the browser client's (to redeem an
authorization code at the token endpoint) and the M2M client's (to obtain the
access tokens every internal hop requires). Neither is ever on disk, in the env
file, in an SSM parameter or in a CloudFormation output. Where they come from
depends on the configured provider:

* **Amazon Cognito**: ``cognito-idp:DescribeUserPoolClient`` under the Backend's
  instance role (``orchestrator.cognito_secrets.load_from_env``), unchanged.
* **Keycloak**: Keycloak generates both secrets; the realm script on the Keycloak
  host writes them straight into HashiCorp Vault (``kv/pii-firewall/idp/clients``).
  The Backend reads them with a TLS-certificate login whose policy allows exactly
  that one path (:func:`orchestrator.vault_client.cert_login_read`). That breaks the
  bootstrap loop "the Vault login needs an M2M token, the M2M token needs a secret
  that is in Vault": the certificate is the Backend's only Vault credential that is
  not an IdP token, it opens nothing but the client secrets, and everything else
  (token map, HMAC key, LUKS key) still requires the JWT login.

Either way the secrets end up in ``orchestrator.cognito_secrets`` (an in-memory
dict keyed by client id), where the login flow and the M2M provider look for them.

Environment (Keycloak mode)
---------------------------
  VAULT_ADDR / VAULT_CACERT       as for the JWT login
  VAULT_CLIENT_CERT / VAULT_CLIENT_KEY   the Backend's Vault client certificate
                                  (default /etc/pii-firewall/tls/vault-client.{crt,key})
  VAULT_CERT_ROLE                 cert auth role (default backend-bootstrap)
  IDP_SECRETS_PATH                KV path (default pii-firewall/idp/clients)
"""
from __future__ import annotations

import logging
import os
from typing import Callable, Dict, Mapping, Optional

from orchestrator import cognito_secrets
from orchestrator.oidc_config import OidcConfig
from orchestrator.vault_client import DEFAULT_CERT_ROLE, VaultError, cert_login_read

LOG = logging.getLogger("pii_firewall.idp_secrets")

DEFAULT_SECRETS_PATH = "pii-firewall/idp/clients"
DEFAULT_CLIENT_CERT = "/etc/pii-firewall/tls/vault-client.crt"
DEFAULT_CLIENT_KEY = "/etc/pii-firewall/tls/vault-client.key"

# (id field, value field) pairs written by scripts/keycloak/keycloak-setup.sh
# (realm subcommand): the browser client, then the M2M client.
CLIENT_FIELDS = (
    ("user_client_id", "user_client_secret"),
    ("m2m_client_id", "m2m_client_secret"),
)


class IdpSecretError(RuntimeError):
    """The client secrets could not be loaded; the Backend must not start."""


def load(environ: Optional[Mapping[str, str]] = None, *, cognito_client=None,
         vault_reader: Optional[Callable[..., Dict]] = None) -> Dict[str, str]:
    """Load both client secrets for the configured provider into memory.

    Returns ``{client_id: secret}``. Raises :class:`IdpSecretError` on any failure,
    storing nothing unless both secrets resolved.
    """
    env = os.environ if environ is None else environ
    oidc = OidcConfig.from_env(env)
    if oidc.is_cognito:
        try:
            return cognito_secrets.load_from_env(env, client=cognito_client)
        except cognito_secrets.CognitoSecretError as exc:
            raise IdpSecretError(f"Cognito client secrets: {exc}") from exc
    return _load_from_vault(env, oidc, vault_reader or cert_login_read)


def _load_from_vault(env: Mapping[str, str], oidc: OidcConfig,
                     reader: Callable[..., Dict]) -> Dict[str, str]:
    if not (oidc.client_id and oidc.m2m_client_id):
        raise IdpSecretError("OIDC_CLIENT_ID and OIDC_M2M_CLIENT_ID must both be set.")
    try:
        data = reader(
            addr=env.get("VAULT_ADDR") or "",
            ca_file=(env.get("VAULT_CACERT") or "").strip() or None,
            cert_file=(env.get("VAULT_CLIENT_CERT") or DEFAULT_CLIENT_CERT).strip(),
            key_file=(env.get("VAULT_CLIENT_KEY") or DEFAULT_CLIENT_KEY).strip(),
            role=(env.get("VAULT_CERT_ROLE") or DEFAULT_CERT_ROLE).strip(),
            path=(env.get("IDP_SECRETS_PATH") or DEFAULT_SECRETS_PATH).strip(),
        )
    except VaultError as exc:
        raise IdpSecretError(f"Keycloak client secrets from Vault: {exc}") from exc
    found: Dict[str, str] = {}
    for (id_field, secret_field), expected in zip(CLIENT_FIELDS,
                                                  (oidc.client_id, oidc.m2m_client_id)):
        stored_id = str(data.get(id_field) or "")
        value = data.get(secret_field)
        if stored_id != expected:
            # The secret in Vault belongs to a different client than the env file
            # names: refuse rather than authenticate as the wrong client.
            raise IdpSecretError(
                f"Vault holds the secret for client {stored_id or '<none>'!r}, "
                f"but this Backend is configured for {expected!r}."
            )
        if not isinstance(value, str) or not value:
            raise IdpSecretError(f"Vault has no {secret_field} for client {expected!r}.")
        found[expected] = value
    for client_id, value in found.items():
        cognito_secrets.put(client_id, value)
    LOG.info("Loaded %d Keycloak client secret(s) from Vault into memory.", len(found))
    return found
