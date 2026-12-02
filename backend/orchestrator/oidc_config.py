# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""PII Firewall - the configured OpenID Connect issuer (Amazon Cognito OR Keycloak).

The stack is deployed with exactly one identity provider, chosen at deploy time
(CloudFormation parameter ``IdentityProvider``). Everything in the Backend that used
to be Cognito-specific - the token issuer and JWKS, the authorize / token / logout
endpoints, the browser and M2M client ids, the claim that names the OAuth client,
the claim that marks an access token, and the admin-group claim - is read from one
:class:`OidcConfig`, so the code paths are the same for both providers and only
configuration differs.

Resolution order
----------------
1. ``IDP_PROVIDER`` selects a row of provider defaults (``cognito`` when unset).
2. ``cognito``: the endpoints are derived from ``COGNITO_USER_POOL_ID`` /
   ``COGNITO_DOMAIN`` / ``COGNITO_CLIENT_ID`` / ``COGNITO_M2M_CLIENT_ID``, so a
   Cognito Backend needs no OIDC_* variable.
   ``keycloak``: ``OIDC_ISSUER`` (the PUBLIC realm URL that appears in ``iss``) is
   required; the endpoints default to the standard Keycloak paths under it, or under
   ``OIDC_BACKCHANNEL_URL`` for the calls the Backend makes itself (JWKS, token).
3. Any ``OIDC_*`` variable overrides the derived value, including the claim names.

Why a backchannel URL
---------------------
Keycloak runs in the Local Zone private subnet and is published to browsers through
the ALB (``https://<alb>/auth/realms/pii-firewall``), which is also its ``iss``. The
Backend must not hairpin through the public ALB for its own JWKS and token calls, so
it uses the instance's private address (``https://<keycloak-ip>:8443/auth/...``),
verified against the per-deploy CA (``OIDC_CA_FILE``). Keycloak runs with
``hostname-backchannel-dynamic=true``, so tokens obtained on that address still carry
the public issuer.

Environment
-----------
  IDP_PROVIDER            cognito (default) | keycloak
  OIDC_ISSUER             token ``iss`` (keycloak: required)
  OIDC_BACKCHANNEL_URL    in-VPC base URL of the same realm (keycloak, optional)
  OIDC_JWKS_URL / OIDC_AUTHORIZE_URL / OIDC_TOKEN_URL / OIDC_LOGOUT_URL
  OIDC_LOGOUT_REDIRECT_PARAM   logout_uri (Cognito) | post_logout_redirect_uri
  OIDC_CLIENT_ID          browser (authorization-code) client
  OIDC_M2M_CLIENT_ID      Backend machine-to-machine (client-credentials) client
  OIDC_GROUPS_CLAIM       cognito:groups (Cognito) | groups (Keycloak group mapper)
  OIDC_CLIENT_ID_CLAIM    client_id (Cognito) | azp (Keycloak)
  OIDC_TOKEN_TYPE_CLAIM / OIDC_TOKEN_TYPE_VALUE   token_use=access | typ=Bearer
  OIDC_CA_FILE            CA bundle for HTTPS to the IdP's in-VPC endpoints
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, Optional

from log_safety import PublicError

PROVIDER_COGNITO = "cognito"
PROVIDER_KEYCLOAK = "keycloak"
PROVIDERS = (PROVIDER_COGNITO, PROVIDER_KEYCLOAK)
_PROVIDERS_TEXT = ", ".join(PROVIDERS)

# Provider defaults: data, not code branches. Every value can be overridden with the
# OIDC_* variable of the same name.
_DEFAULTS = {
    PROVIDER_COGNITO: {
        "groups_claim": "cognito:groups",
        "client_id_claim": "client_id",
        "access_claim": "token_use",
        "access_value": "access",
        "logout_redirect_param": "logout_uri",
    },
    PROVIDER_KEYCLOAK: {
        # Added by the group-membership mapper the realm script creates
        # (scripts/keycloak/keycloak-setup.sh), with full.path=false.
        "groups_claim": "groups",
        # Keycloak names the OAuth client of every access token in "azp".
        "client_id_claim": "azp",
        # Keycloak access tokens carry typ=Bearer (ID tokens: typ=ID).
        "access_claim": "typ",
        "access_value": "Bearer",
        "logout_redirect_param": "post_logout_redirect_uri",
    },
}

# Keycloak's standard OIDC endpoint paths below a realm URL.
_KEYCLOAK_PATHS = {
    "jwks": "/protocol/openid-connect/certs",
    "authorize": "/protocol/openid-connect/auth",
    "grant": "/protocol/openid-connect/token",
    "logout": "/protocol/openid-connect/logout",
}


class OidcConfigError(PublicError, ValueError):
    """The IdP configuration is present but unusable (e.g. an unknown provider)."""


def _https(value: str) -> str:
    value = (value or "").strip()
    if value and not value.startswith(("http://", "https://")):
        value = f"https://{value}"
    return value.rstrip("/")


def _get(env: Mapping[str, str], name: str) -> str:
    return (env.get(name) or "").strip()


@dataclass(frozen=True)
class OidcConfig:
    provider: str
    issuer: str
    jwks_url: str
    authorize_url: str
    token_url: str
    logout_url: str
    logout_redirect_param: str
    client_id: str
    m2m_client_id: str
    groups_claim: str
    client_id_claim: str
    token_type_claim: str
    token_type_value: str
    ca_file: Optional[str] = None
    # Cognito only: needed for DescribeUserPoolClient.
    user_pool_id: str = ""

    @property
    def configured(self) -> bool:
        """True when users can be authenticated (i.e. NOT dev mode)."""
        return bool(self.issuer and self.client_id and self.authorize_url)

    @property
    def is_cognito(self) -> bool:
        return self.provider == PROVIDER_COGNITO

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None, *,
                 region: Optional[str] = None) -> "OidcConfig":
        env = os.environ if environ is None else environ
        provider = (_get(env, "IDP_PROVIDER") or PROVIDER_COGNITO).lower()
        if provider not in PROVIDERS:
            raise OidcConfigError(f"IDP_PROVIDER must be one of {_PROVIDERS_TEXT}.")
        defaults = _DEFAULTS[provider]
        region = (region or _get(env, "BEDROCK_REGION") or _get(env, "AWS_REGION")
                  or "eu-central-1")

        pool_id = ""
        if provider == PROVIDER_COGNITO:
            pool_id = _get(env, "COGNITO_USER_POOL_ID")
            domain = _https(_get(env, "COGNITO_DOMAIN"))
            issuer = (f"https://cognito-idp.{region}.amazonaws.com/{pool_id}"
                      if pool_id else "")
            derived = {
                "jwks_url": f"{issuer}/.well-known/jwks.json" if issuer else "",
                "authorize_url": f"{domain}/oauth2/authorize" if domain else "",
                "token_url": f"{domain}/oauth2/token" if domain else "",
                "logout_url": f"{domain}/logout" if domain else "",
            }
            client_id = _get(env, "COGNITO_CLIENT_ID")
            m2m_client_id = _get(env, "COGNITO_M2M_CLIENT_ID")
        else:
            issuer = _https(_get(env, "OIDC_ISSUER"))
            back = _https(_get(env, "OIDC_BACKCHANNEL_URL")) or issuer
            derived = {
                "jwks_url": f"{back}{_KEYCLOAK_PATHS['jwks']}" if back else "",
                "authorize_url": (f"{issuer}{_KEYCLOAK_PATHS['authorize']}"
                                  if issuer else ""),
                "token_url": f"{back}{_KEYCLOAK_PATHS['grant']}" if back else "",
                "logout_url": f"{issuer}{_KEYCLOAK_PATHS['logout']}" if issuer else "",
            }
            client_id = ""
            m2m_client_id = ""

        # OIDC_ISSUER also overrides the derived Cognito issuer (e.g. a test pool).
        issuer = _https(_get(env, "OIDC_ISSUER")) or issuer
        return cls(
            provider=provider,
            issuer=issuer,
            jwks_url=_get(env, "OIDC_JWKS_URL") or derived["jwks_url"],
            authorize_url=_get(env, "OIDC_AUTHORIZE_URL") or derived["authorize_url"],
            token_url=_get(env, "OIDC_TOKEN_URL") or derived["token_url"],
            logout_url=_get(env, "OIDC_LOGOUT_URL") or derived["logout_url"],
            logout_redirect_param=(_get(env, "OIDC_LOGOUT_REDIRECT_PARAM")
                                   or defaults["logout_redirect_param"]),
            client_id=_get(env, "OIDC_CLIENT_ID") or client_id,
            m2m_client_id=_get(env, "OIDC_M2M_CLIENT_ID") or m2m_client_id,
            groups_claim=_get(env, "OIDC_GROUPS_CLAIM") or defaults["groups_claim"],
            client_id_claim=(_get(env, "OIDC_CLIENT_ID_CLAIM")
                             or defaults["client_id_claim"]),
            token_type_claim=(_get(env, "OIDC_TOKEN_TYPE_CLAIM")
                              or defaults["access_claim"]),
            token_type_value=(_get(env, "OIDC_TOKEN_TYPE_VALUE")
                              or defaults["access_value"]),
            ca_file=_get(env, "OIDC_CA_FILE") or None,
            user_pool_id=pool_id,
        )


def configured(environ: Optional[Mapping[str, str]] = None) -> bool:
    """True when the configured IdP can authenticate users (NOT dev mode).

    An unknown ``IDP_PROVIDER``, or ``IDP_PROVIDER=keycloak`` with its settings
    missing, counts as configured so the caller goes on to load the IdP and fails
    with a clear error instead of silently starting unauthenticated.
    """
    try:
        cfg = OidcConfig.from_env(environ)
    except OidcConfigError:
        return True
    return cfg.configured or cfg.provider == PROVIDER_KEYCLOAK
