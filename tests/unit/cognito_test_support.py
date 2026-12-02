# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Shared helpers for testing Cognito token verification offline.

WHY THIS EXISTS
---------------
``backend/auth_middleware.py`` and the Backend's authenticator verify a Cognito
token with PyJWT against the pool's JWKS. A test that stubs out
``is_valid`` proves only that the caller checks *something*; it would still pass
if the verification accepted an unsigned token, the wrong issuer, or an expired
one - which are precisely the failures that matter.

So instead of stubbing the verification, these helpers mint REAL RS256 tokens
with a locally generated key pair and inject a fake JWKS client that returns the
matching public key. ``jwt.decode`` then runs for real: signature, issuer, expiry
and the ``require`` list are all genuinely enforced, and the only thing faked is
the network fetch of the public key.
"""
from __future__ import annotations

import time
from typing import Optional

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

# One key pair for the whole test session: generating RSA keys is the slow part,
# and every test here wants the same "pool".
_PRIVATE_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_PUBLIC_KEY = _PRIVATE_KEY.public_key()

REGION = "eu-central-1"
USER_POOL_ID = "eu-central-1_TESTPOOL"
ISSUER = f"https://cognito-idp.{REGION}.amazonaws.com/{USER_POOL_ID}"
USER_CLIENT_ID = "test-browser-client"
M2M_CLIENT_ID = "test-m2m-client"
# Values of the Cognito ``token_use`` claim.
USE_ACCESS = "access"
USE_ID = "id"


class FakeJwksClient:
    """Stands in for ``PyJWKClient``, returning the local public key.

    Only the one method the production code calls is implemented, so if that call
    ever changes shape the tests fail loudly instead of silently skipping
    verification.
    """

    def __init__(self, key=_PUBLIC_KEY) -> None:
        self._key = key

    def get_signing_key_from_jwt(self, token):
        """The local public key, whatever ``token`` names (as ``PyJWKClient`` would)."""
        class _Signing:
            key = self._key

        return _Signing()


def sign_token(claims: dict, *, key=None) -> str:
    """Sign ``claims`` as an RS256 JWT with the test key (or another one)."""
    return jwt.encode(claims, key or _PRIVATE_KEY, algorithm="RS256")


def m2m_claims(
    *,
    scope: str,
    client_id: str = M2M_CLIENT_ID,
    token_use: str = USE_ACCESS,
    issuer: str = ISSUER,
    expires_in: int = 3600,
    extra: Optional[dict] = None,
) -> dict:
    """Claims shaped like a Cognito ``client_credentials`` access token.

    ``expires_in`` may be negative to build an already-expired token.
    """
    now = int(time.time())
    claims = {
        "sub": client_id,
        "iss": issuer,
        "client_id": client_id,
        "token_use": token_use,
        "scope": scope,
        "auth_time": now,
        "iat": now,
        "exp": now + expires_in,
        "version": 2,
    }
    if extra:
        claims.update(extra)
    return claims


def user_claims(
    *,
    client_id: str = USER_CLIENT_ID,
    issuer: str = ISSUER,
    expires_in: int = 3600,
    audience: Optional[str] = None,
) -> dict:
    """Claims shaped like a Cognito user (access or id) token."""
    now = int(time.time())
    claims = {
        "sub": "11111111-2222-3333-4444-555555555555",
        "iss": issuer,
        "token_use": USE_ACCESS,
        "client_id": client_id,
        "username": "testuser@pii-firewall.local",
        "iat": now,
        "exp": now + expires_in,
    }
    if audience is not None:
        claims["aud"] = audience
    return claims


def new_m2m_token(scope: str, **kwargs) -> str:
    """Convenience: a signed access token for ``scope``."""
    return sign_token(m2m_claims(scope=scope, **kwargs))
