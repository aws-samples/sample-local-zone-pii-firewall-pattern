# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The ALB-signed ``x-amzn-oidc-data`` token is verified as the load balancer sends it.

An Application Load Balancer encodes the header, payload and signature of this ES256
token with standard Base64URL padding (trailing ``=``) and signs the padded header and
payload. The Backend verifies it with PyJWT, so the pinned PyJWT must accept that
padding, check the signature over the padded segments, and refuse a tampered token.
The ALB public key is a throwaway key generated here; the lookup is stubbed.
"""
from __future__ import annotations

import base64
import json
import time

import pytest

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

import orchestrator.app as app_module
from cryptography.hazmat.primitives.asymmetric import ec


ALB_ARN = ("arn:aws:elasticloadbalancing:eu-central-1:111122223333:"
           "loadbalancer/app/pii-firewall-alb/0123456789abcdef")
KID = "11111111-2222-3333-4444-555555555555"
_KEY = ec.generate_private_key(ec.SECP256R1())
_PUBLIC_PEM = _KEY.public_key().public_bytes(
    serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()


def _b64_padded(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode()


def _alb_token(claims: dict, *, signer: str = ALB_ARN) -> str:
    header = {"typ": "JWT", "kid": KID, "alg": "ES256", "iss": "https://idp.example",
              "client": "test-browser-client", "signer": signer, "exp": claims["exp"]}
    signing_input = (_b64_padded(json.dumps(header).encode()) + "."
                     + _b64_padded(json.dumps(claims).encode()))
    r, s = decode_dss_signature(_KEY.sign(signing_input.encode(), ec.ECDSA(hashes.SHA256())))
    signature = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    return signing_input + "." + _b64_padded(signature)


@pytest.fixture
def auth(monkeypatch):
    authenticator = app_module.CognitoAuthenticator(
        region="eu-central-1", user_pool_id="eu-central-1_TESTPOOL",
        client_id="test-browser-client", domain="idp.example",
        redirect_uri="https://alb.example/oauth2/idpresponse", expected_alb_arn=ALB_ARN)
    monkeypatch.setattr(authenticator, "_alb_public_key", lambda kid: _PUBLIC_PEM)
    return authenticator


def _claims(**extra):
    return {"sub": "11111111-2222-3333-4444-555555555555",
            "email": "testuser@pii-firewall.local", "exp": int(time.time()) + 300, **extra}


def test_the_padded_token_is_padded_like_the_alb_sends_it():
    token = _alb_token(_claims())
    assert any(part.endswith("=") for part in token.split("."))


def test_a_padded_alb_token_is_accepted(auth):
    claims = auth._verify_alb_oidc_data(_alb_token(_claims()))
    assert claims["email"] == "testuser@pii-firewall.local"


def test_a_tampered_payload_is_refused(auth):
    head, _, sig = _alb_token(_claims()).split(".")
    forged = _b64_padded(json.dumps(_claims(email="someone@else.example")).encode())
    with pytest.raises(app_module.AuthError):
        auth._verify_alb_oidc_data(".".join((head, forged, sig)))


def test_another_load_balancer_is_refused(auth):
    other = ALB_ARN.replace("0123456789abcdef", "fedcba9876543210")
    with pytest.raises(app_module.AuthError):
        auth._verify_alb_oidc_data(_alb_token(_claims(), signer=other))


def test_an_expired_token_is_refused(auth):
    with pytest.raises(app_module.AuthError):
        auth._verify_alb_oidc_data(_alb_token(_claims(exp=int(time.time()) - 60)))
