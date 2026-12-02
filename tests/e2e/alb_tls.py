# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""HTTPS to the stack's public entry point, with its certificate verified.

A test deploy's ALB serves the self-signed certificate scripts/deploy.py imported
into ACM. scripts/e2e.sh reads that certificate's public body from ACM into a 0600
file and passes its path in ``E2E_ALB_CA_FILE``. The session built here then:

* trusts that one certificate and nothing else (``verify`` is the file), so OpenSSL
  checks the chain, the signature and the validity dates against it;
* pins its SHA-256 fingerprint (urllib3 ``assert_fingerprint``), so any other
  certificate is refused even if it chains to the same name. The pin replaces the
  host-name match, because the certificate names ``pii-firewall-test.local`` and
  not the ALB's DNS name;
* ignores the proxy and CA-bundle environment variables (``trust_env = False``), so
  nothing outside this module can widen what is trusted.

``E2E_ALB_CERT_SHA256`` optionally names the expected fingerprint as well; the file
must then match it. ``E2E_ALB_CA_FILE`` is required: without it no session is built.
In no case is verification turned off. Nothing here starts a process.
"""
from __future__ import annotations

import hashlib
import os
import re
import ssl
from pathlib import Path
from typing import Optional, Tuple

import requests
from requests.adapters import HTTPAdapter


ENV_CA_FILE = "E2E_ALB_CA_FILE"
ENV_FINGERPRINT = "E2E_ALB_CERT_SHA256"

_PEM_RE = re.compile(
    r"-----BEGIN CERTIFICATE-----\s+[A-Za-z0-9+/=\s]+?-----END CERTIFICATE-----")


class CertificatePinError(ValueError):
    """The pinned certificate file or fingerprint is not usable."""


def normalize_fingerprint(value: str) -> str:
    """``AB:cd:...`` or ``abcd...`` -> 64 lowercase hex digits, else an error."""
    text = re.sub(r"[\s:]", "", value or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", text):
        raise CertificatePinError("the SHA-256 fingerprint is not 64 hex digits")
    return text


def load_pinned_certificate(path: str) -> Tuple[str, str]:
    """``(pem, sha256_hex)`` of the single certificate in ``path``.

    The file must hold exactly one PEM certificate and no key material.
    """
    try:
        text = Path(path).read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError) as exc:
        raise CertificatePinError(
            f"the pinned certificate file is unreadable ({type(exc).__name__})") from exc
    if "PRIVATE KEY" in text:
        raise CertificatePinError("the pinned certificate file holds key material")
    blocks = _PEM_RE.findall(text)
    if len(blocks) != 1:
        raise CertificatePinError(
            f"the pinned certificate file holds {len(blocks)} certificates, not 1")
    try:
        der = ssl.PEM_cert_to_DER_cert(blocks[0])
    except ValueError as exc:
        raise CertificatePinError("the pinned certificate is not valid PEM") from exc
    return blocks[0], hashlib.sha256(der).hexdigest()


class PinnedCertificateAdapter(HTTPAdapter):
    """An HTTPS adapter whose connections must present one exact certificate."""

    def __init__(self, fingerprint: str, **kwargs):
        self.fingerprint = normalize_fingerprint(fingerprint)
        super().__init__(**kwargs)

    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        pool_kwargs["assert_fingerprint"] = self.fingerprint
        super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)

    def proxy_manager_for(self, proxy, **proxy_kwargs):
        proxy_kwargs["assert_fingerprint"] = self.fingerprint
        return super().proxy_manager_for(proxy, **proxy_kwargs)


def https_session(ca_file: Optional[str],
                  fingerprint: Optional[str] = None) -> requests.Session:
    """A ``requests.Session`` that verifies the entry point's certificate.

    The session trusts and pins the certificate in ``ca_file`` only; with
    ``fingerprint`` too, the file must have that fingerprint.
    """
    if not ca_file:
        raise CertificatePinError(f"{ENV_CA_FILE} does not name the ALB certificate file")
    _pem, actual = load_pinned_certificate(ca_file)
    if fingerprint and normalize_fingerprint(fingerprint) != actual:
        raise CertificatePinError(
            "the pinned certificate file does not match " + ENV_FINGERPRINT)
    session = requests.Session()
    session.trust_env = False
    session.verify = str(ca_file)
    adapter = PinnedCertificateAdapter(actual)
    session.mount("https://", adapter)
    return session


def https_session_from_env() -> requests.Session:
    """:func:`https_session` configured from ``E2E_ALB_CA_FILE`` / ``E2E_ALB_CERT_SHA256``."""
    return https_session(os.environ.get(ENV_CA_FILE) or None,
                         os.environ.get(ENV_FINGERPRINT) or None)
