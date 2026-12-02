# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The E2E suite's HTTPS session trusts and pins the ALB certificate only.

A local TLS server (a thread in this process, on 127.0.0.1) presents a self-signed
certificate shaped like the one scripts/deploy.py imports (CN and SAN
``pii-firewall-test.local``, which is not the host name connected to). The session
from tests/e2e/alb_tls.py must accept exactly that certificate and refuse any other,
including one that chains to the pinned certificate.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import http.server
import ssl
import threading
from pathlib import Path

import pytest
import requests
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

import alb_tls


CERT_CN = "pii-firewall-test.local"


def _name(cn: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])


def _certificate(cn: str = CERT_CN, issuer=None, days: int = 2, ca: bool = False):
    """(cert, key); self-signed unless ``issuer`` = (cert, key) is given."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = dt.datetime.now(dt.timezone.utc)
    builder = (x509.CertificateBuilder()
               .subject_name(_name(cn))
               .issuer_name(issuer[0].subject if issuer else _name(cn))
               .public_key(key.public_key())
               .serial_number(x509.random_serial_number())
               .not_valid_before(now - dt.timedelta(days=max(0, -days) + 1))
               .not_valid_after(now + dt.timedelta(days=days))
               .add_extension(x509.SubjectAlternativeName([x509.DNSName(cn)]), critical=False))
    builder = builder.add_extension(
        x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
    if issuer:
        builder = builder.add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer[1].public_key()),
            critical=False)
    if ca:
        builder = (builder
                   .add_extension(x509.BasicConstraints(ca=True, path_length=0),
                                  critical=True)
                   .add_extension(x509.KeyUsage(
                       digital_signature=False, content_commitment=False,
                       key_encipherment=False, data_encipherment=False, key_agreement=False,
                       key_cert_sign=True, crl_sign=True, encipher_only=False,
                       decipher_only=False), critical=True))
    cert = builder.sign(issuer[1] if issuer else key, hashes.SHA256())
    return cert, key


def _pem(cert) -> bytes:
    return cert.public_bytes(serialization.Encoding.PEM)


def _key_pem(key) -> bytes:
    return key.private_bytes(serialization.Encoding.PEM,
                             serialization.PrivateFormat.TraditionalOpenSSL,
                             serialization.NoEncryption())


def _write(path: Path, data: bytes) -> str:
    path.write_bytes(data)
    path.chmod(0o600)
    return str(path)


class _Ok(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{"status":"ok"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


class _QuietServer(http.server.HTTPServer):
    def handle_error(self, request, client_address):
        """A refused handshake is the expected outcome here, not a server fault."""


@pytest.fixture
def tls_server(tmp_path):
    """Start a TLS server presenting ``chain`` (leaf first); yields a starter."""
    servers = []

    def start(cert, key, chain=()):
        cert_file = _write(tmp_path / f"server-{len(servers)}.pem",
                           _pem(cert) + b"".join(_pem(c) for c in chain))
        key_file = _write(tmp_path / f"server-{len(servers)}.key", _key_pem(key))
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(cert_file, key_file)
        server = _QuietServer(("127.0.0.1", 0), _Ok)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        servers.append((server, thread))
        return f"https://127.0.0.1:{server.server_address[1]}"

    yield start
    for server, thread in servers:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_the_pinned_certificate_is_accepted(tmp_path, tls_server):
    cert, key = _certificate()
    url = tls_server(cert, key)
    session = alb_tls.https_session(_write(tmp_path / "pin.pem", _pem(cert)))
    resp = session.get(f"{url}/health", timeout=10)
    assert resp.status_code == 200 and resp.json() == {"status": "ok"}


def test_a_different_certificate_is_refused(tmp_path, tls_server):
    served, key = _certificate()
    pinned, _ = _certificate()
    url = tls_server(served, key)
    session = alb_tls.https_session(_write(tmp_path / "pin.pem", _pem(pinned)))
    with pytest.raises(requests.exceptions.SSLError):
        session.get(f"{url}/health", timeout=10)


def test_a_certificate_that_chains_to_the_pinned_one_is_still_refused(tmp_path, tls_server):
    ca = _certificate("pii-firewall-test-ca.local", ca=True)
    leaf, leaf_key = _certificate(issuer=ca)
    url = tls_server(leaf, leaf_key, chain=(ca[0],))
    session = alb_tls.https_session(_write(tmp_path / "pin.pem", _pem(ca[0])))
    with pytest.raises(requests.exceptions.SSLError):
        session.get(f"{url}/health", timeout=10)


def test_an_expired_pinned_certificate_is_refused(tmp_path, tls_server):
    cert, key = _certificate(days=-1)
    url = tls_server(cert, key)
    session = alb_tls.https_session(_write(tmp_path / "pin.pem", _pem(cert)))
    with pytest.raises(requests.exceptions.SSLError):
        session.get(f"{url}/health", timeout=10)


@pytest.mark.parametrize("ca_file", [None, ""])
def test_without_a_pinned_file_no_session_is_built(ca_file, monkeypatch):
    with pytest.raises(alb_tls.CertificatePinError, match=alb_tls.ENV_CA_FILE):
        alb_tls.https_session(ca_file)
    monkeypatch.delenv(alb_tls.ENV_CA_FILE, raising=False)
    with pytest.raises(alb_tls.CertificatePinError, match=alb_tls.ENV_CA_FILE):
        alb_tls.https_session_from_env()


def test_the_environment_cannot_widen_what_is_trusted(tmp_path, tls_server, monkeypatch):
    served, key = _certificate()
    pinned, _ = _certificate()
    url = tls_server(served, key)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", _write(tmp_path / "served.pem", _pem(served)))
    session = alb_tls.https_session(_write(tmp_path / "pin.pem", _pem(pinned)))
    assert session.trust_env is False
    with pytest.raises(requests.exceptions.SSLError):
        session.get(f"{url}/health", timeout=10)


def test_the_expected_fingerprint_must_match_the_file(tmp_path):
    cert, _ = _certificate()
    other, _ = _certificate()
    pin = _write(tmp_path / "pin.pem", _pem(cert))
    own = hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).hexdigest()
    wrong = hashlib.sha256(other.public_bytes(serialization.Encoding.DER)).hexdigest()
    colon_form = ":".join(own[i:i + 2] for i in range(0, 64, 2)).upper()
    assert alb_tls.https_session(pin, colon_form).verify == pin
    with pytest.raises(alb_tls.CertificatePinError):
        alb_tls.https_session(pin, wrong)


def test_the_session_from_the_environment_pins_the_file(tmp_path, monkeypatch):
    cert, _ = _certificate()
    pin = _write(tmp_path / "pin.pem", _pem(cert))
    monkeypatch.setenv(alb_tls.ENV_CA_FILE, pin)
    monkeypatch.delenv(alb_tls.ENV_FINGERPRINT, raising=False)
    session = alb_tls.https_session_from_env()
    adapter = session.get_adapter("https://example.invalid/")
    assert isinstance(adapter, alb_tls.PinnedCertificateAdapter)
    assert adapter.fingerprint == hashlib.sha256(
        cert.public_bytes(serialization.Encoding.DER)).hexdigest()


@pytest.mark.parametrize("content,reason", [
    (b"", "0 certificates"),
    (b"not a certificate\n", "0 certificates"),
])
def test_a_file_without_one_certificate_is_rejected(tmp_path, content, reason):
    with pytest.raises(alb_tls.CertificatePinError, match=reason):
        alb_tls.load_pinned_certificate(_write(tmp_path / "pin.pem", content))


def test_a_file_with_two_certificates_is_rejected(tmp_path):
    first, _ = _certificate()
    second, _ = _certificate()
    with pytest.raises(alb_tls.CertificatePinError, match="2 certificates"):
        alb_tls.load_pinned_certificate(
            _write(tmp_path / "pin.pem", _pem(first) + _pem(second)))


def test_a_file_with_key_material_is_rejected(tmp_path):
    cert, key = _certificate()
    with pytest.raises(alb_tls.CertificatePinError, match="key material"):
        alb_tls.load_pinned_certificate(
            _write(tmp_path / "pin.pem", _pem(cert) + _key_pem(key)))


def test_an_absent_file_is_rejected(tmp_path):
    with pytest.raises(alb_tls.CertificatePinError, match="unreadable"):
        alb_tls.load_pinned_certificate(str(tmp_path / "absent.pem"))


@pytest.mark.parametrize("value", ["", "abc", "zz" * 32, "ab" * 31])
def test_a_malformed_fingerprint_is_rejected(value):
    with pytest.raises(alb_tls.CertificatePinError):
        alb_tls.normalize_fingerprint(value)
