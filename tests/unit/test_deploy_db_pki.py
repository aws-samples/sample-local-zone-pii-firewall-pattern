# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The database and Vault TLS material is created ON the Vault host.

``scripts/vault/tls.sh`` runs on the Vault host: ``tls <ip>`` issues the
certificates with openssl and prints only the CA certificate. PostgreSQL credentials
are not part of this: Vault's database secrets engine issues them
(``scripts/vault/vault-setup.sh configure-database``).

What is tested here, and what is not
------------------------------------
* The script text: the OpenSSL 3 extensions (CA SubjectKeyIdentifier + keyCertSign,
  leaf SKI + AKI, the SANs), that the CA key is deleted, and that nothing but the CA
  certificate is printed.
* A verify-full handshake against certificates built IN-PROCESS with exactly the
  extension set parsed from the script's openssl config sections. That proves the
  requested extensions are sufficient for a verify-full client, but it does not run
  the openssl CLI: the unit tests may not create processes. The live deploy runs it.
* The deploy step: which commands reach the Vault host and the Backend, that the
  CA certificate read back from SSM output is what the Backend receives, and that
  no password or key appears in any of it.
"""
from __future__ import annotations

import datetime
import ipaddress
import re
import socket
import ssl
import sys
import threading

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from deploy_test_support import (
    FAKE_CA_PEM, IPS, OUTPUTS, REPO_ROOT, FakeSession, SsmRecorder, load_deploy, make_args,
)

_SCRIPT = REPO_ROOT / "scripts" / "vault" / "tls.sh"
VAULT_IP = IPS["i-vault"]


@pytest.fixture(scope="module")
def deploy():
    return load_deploy("pii_fw_deploy_db_tls")


@pytest.fixture(scope="module")
def script() -> str:
    return _SCRIPT.read_text(encoding="utf-8")


def _section(script: str, name: str) -> dict:
    """``key = value`` pairs of one ``[name]`` section in the script's heredocs."""
    lines = script.splitlines()
    start = lines.index(f"[{name}]") + 1
    out = {}
    for line in lines[start:]:
        if line.startswith("[") or line.strip() == "CNF":
            break
        if "=" in line:
            key, value = (part.strip() for part in line.split("=", 1))
            out[key] = value
    assert out, f"section [{name}] is empty"
    return out


# --------------------------------------------------------------------------- #
# Script text
# --------------------------------------------------------------------------- #
def test_ca_section_carries_what_openssl3_needs(script):
    ca = _section(script, "v3_ca")
    assert ca["basicConstraints"] == "critical,CA:TRUE,pathlen:0"
    assert "keyCertSign" in ca["keyUsage"] and ca["keyUsage"].startswith("critical,")
    assert ca["subjectKeyIdentifier"] == "hash"


@pytest.mark.parametrize("leaf, san", [
    # PostgreSQL: dialled by the Backend at the private IP (verify-full) and by
    # Vault's database secrets engine on 127.0.0.1.
    ("pg", "IP:$ip,IP:127.0.0.1,DNS:localhost"),
    # HashiCorp Vault listener: dialled by the Backend at the private IP and by the
    # host's own CLI / boot-time unlock at 127.0.0.1.
    ("vault", "IP:$ip,IP:127.0.0.1,DNS:localhost"),
])
def test_each_leaf_pairs_with_the_ca_and_names_what_is_dialled(script, leaf, san):
    sec = _section(script, leaf)
    assert sec["subjectAltName"] == san
    assert sec["subjectKeyIdentifier"] == "hash"
    assert sec["authorityKeyIdentifier"] == "keyid:always"
    assert sec["basicConstraints"] == "critical,CA:FALSE"
    assert sec["extendedKeyUsage"] == "serverAuth"


def test_ca_private_key_is_deleted_and_never_installed(script):
    assert re.search(r"mktemp -d \"\$STAGE_DIR/tls\.XXXXXX\"", script)
    assert 'rm -rf "$WORK_DIR"' in script and "trap _cleanup_work EXIT" in script
    installed = re.findall(r'install -m \d+ .*"\$work/([a-z.]+)"', script)
    assert sorted(installed) == ["ca.crt", "pg.crt", "pg.key", "vault.crt", "vault.key"]
    assert "ca.key\" \"$TLS_DIR" not in script


def test_only_the_ca_certificate_is_printed(script):
    printed = [ln.strip() for ln in script.splitlines() if ln.strip().startswith("cat \"$")]
    # The CA certificate, and (keycloak mode) the certificates it signs for CSRs
    # whose keys stayed on their own hosts. Both are public; no .key is ever printed.
    assert sorted(printed) == ['cat "$TLS_DIR/ca.crt"', 'cat "$work/$name.crt"']
    assert "set -x" not in script


def test_private_keys_are_0600_and_postgres_owns_its_key_when_it_exists(script):
    assert re.search(r'install -m 0600 .*"\$work/pg.key"', script)
    assert re.search(r'install -m 0600 .*"\$work/vault.key"', script)
    assert 'chown vault:vault "$TLS_DIR/vault.key"' in script
    assert 'if id postgres >/dev/null 2>&1; then' in script
    assert 'chown postgres:postgres "$TLS_DIR/pg.key"' in script


# --------------------------------------------------------------------------- #
# A verify-full handshake with the script's extension set
# --------------------------------------------------------------------------- #
_KU = {
    "digitalSignature": "digital_signature", "keyEncipherment": "key_encipherment",
    "keyCertSign": "key_cert_sign", "cRLSign": "crl_sign",
}


def _extensions(section: dict, subject_key, issuer_key, subs: dict):
    """Translate the openssl config section into cryptography extensions.

    Raises on any key it does not know, so a change to the script that this
    translation cannot represent fails the test instead of being skipped.
    """
    exts = []
    for key, value in section.items():
        for var, real in subs.items():
            value = value.replace(var, real)
        parts = [p.strip() for p in value.split(",")]
        critical = parts[0] == "critical"
        if critical:
            parts = parts[1:]
        if key == "basicConstraints":
            ca = "CA:TRUE" in parts
            path = next((int(p.split(":")[1]) for p in parts if p.startswith("pathlen:")), None)
            exts.append((x509.BasicConstraints(ca=ca, path_length=path), critical))
        elif key == "keyUsage":
            flags = {v: False for v in ("digital_signature", "content_commitment",
                                        "key_encipherment", "data_encipherment",
                                        "key_agreement", "key_cert_sign", "crl_sign",
                                        "encipher_only", "decipher_only")}
            for p in parts:
                flags[_KU[p]] = True
            exts.append((x509.KeyUsage(**flags), critical))
        elif key == "extendedKeyUsage":
            assert parts == ["serverAuth"]
            exts.append((x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical))
        elif key == "subjectAltName":
            names = []
            for p in parts:
                kind, val = p.split(":", 1)
                names.append(x509.IPAddress(ipaddress.ip_address(val)) if kind == "IP"
                             else x509.DNSName(val))
            exts.append((x509.SubjectAlternativeName(names), critical))
        elif key == "subjectKeyIdentifier":
            exts.append((x509.SubjectKeyIdentifier.from_public_key(subject_key.public_key()),
                         critical))
        elif key == "authorityKeyIdentifier":
            exts.append((x509.AuthorityKeyIdentifier.from_issuer_public_key(
                issuer_key.public_key()), critical))
        else:
            raise AssertionError(f"untranslated openssl extension {key!r}")
    return exts


def _build(name, subject_key, issuer_name, issuer_key, exts):
    now = datetime.datetime.now(datetime.timezone.utc)
    builder = (x509.CertificateBuilder()
               .subject_name(name).issuer_name(issuer_name)
               .public_key(subject_key.public_key())
               .serial_number(x509.random_serial_number())
               .not_valid_before(now - datetime.timedelta(minutes=1))
               .not_valid_after(now + datetime.timedelta(days=1)))
    for ext, critical in exts:
        builder = builder.add_extension(ext, critical=critical)
    return builder.sign(issuer_key, hashes.SHA256())


@pytest.fixture(scope="module")
def script_pki(script):
    def key():
        return rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def name(cn):
        return x509.Name([x509.NameAttribute(NameOID.ORGANIZATION_NAME, "PII Firewall"),
                          x509.NameAttribute(NameOID.COMMON_NAME, cn)])

    subs = {"$ip": VAULT_IP}
    ca_key = key()
    ca = _build(name("PII Firewall deploy CA"), ca_key, name("PII Firewall deploy CA"),
                ca_key, _extensions(_section(script, "v3_ca"), ca_key, ca_key, subs))
    pem = serialization.Encoding.PEM
    out = {"ca_cert": ca.public_bytes(pem)}
    for leaf in ("pg", "vault"):
        leaf_key = key()
        cert = _build(name(leaf), leaf_key, ca.subject, ca_key,
                      _extensions(_section(script, leaf), leaf_key, ca_key, subs))
        out[f"{leaf}_cert"] = cert.public_bytes(pem)
        out[f"{leaf}_key"] = leaf_key.private_bytes(
            pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    return out


def _handshake(tmp_path, ca_pem, cert_pem, key_pem, server_hostname):
    """Serve ``cert_pem`` on loopback and connect verifying against ``ca_pem``.

    ``server_hostname`` drives the SAN check independently of the address dialled,
    which is what lets a certificate issued for a private IP be verified here.
    """
    ca_file = tmp_path / "ca.crt"
    cert_file = tmp_path / "server.crt"
    key_file = tmp_path / "server.key"
    ca_file.write_bytes(ca_pem)
    cert_file.write_bytes(cert_pem)
    key_file.write_bytes(key_pem)

    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    server_ctx.load_cert_chain(certfile=str(cert_file), keyfile=str(key_file))

    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    error = {}

    def serve():
        # A socket or TLS error (OSError, which includes ssl.SSLError) is reported to
        # the test below; an error of any other type is recorded too, so it cannot pass.
        served = False
        try:
            try:
                raw, _ = listener.accept()
                with server_ctx.wrap_socket(raw, server_side=True) as tls:
                    tls.sendall(b"ok")
            except OSError as exc:
                error["server"] = exc
            served = True
        finally:
            if not served:
                error["server"] = sys.exc_info()[1]

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        client_ctx = ssl.create_default_context(
            ssl.Purpose.SERVER_AUTH, cafile=str(ca_file)
        )
        client_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        # Exactly what sslmode=verify-full does, stated explicitly.
        assert client_ctx.check_hostname is True
        assert client_ctx.verify_mode == ssl.CERT_REQUIRED
        with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
            with client_ctx.wrap_socket(raw, server_hostname=server_hostname) as tls:
                assert tls.recv(2) == b"ok"
                peer = tls.getpeercert()
    finally:
        # Deliberately not re-raised: when the CLIENT rejects the certificate the
        # server also sees a handshake failure ("unknown ca"), and raising that
        # from here would mask the client-side SSLCertVerificationError the
        # negative tests are asserting on.
        thread.join(5)
        listener.close()
    assert "server" not in error, f"server-side handshake failed: {error.get('server')}"
    return peer


@pytest.mark.parametrize("name", [VAULT_IP, "127.0.0.1"])
def test_the_postgres_certificate_verifies_for_the_backend_and_for_vault(
        script_pki, tmp_path, name):
    assert _handshake(tmp_path, script_pki["ca_cert"], script_pki["pg_cert"],
                      script_pki["pg_key"], name)


@pytest.mark.parametrize("name", [VAULT_IP, "127.0.0.1", "localhost"])
def test_the_vault_listener_certificate_verifies_for_every_name_it_is_dialled_by(
        script_pki, tmp_path, name):
    assert _handshake(tmp_path, script_pki["ca_cert"], script_pki["vault_cert"],
                      script_pki["vault_key"], name)


def test_verify_full_rejects_the_wrong_ip(script_pki, tmp_path):
    with pytest.raises(ssl.SSLCertVerificationError):
        _handshake(tmp_path, script_pki["ca_cert"], script_pki["pg_cert"],
                   script_pki["pg_key"], "10.0.2.201")


# --------------------------------------------------------------------------- #
# The deploy step
# --------------------------------------------------------------------------- #
def test_the_deploy_machine_issues_no_keys(deploy):
    assert not hasattr(deploy, "build_db_pki")
    assert not hasattr(deploy, "_import_cryptography")


def test_ca_extraction_accepts_one_certificate_only(deploy):
    good = f"noise\nPIIFW_CA_CERT_BEGIN\n{FAKE_CA_PEM}\nPIIFW_CA_CERT_END\nTLS_OK\n"
    assert deploy._extract_ca_certificate(good) == (FAKE_CA_PEM + "\n").encode()
    for bad in (
        "TLS_OK",
        f"PIIFW_CA_CERT_BEGIN\n{FAKE_CA_PEM}\n{FAKE_CA_PEM}\nPIIFW_CA_CERT_END",
        "PIIFW_CA_CERT_BEGIN\n-----BEGIN PRIVATE KEY-----\nx\n-----END PRIVATE KEY-----"
        "\nPIIFW_CA_CERT_END",
    ):
        with pytest.raises(deploy.StepError):
            deploy._extract_ca_certificate(bad)


@pytest.fixture
def pg_run(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    vault_ip, _ = deploy.deploy_database_credentials(
        FakeSession(), make_args(deploy), "i-vault", "i-backend", dict(OUTPUTS))
    deploy.deploy_database_schema(FakeSession(), make_args(deploy), "i-vault",
                                  "i-backend", vault_ip)
    return rec


def test_the_scripts_are_shipped_and_run_in_order(deploy, pg_run):
    vault_puts = pg_run.puts_to("i-vault")
    assert vault_puts[deploy.TLS_REMOTE].data == _SCRIPT.read_bytes()
    assert vault_puts[deploy.VAULT_SETUP_REMOTE].data == deploy.VAULT_SETUP_SCRIPT.read_bytes()
    vault_runs = [r.text for r in pg_run.runs if r.instance == "i-vault"]
    tls = next(i for i, t in enumerate(vault_runs) if "tls.sh' tls" in t)
    install = next(i for i, t in enumerate(vault_runs) if "postgresql16-server" in t)
    configure = next(i for i, t in enumerate(vault_runs) if "ssl = on" in t)
    roles = next(i for i, t in enumerate(vault_runs) if "NOLOGIN" in t)
    engine = next(i for i, t in enumerate(vault_runs) if "configure-database" in t)
    # TLS before PostgreSQL (ssl = on needs the files); the Vault engine last, once
    # the group role and the database exist.
    assert tls < install < configure < roles < engine
    assert f"'{VAULT_IP}'" in vault_runs[tls]
    # pg.key goes to the postgres user AFTER the server package created that user.
    assert "chown postgres:postgres '/etc/pii-firewall/tls/pg.key'" in vault_runs[configure]
    assert f"listen_addresses = '{VAULT_IP},127.0.0.1'" in vault_runs[configure]
    assert f"hostssl piifw           all             {IPS['i-backend']}/32" in vault_runs[configure]


def test_the_backend_receives_exactly_the_public_ca_from_the_vault_output(deploy, pg_run):
    backend_puts = pg_run.puts_to("i-backend")
    assert backend_puts[deploy.BACKEND_DB_CA].data == (FAKE_CA_PEM + "\n").encode()
    for put in pg_run.puts:
        assert b"PRIVATE KEY" not in put.data


def test_no_password_or_key_material_in_any_command(pg_run):
    for text in pg_run.everything():
        assert "PRIVATE KEY" not in text
    # The COMMANDS carry no password at all.
    for run in pg_run.runs:
        assert "-v pw=" not in run.text
        assert "PASSWORD '" not in run.text


def test_the_backend_db_check_is_a_shipped_script(deploy, pg_run):
    paths = pg_run.puts_to("i-backend")
    assert f"{deploy.BACKEND_CHECKS_REMOTE}/db_e2e_check.py" in paths
    verify = next(r.text for r in pg_run.runs if "db_e2e_check.py" in r.text)
    assert ". '/etc/pii-firewall.env'" not in verify


# --------------------------------------------------------------------------- #
# The app tarball must contain every module the Backend imports
# --------------------------------------------------------------------------- #
def test_the_app_tarball_ships_every_top_level_module_the_packages_import(deploy):
    """Guards the one packaging error that stops the Backend completely.

    ``_build_app_tarball`` adds package DIRECTORIES. A new module at
    ``backend/<name>.py`` is therefore invisible to it unless it is also listed in
    ``BACKEND_TOP_LEVEL_MODULES`` - and because ``rulesdb``/``vectordb``/
    ``sessionsdb`` do ``import db_connection`` at module scope, omitting it does
    not degrade the database path, it stops the orchestrator importing at all.

    So rather than trusting the list, this derives the requirement: every
    top-level ``import X`` in the shipped packages that resolves to a file in
    ``backend/`` must be in the tarball.
    """
    import ast
    import io
    import tarfile

    backend = REPO_ROOT / "backend"
    packages = ("orchestrator", "redactor", "rulesdb", "vectordb", "sessionsdb")

    needed = set()
    for package in packages:
        for source in (backend / package).rglob("*.py"):
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module.split(".")[0]]
                for name in names:
                    if (backend / f"{name}.py").is_file():
                        needed.add(f"{name}.py")

    assert needed, "no top-level backend imports found; this test has stopped working"

    blob = deploy._build_app_tarball()
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        shipped = set(tar.getnames())

    missing = sorted(needed - shipped)
    assert not missing, (
        "these modules are imported by the shipped packages but are not in the app "
        f"tarball, so the Backend would fail to import: {missing}. Add them to "
        "scripts/deploy.py::BACKEND_TOP_LEVEL_MODULES."
    )


def test_the_tarball_still_ships_the_packages_and_static_assets(deploy):
    import io
    import tarfile

    blob = deploy._build_app_tarball()
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        names = set(tar.getnames())
    for expected in (
        "orchestrator/app.py",
        "orchestrator/cognito_m2m.py",
        "rulesdb/client.py",
        "vectordb/client.py",
        "sessionsdb/client.py",
        "db_connection.py",
    ):
        assert expected in names, expected
