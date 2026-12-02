# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The host shell scripts never print a secret (the shell twin of
test_deploy_secret_logging.py).

Their stdout and stderr end up in SSM command output, which SSM keeps. These
scripts handle the Vault unseal key, a root token, an OTP, AppRole credentials, LUKS
keys and the DB role password, so the rule is checked on the text:

* no xtrace (``set -x`` would echo every expanded command, secrets included);
* no echo/printf/log/die line interpolates a secret-holding variable;
* a file that holds a secret is only ever read into a pipe, a command
  substitution or a ``jq --rawfile``, never ``cat``-ed to stdout;
* every vault CLI call that RETURNS a secret is redirected to a file or a pipe.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_SCRIPTS = sorted(
    p for d in ("scripts/vault", "scripts/luks", "scripts/postgres", "scripts/keycloak",
                "scripts/pii-detect")
    for p in (_REPO / d).glob("*.sh")
)

# Variables that hold secret VALUES somewhere in these scripts.
_SECRET_VARS = re.compile(
    r"\$\{?(token|otp|nonce|encoded|pw|VAULT_TOKEN|DB_PASSWORD"
    # Keycloak mode (scripts/keycloak/keycloak-setup.sh).
    r"|user_secret|m2m_secret|admin_pw|ts_pass|USER_SECRET|M2M_SECRET|ADMIN_PW"
    r"|KC_CLI_PASSWORD|KC_DB_PASSWORD|KC_BOOTSTRAP_ADMIN_PASSWORD|luks_key)\b"
)
# Files whose CONTENT is secret.
_SECRET_FILES = ("UNSEAL_FILE", "ROOT_FILE", "INIT_FILE", "APPROLE_SECRET_ID_FILE",
                 "DB_ENV", "ADMIN_ENV", "KEY")
_PRINTERS = re.compile(r"^\s*(echo|printf|log|die)\b")


def _code_lines(path: Path):
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.lstrip().startswith("#"):
            yield number, line


def test_the_scripts_under_test_exist():
    names = {p.name for p in _SCRIPTS}
    assert {"vault-setup.sh", "luks-volume.sh", "tls.sh", "pgvector.sh",
            "keycloak-setup.sh", "client-cert.sh"} <= names


@pytest.mark.parametrize("path", _SCRIPTS, ids=lambda p: p.name)
def test_no_xtrace(path):
    text = path.read_text(encoding="utf-8")
    assert not re.search(r"set\s+-[a-z]*x|set -o xtrace|bash\s+-x", text)


@pytest.mark.parametrize("path", _SCRIPTS, ids=lambda p: p.name)
def test_no_printed_line_interpolates_a_secret(path):
    # A printf whose output is piped into the next command (e.g. into vault on
    # stdin) does not print; everything else does.
    offenders = [f"{path.name}:{n}: {line.strip()}" for n, line in _code_lines(path)
                 if _PRINTERS.match(line) and _SECRET_VARS.search(line)
                 and not re.match(r"^\s*(printf|echo)\b[^|>]*\|", line)]
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize("path", _SCRIPTS, ids=lambda p: p.name)
def test_secret_files_are_never_catted_to_stdout(path):
    offenders = []
    for n, line in _code_lines(path):
        for var in _SECRET_FILES:
            if re.search(rf'\bcat\s+"?\$\{{?{var}\b', line) and "$(cat" not in line:
                offenders.append(f"{path.name}:{n}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


def test_vault_cli_calls_that_return_secrets_never_reach_stdout():
    text = (_REPO / "scripts" / "vault" / "vault-setup.sh").read_text(encoding="utf-8")
    joined = re.sub(r"\\\n\s*", " ", text)
    checks = {
        "operator init": r'vault operator init [^\n]*> "\$INIT_FILE"',
        "secret-id": r'secret-id" \s*> "\$APPROLE_SECRET_ID_FILE\.new"',
        "decode": r'generate-root -decode=- -otp="\$otp" \s*\| tr -d .\\n. > "\$ROOT_FILE\.new"',
        "role-id": r'role-id" > "\$APPROLE_ROLE_ID_FILE\.new"',
    }
    for what, pattern in checks.items():
        assert re.search(pattern, joined), what
    # Every kv put of a generated key reads the value from stdin.
    assert re.findall(r"vault kv put[^\n]*", joined) == [
        'vault kv put -cas=0 "kv/$path" key=- >/dev/null']


def test_the_luks_key_is_only_written_into_a_pipe():
    text = (_REPO / "scripts" / "luks" / "luks-volume.sh").read_text(encoding="utf-8")
    for n, line in enumerate(text.splitlines(), 1):
        if "fetch_key" in line and "fetch_key()" not in line and not line.lstrip().startswith("#"):
            # Into a pipe, or (deploy-time setup) once into an in-memory variable that
            # test_vault_luks_infra.py proves is only ever piped onward.
            assert "fetch_key |" in line or 'luks_key="$(fetch_key)"' in line, f"luks-volume.sh:{n}"
    helper = (_REPO / "scripts" / "luks" / "luks_key.py").read_text(encoding="utf-8")
    # The helper's only stdout write is the key; every diagnostic goes to stderr.
    assert helper.count("sys.stdout.write(") == 1
    assert all("file=sys.stderr" in ln for ln in helper.splitlines() if "print(" in ln)


# --------------------------------------------------------------------------- #
# Keycloak mode
# --------------------------------------------------------------------------- #
_KEYCLOAK = _REPO / "scripts" / "keycloak" / "keycloak-setup.sh"


def _joined(path: Path) -> str:
    return re.sub(r"\\\n\s*", " ", path.read_text(encoding="utf-8"))


def test_keycloak_secrets_never_reach_argv_or_stdout():
    text = _joined(_KEYCLOAK)
    # kcadm gets the admin password and the truststore password from its
    # environment (KC_CLI_PASSWORD / KC_CLI_TRUSTSTORE_PASSWORD), never as options.
    assert "--password" not in text and "--trustpass" not in text
    assert 'KC_CLI_PASSWORD="$admin_pw" kc config credentials' in text
    assert "-storepass:env TSPASS" in text
    # The client secrets reach the JSON body through jq's env, not --arg (argv).
    for name in ("USER_SECRET", "M2M_SECRET", "ADMIN_PW"):
        assert f"env.{name}" in text
    assert not re.search(r'--arg \w+ "\$(user_secret|m2m_secret|admin_pw)"', text)
    # Every Vault token reaches curl as a header read from a pipe (curl -H @-).
    for n, line in enumerate(text.splitlines(), 1):
        if "X-Vault-Token" in line:
            assert re.search(r"""printf 'X-Vault-Token: %s\\n' "\$(1|token)" \| curl .*-H @-""",
                             line), f"keycloak-setup.sh:{n}: {line.strip()}"
    # Request bodies holding secrets live in a tmpfs run directory removed on exit.
    assert 'RUN_DIR="$(mktemp -d /run/pii-firewall-keycloak.XXXXXX)"' in text
    assert "trap cleanup EXIT" in text


def test_luks_vault_cert_source_passes_the_token_through_a_pipe():
    text = (_REPO / "scripts" / "luks" / "luks-volume.sh").read_text(encoding="utf-8")
    start = text.index("    vault-cert)")
    body = text[start:text.index("  esac\n}", start)]
    # One read through kv_key (whose curl reads the header from a pipe), one revoke.
    assert 'kv_key "$VAULT_URL" "$token" "${tls[@]}"' in body
    assert body.count("""printf 'X-Vault-Token: %s\\n' "$token" | curl""") == 1
    kv = text[text.index("kv_key() {"):text.index("\n}\n", text.index("kv_key() {"))]
    assert """printf 'X-Vault-Token: %s\\n' "$token" | curl -sS "$@" -H @-""" in kv
    assert "VAULT_TOKEN=" not in body
