# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Every deploy converges, including after a host is REPLACED.

A new AL2023 AMI makes a stack update replace the Backend, PII-Detection, Vault, NAT
and Keycloak hosts. The data volumes survive (their attachments move to the new
instances) but a replaced Vault host comes up uninitialised, so it gets new LUKS
keys, and every volume it keyed before no longer opens with the key in Vault.

The decision table of ``luks-volume.sh setup`` is ``scripts/luks/luks_decide.py``;
it is tested here case by case (the unit tests run no shell). The scenarios are
checked for each host's volume, plus the deploy-side reaction and the scripts'
wiring.
"""
from __future__ import annotations

import importlib.util
import json
import secrets
from types import SimpleNamespace

import pytest

from deploy_test_support import (
    KEYCLOAK_OUTPUTS, OUTPUTS, REPO_ROOT, FakeSession, SsmRecorder, load_deploy,
)

_LUKS_DIR = REPO_ROOT / "scripts" / "luks"
_LUKS_SH = (_LUKS_DIR / "luks-volume.sh").read_text(encoding="utf-8")
_KC_SH = (REPO_ROOT / "scripts" / "keycloak" / "keycloak-setup.sh").read_text(encoding="utf-8")
_VAULT_SH = (REPO_ROOT / "scripts" / "vault" / "vault-setup.sh").read_text(encoding="utf-8")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


luks_decide = _load("pii_fw_luks_decide", _LUKS_DIR / "luks_decide.py")
OPEN, FORMAT, REFORMAT, REFUSE = (luks_decide.OPEN, luks_decide.FORMAT,
                                  luks_decide.REFORMAT, luks_decide.REFUSE)


# --------------------------------------------------------------------------- #
# A fake volume + Vault, driven through the real decision table
# --------------------------------------------------------------------------- #
class Volume:
    """A data volume: no signature, a foreign file system, or a LUKS header keyed
    by one specific key."""

    def __init__(self, header_key=None, foreign=False):
        self.header_key = header_key
        self.foreign = foreign
        self.data = "previous data" if header_key or foreign else None
        self.formats = 0

    def setup(self, vault: "Vault", mode="setup"):
        """One luks-volume.sh run: gather the facts like the script, decide, act."""
        key_state, key = vault.read()
        luks = self.header_key is not None
        opens = (key_state == "ok" and key == self.header_key) if luks else None
        blank = None if luks else not self.foreign
        decision = luks_decide.decide(mode, luks, key_state, opens, blank)
        if decision.action in (FORMAT, REFORMAT):
            self.header_key, self.data, self.formats = key, None, self.formats + 1
        return decision


class Vault:
    """The Vault host as seen by a volume: a key at the path, no key, or down."""

    def __init__(self):
        self.key = secrets.token_urlsafe(66)
        self.up = True

    def read(self):
        if not self.up:
            return "unavailable", None
        if self.key is None:
            return "missing", None
        return "ok", self.key

    def replace_host(self):
        """A replaced Vault host: fresh init, and configure creates NEW keys."""
        self.key = secrets.token_urlsafe(66)


HOSTS = ["backend", "vault", "keycloak"]


@pytest.mark.parametrize("host", HOSTS)
def test_first_deploy_formats_a_blank_volume(host):
    vault, vol = Vault(), Volume()
    assert vol.setup(vault).action == FORMAT and vol.formats == 1


@pytest.mark.parametrize("host", HOSTS)
def test_vault_replaced_the_old_key_is_gone_so_the_volume_is_reformatted(host):
    """'key missing' from the volume's point of view: the key that formatted it no
    longer exists anywhere; the path now holds the new Vault's key."""
    vault = Vault()
    vol = Volume(header_key=vault.key)
    vault.replace_host()
    decision = vol.setup(vault)
    assert decision.action == REFORMAT and "no longer exists" in decision.reason
    assert vol.formats == 1 and vol.data is None and vol.header_key == vault.key


@pytest.mark.parametrize("host", HOSTS)
def test_a_wrong_key_reformats(host):
    vault = Vault()
    vol = Volume(header_key=secrets.token_urlsafe(66))
    assert vol.setup(vault).action == REFORMAT and vol.header_key == vault.key


@pytest.mark.parametrize("host", HOSTS)
def test_the_right_key_opens_and_never_reformats(host):
    vault = Vault()
    vol = Volume(header_key=vault.key)
    assert vol.setup(vault).action == OPEN
    assert vol.formats == 0 and vol.data == "previous data"


@pytest.mark.parametrize("host", HOSTS)
def test_a_second_identical_run_is_a_no_op(host):
    vault, vol = Vault(), Volume()
    vol.setup(vault)
    vol.data = "written after the first deploy"
    for _ in range(2):
        assert vol.setup(vault).action == OPEN
    assert vol.formats == 1 and vol.data == "written after the first deploy"


@pytest.mark.parametrize("host", HOSTS)
def test_vault_down_never_touches_a_volume(host):
    vault = Vault()
    vol = Volume(header_key=vault.key)
    vault.up = False
    assert vol.setup(vault).action == REFUSE and vol.formats == 0


@pytest.mark.parametrize("host", HOSTS)
def test_no_key_at_the_path_refuses_rather_than_formats(host):
    """Hosts may only READ their key; step 6b creates it. An empty path is an invalid
    deploy order, not a reason to format."""
    vault = Vault()
    vault.key = None
    for vol in (Volume(), Volume(header_key=secrets.token_urlsafe(66))):
        assert vol.setup(vault).action == REFUSE and vol.formats == 0


def test_a_foreign_file_system_is_never_formatted():
    assert Volume(foreign=True).setup(Vault()).action == REFUSE


@pytest.mark.parametrize("luks, opens, blank", [(True, False, None), (False, None, True)])
def test_boot_never_formats(luks, opens, blank):
    assert luks_decide.decide("open", luks, "ok", opens, blank).action == REFUSE


def test_the_cli_prints_one_action_and_one_reason(capsys):
    assert luks_decide.main(["setup", "yes", "ok", "no", "na"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "ACTION=REFORMAT" and out[1].startswith("REASON=")
    assert luks_decide.main(["setup", "maybe", "ok", "no", "na"]) == 2


def test_the_decider_runs_on_the_hosts_system_python():
    """AL2023's /usr/bin/python3 is 3.9: no 3.10+ syntax may run at import time."""
    src = (_LUKS_DIR / "luks_decide.py").read_text(encoding="utf-8")
    assert "from __future__ import annotations" in src
    assert "match " not in src


# --------------------------------------------------------------------------- #
# The shell wiring
# --------------------------------------------------------------------------- #
def test_setup_gathers_the_facts_and_follows_the_decision():
    setup = _LUKS_SH.split("cmd_setup() {", 1)[1].split("\n}\n", 1)[0]
    assert 'luks_key="$(fetch_key)" || rc=$?' in setup             # fetched ONCE
    assert setup.count("fetch_key") == 1
    assert '[[ "$rc" == 3 ]]' in setup and "key_state=missing" in setup
    assert "--test-passphrase" in setup
    assert "release_device" in setup.split("REFORMAT ]]; then", 1)[1]
    assert "[luks][WARN] volume %s" in setup and "old data is DISCARDED" in setup
    assert "LUKS_REFORMATTED name=$NAME" in setup
    # A REFUSE (and anything unexpected) dies without touching the device.
    assert '*)\n      die "not touching $NAME' in setup


def test_missing_and_unavailable_keys_are_distinguished():
    kv = _LUKS_SH[_LUKS_SH.index("kv_key() {"):_LUKS_SH.index("\n}\n", _LUKS_SH.index("kv_key() {"))]
    assert "404) return 3 ;;" in kv and "*) return 1 ;;" in kv
    helper = (_LUKS_DIR / "luks_key.py").read_text(encoding="utf-8")
    assert "if resp.status == 404:" in helper and "return 3" in helper


def test_luks_key_helper_exits_3_when_vault_has_no_key(tmp_path, monkeypatch, capsys):
    helper = _load("pii_fw_luks_key_404", _LUKS_DIR / "luks_key.py")
    env = tmp_path / "env"
    env.write_text("COGNITO_USER_POOL_ID=eu-central-1_P\nCOGNITO_M2M_CLIENT_ID=m\n"
                   "COGNITO_DOMAIN=d.example\nVAULT_ADDR=https://10.0.2.200:8200\n")
    jwt_value, vault_token = "eyJ" + secrets.token_urlsafe(8), "hvs." + secrets.token_urlsafe(8)

    class Pool:
        def request(self, method, url, **kwargs):
            if url.endswith("/oauth2/token"):
                body, status = {"access_token": jwt_value}, 200
            elif url.endswith("/v1/auth/jwt/login"):
                body, status = {"auth": {"client_token": vault_token}}, 200
            elif "/kv/data/" in url:
                body, status = {"errors": []}, 404
            else:
                body, status = {}, 204
            return SimpleNamespace(status=status, data=json.dumps(body).encode())

    monkeypatch.setattr(helper, "_pool", lambda ca: Pool())
    monkeypatch.setattr(helper, "m2m_secret", lambda env: secrets.token_urlsafe(8))
    assert helper.main(["--env-file", str(env), "pii-firewall/luks/backend"]) == 3
    assert capsys.readouterr().out == ""


def test_vault_initialises_only_when_it_is_not_initialised():
    init = _VAULT_SH[_VAULT_SH.index("cmd_init() {"):_VAULT_SH.index("cmd_unseal_boot() {")]
    assert "if ! initialized; then" in init and 'echo "VAULT_INIT=existing"' in init
    # Keys are create-only, so a second run keeps them and the volumes still open.
    assert "vault kv metadata get" in _VAULT_SH and "KEY_KEPT" in _VAULT_SH


def test_a_new_keycloak_host_recreates_a_reattached_database():
    install = _KC_SH[_KC_SH.index("cmd_install() {"):_KC_SH.index("# db (PostgreSQL")]
    assert 'touch "$FRESH_MARKER"' in install
    # The marker is set only where a NEW admin password was generated.
    gen = install[install.index("KC_BOOTSTRAP_ADMIN_PASSWORD=[0-9a-f]{48}"):]
    assert gen.index("openssl rand -hex 24") < gen.index('touch "$FRESH_MARKER"') \
        < gen.index("fi")
    db = _KC_SH[_KC_SH.index("cmd_db() {"):_KC_SH.index("# start\n")]
    assert '[[ -f "$FRESH_MARKER" ]]' in db and "DROP DATABASE keycloak WITH (FORCE)" in db
    assert db.index("DROP DATABASE") < db.index("CREATE DATABASE keycloak")
    assert 'rm -f "$FRESH_MARKER"' in db and "KEYCLOAK_DB_RECREATED" in db


# --------------------------------------------------------------------------- #
# deploy.py: every host gets the decider; a reformat is reported
# --------------------------------------------------------------------------- #
_STATUS = {
    "vault": ("pgsql", "/var/lib/pgsql", OUTPUTS, "i-vault"),
    "backend": ("data", "/var/lib/pii-firewall", OUTPUTS, "i-backend"),
    "keycloak": ("pgsql", "/var/lib/pgsql", KEYCLOAK_OUTPUTS, "i-keycloak"),
}


@pytest.fixture
def deploy():
    return load_deploy("pii_fw_deploy_luks_convergence")


@pytest.mark.parametrize("role", sorted(_STATUS))
@pytest.mark.parametrize("marker, warned", [("LUKS_REFORMATTED name=x", True),
                                            ("LUKS_EXISTING device=/dev/nvme1n1", False)])
def test_setup_reports_a_reformat_and_stays_quiet_on_a_no_op(deploy, monkeypatch, capsys,
                                                             role, marker, warned):
    name, mount, outputs, instance = _STATUS[role]
    rec = SsmRecorder(deploy, monkeypatch)
    rec.responses["pii-firewall-luks setup"] = (
        "Success", "\n".join([marker,
                              f"LUKS_STATUS=open name={name} type=LUKS2 cipher=x mounted={mount}",
                              f"FS=xfs /dev/mapper/piifw-{name}"]), "")
    deploy.setup_luks_volume(FakeSession(), instance, dict(outputs), role,
                             extra_conf={"VAULT_URL": "https://10.0.2.200:8200"}
                             if role == "keycloak" else None)
    assert deploy.LUKS_DECIDE_REMOTE in rec.puts_to(instance)
    err = capsys.readouterr().err
    assert ("OLD DATA IS DISCARDED" in err) is warned
    assert (f"luks_{role}_reformatted_at" in deploy.state) is warned
