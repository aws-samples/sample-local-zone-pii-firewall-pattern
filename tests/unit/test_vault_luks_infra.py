# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""HashiCorp Vault + LUKS/dm-crypt, as templated and scripted.

Covers what can be checked without a host:

* the template - Vault reachable on 8200 from the Backend SG only, the data volumes
  and their attachments, every EBS volume ``Encrypted: true``, the ``vault`` scope
  on the M2M client, no secret-shaped values in Parameters or Outputs;
* scripts/vault/vault-setup.sh - pinned version and signing-key fingerprint, the
  server config (Raft, TLS 0.0.0.0:8200, UI off), Shamir init on the host, unseal
  key in a request body, root token revoked, JWT role and policy scope;
* scripts/luks/luks-volume.sh - LUKS2 / aes-xts-plain64 / argon2id, the key always
  piped (``--key-file=-``), never formatting a device that has a signature;
* the deploy step's systemd units (the service requires its unlock unit).

The scripts are not executed here (the unit tests do not create processes);
``shellcheck`` was run on them by hand, and the live deploy exercises them.
"""
from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from deploy_test_support import (
    OUTPUTS, REPO_ROOT, FakeSession, SsmRecorder, load_deploy, load_template,
)


_VAULT_SETUP = REPO_ROOT / "scripts" / "vault" / "vault-setup.sh"
_LUKS = REPO_ROOT / "scripts" / "luks" / "luks-volume.sh"


@pytest.fixture(scope="module")
def template():
    return load_template()


@pytest.fixture(scope="module")
def resources(template):
    return template["Resources"]


@pytest.fixture(scope="module")
def vault_script():
    return _VAULT_SETUP.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def luks_script():
    return _LUKS.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Template
# --------------------------------------------------------------------------- #
def _ingress_rules(resources, group: str):
    """Every inbound rule on ``group``: inline and standalone."""
    rules = []
    props = resources[group]["Properties"]
    rules += props.get("SecurityGroupIngress", [])
    for res in resources.values():
        if res["Type"] == "AWS::EC2::SecurityGroupIngress" \
                and res["Properties"]["GroupId"] == {"Ref": group}:
            rules.append(res["Properties"])
    return rules


def test_vault_port_8200_is_open_to_the_backend_sg_only(resources):
    """Backend SG always; the Keycloak SG only in keycloak mode (its host script
    writes the client secrets and reads its LUKS key) - see test_identity_provider."""
    rules = [r for r in _ingress_rules(resources, "VaultSecurityGroup")
             if int(r["FromPort"]) <= 8200 <= int(r["ToPort"])]
    assert rules, "no ingress rule for Vault's API port"
    sources = {}
    for rule in rules:
        assert "CidrIp" not in rule and "CidrIpv6" not in rule
        sources[rule["SourceSecurityGroupId"]["Ref"]] = rule
    assert set(sources) == {"BackendSecurityGroup", "KeycloakSecurityGroup"}
    keycloak = next(n for n, r in resources.items()
                    if r["Type"] == "AWS::EC2::SecurityGroupIngress"
                    and r["Properties"].get("SourceSecurityGroupId") == {"Ref": "KeycloakSecurityGroup"}
                    and r["Properties"]["GroupId"] == {"Ref": "VaultSecurityGroup"})
    assert resources[keycloak]["Condition"] == "UseKeycloak"


def test_every_ebs_volume_is_encrypted(resources):
    seen = 0
    for name, res in resources.items():
        if res["Type"] == "AWS::EC2::Volume":
            assert res["Properties"]["Encrypted"] is True, name
            seen += 1
        for mapping in res.get("Properties", {}).get("BlockDeviceMappings", []) or []:
            if "Ebs" in mapping:
                assert mapping["Ebs"]["Encrypted"] is True, name
                seen += 1
    assert seen >= 5


def test_the_launched_vl_host_volume_is_encrypted_too():
    text = (REPO_ROOT / "scripts" / "deploy.py").read_text(encoding="utf-8")
    assert '"Encrypted": True' in text


@pytest.mark.parametrize("instance, root_size", [
    ("BackendInstance", 50), ("VaultInstance", 30), ("KeycloakInstance", 30),
])
def test_each_data_volume_is_a_block_device_of_its_instance(resources, instance, root_size):
    """The data volume is the instance's own /dev/sdf, so a replaced host
    gets a new blank one (a separate Volume + VolumeAttachment failed live)."""
    mappings = resources[instance]["Properties"]["BlockDeviceMappings"]
    assert [m["DeviceName"] for m in mappings] == ["/dev/xvda", "/dev/sdf"]
    root, data = (m["Ebs"] for m in mappings)
    assert root["VolumeSize"] == root_size
    assert data == {"VolumeSize": 20, "VolumeType": "gp3", "Encrypted": True,
                    "DeleteOnTermination": True}


def test_no_standalone_volume_or_attachment_exists(resources):
    """Forbidden outright: CloudFormation replaces an instance by creating the new
    one first, so an attachment of the same volume to the new instance fails while
    the old one still holds it ("vol-... is already attached")."""
    kinds = {r["Type"] for r in resources.values()}
    assert "AWS::EC2::VolumeAttachment" not in kinds
    assert "AWS::EC2::Volume" not in kinds


def test_the_inference_hosts_have_no_data_volume(resources):
    for name in ("PIIDetectionInstance", "NatInstance"):
        devices = [m["DeviceName"] for m in resources[name]["Properties"]["BlockDeviceMappings"]]
        assert devices == ["/dev/xvda"], name


def test_no_volume_ids_are_stack_outputs(template):
    assert not [o for o in template["Outputs"] if "DataVolume" in o]


def test_the_m2m_client_may_request_the_vault_scope(resources):
    scopes = resources["CognitoResourceServer"]["Properties"]["Scopes"]
    assert "vault" in {s["ScopeName"] for s in scopes}
    allowed = resources["CognitoM2MClient"]["Properties"]["AllowedOAuthScopes"]
    assert "pii-firewall/vault" in allowed


_SECRET_NAME = re.compile(r"secret|password|passwd|token|key", re.IGNORECASE)


def test_no_secret_shaped_values_in_parameters_or_outputs(template):
    for name, param in template["Parameters"].items():
        # "Keycloak" contains "key"; the product name is not a key.
        # No parameter is secret-shaped; a secret parameter would need NoEcho and
        # no default value.
        assert not _SECRET_NAME.search(name.replace("Keycloak", "")), name
    for name, out in template["Outputs"].items():
        assert not re.search(r"secret|password", name, re.IGNORECASE), name
        value = out["Value"]
        assert not (isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9+/=_-]{24,}", value)), name


# --------------------------------------------------------------------------- #
# scripts/vault/vault-setup.sh
# --------------------------------------------------------------------------- #
def test_vault_is_installed_pinned_from_hashicorps_signed_repo(vault_script):
    assert 'VAULT_VERSION="${VAULT_VERSION:-2.2.1}"' in vault_script
    assert 'HASHICORP_GPG_FPR="D55C0D1AC78A8D8126CB631CFC9CA96ACA026560"' in vault_script
    assert "rpm.releases.hashicorp.com/AmazonLinux" in vault_script
    assert "gpgcheck=1" in vault_script
    assert '[[ "$fpr" != "$HASHICORP_GPG_FPR" ]]' in vault_script
    assert 'dnf install -y "vault-${VAULT_VERSION}-1"' in vault_script


def test_the_deploy_pins_the_same_vault_version():
    assert load_deploy("pii_fw_deploy_vault_pin").VAULT_VERSION == "2.2.1"


def test_server_config_raft_tls_listener_and_no_ui(vault_script):
    for line in ('ui            = false', 'storage "raft" {', 'address         = "0.0.0.0:8200"',
                 'tls_cert_file   = "$TLS_DIR/vault.crt"', 'tls_min_version = "tls12"',
                 'cluster_address = "127.0.0.1:8201"'):
        assert line in vault_script
    assert "tls_disable" not in vault_script


def test_shamir_init_happens_on_the_host_into_root_only_files(vault_script):
    assert "umask 077" in vault_script
    assert 'vault operator init -key-shares=1 -key-threshold=1 -format=json > "$INIT_FILE"' \
        in vault_script
    assert 'rm -f "$INIT_FILE"' in vault_script
    assert "PRODUCTION NOTE" in vault_script and "HSM" in vault_script


def test_the_unseal_key_travels_in_a_request_body_not_argv(vault_script):
    assert 'jq -n --rawfile k "$UNSEAL_FILE"' in vault_script
    assert '--data @- "$VAULT_ADDR/v1/sys/unseal"' in vault_script
    assert "operator unseal" not in vault_script


def test_auto_unseal_runs_on_every_vault_start(vault_script):
    assert "ExecStartPost=+$SELF unseal-boot" in vault_script


def test_the_root_token_is_revoked_and_deleted(vault_script):
    assert "vault token revoke -self" in vault_script
    assert "trap revoke_root EXIT" in vault_script
    assert 'echo "ROOT_TOKEN_REVOKED"' in vault_script


def test_generate_root_is_only_unauthenticated_while_it_runs(vault_script):
    assert '[[ -f "$RUNTIME_CONF" ]] || write_runtime_conf "[]"' in vault_script
    body = vault_script.split("generate_root_token() {", 1)[1].split("\n}\n", 1)[0]
    assert body.index("write_runtime_conf '[\"generate-root\"]'") < body.index(
        'write_runtime_conf "[]"')


def test_jwt_role_pins_the_idp_client_scope_and_subnet(vault_script):
    assert 'bound_issuer="$OIDC_ISSUER"' in vault_script
    assert "jwt_supported_algs=RS256" in vault_script
    for fragment in ('bound_subject: $cid', 'client_id: $cid', 'token_use: "access"',
                     'scope: $scope', 'token_bound_cidrs: [$cidr]', 'token_ttl: "15m"',
                     'token_max_ttl: "1h"'):
        assert fragment in vault_script


def test_backend_policy_is_limited_to_its_paths(vault_script):
    policy = vault_script.split('vault policy write "$BACKEND_POLICY" - >/dev/null <<\'HCL\'', 1)[1]
    policy = policy.split("\nHCL\n", 1)[0]
    paths = re.findall(r'path "([^"]+)"', policy)
    assert paths == ["database/creds/piifw-app", "sys/leases/revoke",
                     "kv/data/pii-firewall/tokens/*", "kv/metadata/pii-firewall/tokens/*",
                     "kv/data/pii-firewall/hmac", "kv/data/pii-firewall/luks/backend"]
    assert 'capabilities = ["read"]' in policy and "sudo" not in policy


def test_keys_are_created_once_and_never_overwritten(vault_script):
    assert 'vault kv put -cas=0 "kv/$path" key=-' in vault_script
    for path, size in (("pii-firewall/hmac", 32), ("pii-firewall/luks/backend", 64),
                       ("pii-firewall/luks/vault", 64)):
        assert f"ensure_random_key {path} {size}" in vault_script


def test_the_hosts_own_unlock_approle_is_loopback_only(vault_script):
    assert "secret_id_bound_cidrs=127.0.0.1/32 token_bound_cidrs=127.0.0.1/32" in vault_script


def test_audit_device_is_enabled(vault_script):
    assert 'vault audit enable file file_path="$AUDIT_LOG" mode=0600' in vault_script


def test_raft_is_not_on_luks_and_says_why(vault_script):
    assert "Vault\n  # cannot hold the key that unlocks its own storage" in vault_script


# --------------------------------------------------------------------------- #
# The database secrets engine (configure-database)
# --------------------------------------------------------------------------- #
def _function(text: str, name: str) -> str:
    start = text.index(f"\n{name}() {{")
    return text[start:text.index("\n}\n", start)]


def test_configure_database_is_a_subcommand_with_root_handling(vault_script):
    body = _function(vault_script, "cmd_configure_database")
    assert "acquire_root" in body and body.rstrip().endswith("release_root")
    assert 'vault secrets enable -path="$DB_MOUNT" database' in body
    assert 'echo "VAULT_DB_CONFIG=kept"' in body and 'echo "VAULT_DB_CONFIG=written"' in body
    assert "configure-database) cmd_configure_database ;;" in vault_script


def test_the_app_role_has_the_required_ttls_and_runs_as_the_group_role(vault_script):
    body = _function(vault_script, "db_write_role")
    assert "default_ttl=1h max_ttl=24h" in body
    assert "IN ROLE \\\"$DB_GROUP_ROLE\\\"" in body
    assert "SET role = '$DB_GROUP_ROLE'" in body
    assert "VALID UNTIL '{{expiration}}'" in body
    assert ('revoke="SELECT pg_terminate_backend(pid) FROM pg_stat_activity '
            "WHERE usename = '{{name}}'; "
            'DROP ROLE IF EXISTS \\\"{{name}}\\\";"') in body


def test_vaults_own_connection_is_local_tls_verify_full_and_its_password_is_rotated(vault_script):
    body = _function(vault_script, "db_write_config")
    assert "@127.0.0.1:$PG_PORT/$DB_NAME?sslmode=verify-full&sslrootcert=$TLS_DIR/ca.crt" in body
    assert "password=-" in body and "printf '%s' \"$pw\" | vault write" in body
    assert 'vault write -f "$DB_MOUNT/rotate-root/$DB_CONFIG"' in body
    assert "password_authentication=scram-sha-256" in body
    assert "CREATEROLE NOSUPERUSER" in body and "WITH ADMIN OPTION" in body
    # Terminating another role's sessions needs pg_signal_backend (granted once).
    assert "GRANT pg_signal_backend TO %I" in body
    assert "WHERE NOT pg_has_role(:'admin', 'pg_signal_backend', 'MEMBER')" in body
    # The password reaches psql on stdin (a here-document), never a command line.
    assert "<<SQL" in body and "-v pw=" not in body


def test_the_backend_policy_reads_only_its_own_database_role(vault_script):
    policy = vault_script.split('vault policy write "$BACKEND_POLICY" - >/dev/null <<\'HCL\'', 1)[1]
    policy = policy.split("\nHCL\n", 1)[0]
    assert 'path "database/creds/piifw-app" {\n  capabilities = ["read"]' in policy
    assert "database/config" not in policy and "database/roles" not in policy
    assert "rotate-root" not in policy


def test_names_are_validated_before_use(vault_script):
    for name in ("DB_NAME", "DB_GROUP_ROLE", "PG_PORT"):
        assert f'die "unsafe {name}"' in vault_script, name


# --------------------------------------------------------------------------- #
# scripts/luks/luks-volume.sh
# --------------------------------------------------------------------------- #
def test_luks_format_parameters(luks_script):
    fmt = luks_script.split("cryptsetup luksFormat", 1)[1].split("\n    formatted=1", 1)[0]
    for flag in ("--type luks2", "--cipher aes-xts-plain64", "--key-size 512",
                 "--pbkdf argon2id", "--key-file=-"):
        assert flag in fmt


def test_the_key_is_always_piped_never_stored(luks_script):
    """Boot reads the key straight into cryptsetup. Deploy-time setup reads it ONCE
    into a local variable (a second read could hit a Vault blip and make a good
    volume look wrong-keyed) and only ever pipes it, measures it, or clears it."""
    uses = [ln for ln in luks_script.splitlines()
            if "fetch_key" in ln and "fetch_key()" not in ln and not ln.lstrip().startswith("#")]
    assert uses and all("fetch_key |" in ln or 'luks_key="$(fetch_key)"' in ln for ln in uses)
    joined = luks_script.replace("\\\n", " ")
    for n, line in enumerate(joined.splitlines(), 1):
        if (re.search(r"\$\{?#?luks_key\b|\bluks_key=", line)
                and not line.lstrip().startswith("#")):
            assert ('printf \'%s\' "$luks_key" |' in line or '"${#luks_key}"' in line
                    or line.strip() in ('luks_key=""', 'luks_key="$(fetch_key)" || rc=$?')
                    or line.strip().startswith("local luks_key=")), f"line {n}: {line}"
    assert all("--key-file=-" in ln for ln in luks_script.splitlines() if "--key-file" in ln)


def test_a_device_with_any_signature_is_never_formatted(luks_script):
    setup = luks_script.split("cmd_setup() {", 1)[1].split("\n}\n", 1)[0]
    assert 'cryptsetup isLuks "$DEVICE"' in setup
    assert 'blkid -p "$DEVICE"' in setup and '[[ "$brc" == 2 ]]' in setup
    # What to do is decided by luks_decide.py (its table is tested in
    # test_luks_convergence.py); luksFormat runs only in its FORMAT/REFORMAT branch.
    assert 'python3 "$DECIDE" setup "$luks" "$key_state" "$opens" "$blank"' in setup
    branch = setup[setup.index("    FORMAT | REFORMAT)"):setup.index("    *)\n")]
    assert setup.count("luksFormat") == branch.count("luksFormat") == 1
    assert setup.index("blkid -p") < setup.index("luksFormat")
    opener = luks_script.split("cmd_open() {", 1)[1].split("\n}\n", 1)[0]
    assert "luksFormat" not in opener and "mkfs" not in opener


def test_the_config_file_is_parsed_not_sourced(luks_script):
    assert "source " not in luks_script and '. "$conf"' not in luks_script


def test_open_retries_then_fails_closed(luks_script):
    opener = luks_script.split("cmd_open() {", 1)[1].split("\n}\n", 1)[0]
    assert "until open_mapper" in opener and "OPEN_TIMEOUT" in opener and "die " in opener


# --------------------------------------------------------------------------- #
# The deploy step's units
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def deploy():
    return load_deploy("pii_fw_deploy_luks")


def test_the_unlock_unit_opens_and_closes(deploy):
    unit = deploy._luks_unit()
    assert "ExecStart=/usr/local/sbin/pii-firewall-luks open %i" in unit
    assert "ExecStop=/usr/local/sbin/pii-firewall-luks close %i" in unit
    assert "Type=oneshot" in unit and "RemainAfterExit=yes" in unit


@pytest.mark.parametrize("role, unit", [("vault", "pii-firewall-luks@pgsql.service"),
                                        ("backend", "pii-firewall-luks@data.service")])
def test_the_dependent_service_requires_its_volume(deploy, role, unit):
    dropin = deploy._luks_dropin(deploy.LUKS_VOLUMES[role])
    assert f"Requires={unit}" in dropin and f"After={unit}" in dropin


def test_the_backend_temp_files_land_on_the_encrypted_volume(deploy):
    dropin = deploy._luks_dropin(deploy.LUKS_VOLUMES["backend"])
    assert "Environment=TMPDIR=/var/lib/pii-firewall/work" in dropin


def test_the_luks_step_ships_only_public_config_and_checks_the_mount(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    deploy.setup_luks_volume(FakeSession(), "i-vault", dict(OUTPUTS), "vault")
    conf = rec.puts_to("i-vault")["/etc/pii-firewall/luks/pgsql.conf"]
    assert conf.mode == "0600"
    # Read from the instance's /dev/sdf mapping, not from a stack output.
    assert "VOLUME_ID=vol-0bbbbbbbbbbbbbbb2" in conf.data.decode()
    assert "KEY_SOURCE=vault-approle" in conf.data.decode()
    run = next(r.text for r in rec.runs if "pii-firewall-luks setup" in r.text)
    assert "pii-firewall-luks status 'pgsql'" in run


def test_the_luks_step_fails_when_the_volume_is_not_mounted(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    rec.responses["pii-firewall-luks setup"] = ("Success", "LUKS_STATUS=locked name=pgsql", "")
    with pytest.raises(deploy.StepError, match="not open and mounted"):
        deploy.setup_luks_volume(FakeSession(), "i-vault", dict(OUTPUTS), "vault")


@pytest.mark.parametrize("mappings, match", [
    ([{"DeviceName": "/dev/xvda", "Ebs": {"VolumeId": "vol-0root0000000000001"}}],
     "no /dev/sdf data volume"),
    ([{"DeviceName": "/dev/sdf", "Ebs": {"VolumeId": "vol-0root0000000000001"}}],
     "no /dev/sdf data volume"),          # /dev/sdf IS the root device here
    ([{"DeviceName": "/dev/xvda", "Ebs": {"VolumeId": "vol-0same000000000001"}},
      {"DeviceName": "/dev/sdf", "Ebs": {"VolumeId": "vol-0same000000000001"}}],
     "not a separate EBS data volume"),
])
def test_the_luks_step_refuses_a_missing_or_root_device(deploy, monkeypatch, mappings, match):
    rec = SsmRecorder(deploy, monkeypatch)
    root = "/dev/sdf" if mappings[0]["DeviceName"] == "/dev/sdf" else "/dev/xvda"

    class Ec2:
        def describe_instances(self, InstanceIds):
            return {"Reservations": [{"Instances": [{
                "InstanceId": InstanceIds[0], "RootDeviceName": root,
                "BlockDeviceMappings": mappings}]}]}

    session = SimpleNamespace(client=lambda name: Ec2())
    with pytest.raises(deploy.StepError, match=match):
        deploy.setup_luks_volume(session, "i-backend", dict(OUTPUTS), "backend")
    assert rec.runs == [] and rec.puts == []


def test_the_vault_step_refuses_a_failed_check(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    rec.responses["vault-setup.sh' check"] = ("Failed", "", "unauthenticated KV read answered 200")
    with pytest.raises(deploy.StepError, match="check failed"):
        deploy.deploy_vault(FakeSession(), _args(deploy), "i-vault", "i-backend", dict(OUTPUTS))


def test_the_vault_step_passes_only_public_values(deploy, monkeypatch):
    rec = SsmRecorder(deploy, monkeypatch)
    deploy.deploy_vault(FakeSession(), _args(deploy), "i-vault", "i-backend", dict(OUTPUTS))
    configure = next(r.text for r in rec.runs if "vault-setup.sh' configure" in r.text)
    assert f"export M2M_CLIENT_ID='{OUTPUTS['CognitoM2MClientId']}'" in configure
    assert ("export OIDC_ISSUER='https://cognito-idp.eu-central-1.amazonaws.com/"
            f"{OUTPUTS['CognitoUserPoolId']}'") in configure
    assert "export VAULT_SCOPE='pii-firewall/vault'" in configure
    wire = next(r.text for r in rec.runs if "VAULT_WIRED" in r.text)
    assert "ADDR='https://10.0.2.200:8200'" in wire
    assert "CA='/etc/pii-firewall/tls/db-ca.crt'" in wire


def _args(deploy):
    from deploy_test_support import make_args

    return make_args(deploy)


# --------------------------------------------------------------------------- #
# undeploy.py closes the volumes before the stack detaches them
# --------------------------------------------------------------------------- #
def test_undeploy_closes_both_luks_volumes(monkeypatch):
    import importlib.util

    path = REPO_ROOT / "scripts" / "undeploy.py"
    spec = importlib.util.spec_from_file_location("pii_fw_undeploy_luks", path)
    undeploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(undeploy)
    monkeypatch.setattr(undeploy.time, "sleep", lambda s: None)
    sent = []

    class _Ssm:
        def send_command(self, InstanceIds, Parameters, **_):
            sent.append((InstanceIds[0], "\n".join(Parameters["commands"])))
            return {"Command": {"CommandId": f"c-{len(sent)}"}}

        def get_command_invocation(self, CommandId, InstanceId):
            return {"Status": "Success"}

    class _Session:
        def client(self, name):
            return _Ssm()

    undeploy.close_luks_volumes(_Session(), {"backend_instance_id": "i-backend",
                                             "vault_instance_id": "i-vault"})
    assert [i for i, _ in sent] == ["i-backend", "i-vault"]
    for _, text in sent:
        assert 'systemctl stop "pii-firewall-luks@$name.service"' in text
        assert "pii-firewall-luks close" in text
