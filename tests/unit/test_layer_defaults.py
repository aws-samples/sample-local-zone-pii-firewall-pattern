# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Layer 1 defaults and the Bedrock Guardrail PII list follow one mapping.

* ``entity_policy.GUARDRAIL_PII_TO_CANONICAL`` maps each guardrail PII type to its
  Layer 1 canonical type; its keys equal the template's ``PiiEntitiesConfig``.
* A type the guardrail blocks never has a Layer 1 text default of Ignore.
* A type Layer 1 ignores by default is not matched by the guardrail.
* A default change moves only rows that still follow the old default; a row an
  admin set is never changed (in-memory and PostgreSQL code paths).
* The admin page's read-only notice shows the guardrail id, version and blocked
  types, and where the Layer 3 prompt is configured (both identity-provider modes).
"""
from __future__ import annotations

import secrets
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient

import orchestrator.app as app_module
from orchestrator import entity_policy as ep
from rulesdb import models
from rulesdb.client import RulesDBClient, _MemoryRulesBackend, _PostgresRulesBackend
from rulesdb.models import Action

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "infra" / "pii-firewall-stack.yaml"
ADMIN = secrets.token_urlsafe(16)
USER = secrets.token_urlsafe(16)
IDP_MODES = {"cognito": "cognito:groups", "keycloak": "groups"}


def _guardrail_policy() -> dict:
    class _Loader(yaml.SafeLoader):
        pass

    _Loader.add_multi_constructor("!", lambda loader, suffix, node: None)
    loader = _Loader(TEMPLATE.read_text())
    try:
        template = loader.get_single_data()
    finally:
        loader.dispose()
    return template["Resources"]["Guardrail"]["Properties"]["SensitiveInformationPolicyConfig"]


# --------------------------------------------------------------------------- #
# The mapping and the template
# --------------------------------------------------------------------------- #
def test_template_guardrail_pii_list_equals_the_mapping_keys():
    entries = _guardrail_policy()["PiiEntitiesConfig"]
    assert [e["Type"] for e in entries] == list(ep.GUARDRAIL_PII_TO_CANONICAL)
    assert ep.GUARDRAIL_PII_TYPES == tuple(ep.GUARDRAIL_PII_TO_CANONICAL)


def test_template_guardrail_regexes_equal_the_regex_mapping():
    regexes = _guardrail_policy()["RegexesConfig"]
    assert [r["Name"] for r in regexes] == list(ep.GUARDRAIL_REGEX_TO_CANONICAL)


def test_every_guardrail_entry_blocks():
    """The consistency rules assume BLOCK; an ANONYMIZE entry would need its own rule."""
    policy = _guardrail_policy()
    for entry in policy["PiiEntitiesConfig"] + policy["RegexesConfig"]:
        assert entry["Action"] == "BLOCK", entry
        for side in ("InputAction", "OutputAction"):
            assert entry.get(side, "BLOCK") == "BLOCK", entry


def test_mapping_targets_are_canonical_and_match_alias_folding():
    for guardrail_type, canonical in ep.GUARDRAIL_PII_TO_CANONICAL.items():
        assert canonical in ep.DEFAULT_POLICIES, guardrail_type
        assert ep.normalize_type(guardrail_type) == canonical, guardrail_type
    for name, canonical in ep.GUARDRAIL_REGEX_TO_CANONICAL.items():
        assert canonical in ep.DEFAULT_POLICIES, name
    for guardrail_type, extra in ep.GUARDRAIL_ALSO_MATCHES.items():
        assert guardrail_type in ep.GUARDRAIL_PII_TO_CANONICAL
        assert all(t in ep.DEFAULT_POLICIES for t in extra), extra


# --------------------------------------------------------------------------- #
# Consistency rules between Layer 1 and Layer 2
# --------------------------------------------------------------------------- #
def test_a_type_the_guardrail_blocks_is_never_ignored_by_layer1():
    for etype in ep.guardrail_blocked_types():
        default = ep.DEFAULT_POLICIES[etype]
        assert default is not None and default != ep.IGNORE, \
            f"{etype}: the guardrail blocks it, Layer 1 default is {default!r}"


def test_a_type_layer1_ignores_is_not_a_guardrail_type():
    blocked = set(ep.guardrail_blocked_types())
    ignored = {t for t, pol in ep.DEFAULT_POLICIES.items() if pol == ep.IGNORE}
    assert ignored == {"AGE", "GENDER", "COUNTRY", "URL", "ORGANIZATION"}
    assert not ignored & blocked, sorted(ignored & blocked)


def test_age_is_not_in_the_guardrail_and_stays_ignored():
    assert "AGE" not in ep.GUARDRAIL_PII_TYPES
    assert ep.DEFAULT_POLICIES["AGE"] == ep.IGNORE


def test_address_covers_city_and_state_which_are_pseudonymized():
    assert {"CITY", "STATE"} <= set(ep.GUARDRAIL_ALSO_MATCHES["ADDRESS"])
    for etype in ("CITY", "STATE"):
        assert ep.DEFAULT_POLICIES[etype] == ep.PSEUDONYMIZE


# --------------------------------------------------------------------------- #
# Default changes on an existing database
# --------------------------------------------------------------------------- #
def test_rulesdb_default_changes_match_the_taxonomy():
    """``rulesdb`` keeps its own copy of the changed defaults; the new values must be
    today's defaults and the old ones must differ."""
    for etype, old_text, old_image, new_text, new_image in models.DEFAULT_ACTION_CHANGES:
        assert new_text == app_module._POLICY_DEFAULT_DB[etype], etype
        assert new_image == ep.DEFAULT_IMAGE_ACTIONS[etype], etype
        assert (old_text, old_image) != (new_text, new_image), etype


def _memory(rows):
    backend = _MemoryRulesBackend()
    for etype, action, image, source, department in rows:
        backend.add_rule(etype, None, action, department, True, False, image, source)
    return backend


def _rows(backend):
    return {(r["entity_type"], r["department"]): (r["action"], r["image_action"], r["source"])
            for r in backend.list_rules()}


def test_memory_migration_moves_a_row_that_still_follows_the_old_default():
    backend = _memory([("CITY", "IGNORE", "IGNORE", "default", None),
                       ("STATE", "IGNORE", "IGNORE", "default", None)])
    assert backend.migrate_default_policies() == 2
    rows = _rows(backend)
    assert rows[("CITY", None)] == ("TOKENIZE", "BOX", "default")
    assert rows[("STATE", None)] == ("TOKENIZE", "BOX", "default")
    assert backend.get_cache_settings()["version"] == 1
    # A second run changes nothing and does not bump again.
    assert backend.migrate_default_policies() == 0
    assert backend.get_cache_settings()["version"] == 1


@pytest.mark.parametrize("row", [
    ("CITY", "IGNORE", "IGNORE", "admin", None),      # an admin chose Ignore
    ("CITY", "IGNORE", "IGNORE", None, None),         # saved before the source column
    ("CITY", "MASK", "BOX", "admin", None),           # an admin chose another action
    ("CITY", "IGNORE", "BLUR", "default", None),      # no longer the old default
    ("CITY", "IGNORE", "IGNORE", "default", "radiology"),  # department scope
    ("COUNTRY", "IGNORE", "IGNORE", "default", None),  # default unchanged
])
def test_memory_migration_never_overwrites_an_admin_choice(row):
    backend = _memory([row])
    before = _rows(backend)
    assert backend.migrate_default_policies() == 0
    assert _rows(backend) == before
    assert backend.get_cache_settings() is None


def test_bootstrap_runs_the_default_migration():
    backend = _memory([("CITY", "IGNORE", "IGNORE", "default", None),
                       ("STATE", "IGNORE", "IGNORE", "admin", None)])
    backend.ensure_basic_schema()
    rows = _rows(backend)
    assert rows[("CITY", None)][:2] == ("TOKENIZE", "BOX")
    assert rows[("STATE", None)][:2] == ("IGNORE", "IGNORE")


def test_client_facade_runs_and_fails_soft():
    client = RulesDBClient(backend=_memory([("CITY", "IGNORE", "IGNORE", "default", None)]))
    assert client.migrate_default_policies() == 1

    class _Broken:
        def migrate_default_policies(self):
            raise RuntimeError("db down")

    assert RulesDBClient(backend=_Broken()).migrate_default_policies() == 0


class _FakeRules:
    """Just enough of PostgreSQL for the default migration: a ``rules`` table."""

    def __init__(self, rows):
        # id -> [entity_type, action, image_action, source, department]
        self.rows = {i: list(r) for i, r in rows.items()}
        self.calls = []

    def cursor(self):
        return _FakeCursor(self)

    def commit(self):
        pass

    def rollback(self):
        pass


class _FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.rowcount = 0
        self._result = []

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def execute(self, sql, params=None):
        self.conn.calls.append((sql, params))
        self.rowcount = 0
        if sql.startswith("SELECT id, entity_type, action, image_action, source FROM rules"):
            (source,) = params
            self._result = [(i, r[0], r[1], r[2], r[3]) for i, r in self.conn.rows.items()
                            if r[4] is None and r[3] == source]
        elif sql.startswith("UPDATE rules SET action = %s, image_action = %s WHERE id = %s"):
            action, image, rule_id, source, old_action, old_image = params
            row = self.conn.rows[rule_id]
            if (row[3], row[1], row[2]) == (source, old_action, old_image):
                row[1:3] = [action, image]
                self.rowcount = 1

    def fetchall(self):
        return self._result


def _pg(conn):
    backend = _PostgresRulesBackend("postgres:///unused")

    @contextmanager
    def _connection():
        yield conn

    backend._connection = _connection
    return backend


def test_postgres_migration_moves_only_default_rows_with_bound_values():
    conn = _FakeRules({
        1: ["CITY", "IGNORE", "IGNORE", "default", None],
        2: ["STATE", "IGNORE", "IGNORE", "admin", None],
        3: ["STATE", "IGNORE", "IGNORE", None, None],
        4: ["CITY", "IGNORE", "IGNORE", "default", "radiology"],
        5: ["EMAIL", "TOKENIZE", "BOX", "default", None],
    })
    pg = _pg(conn)
    assert pg.migrate_default_policies() == 1
    assert conn.rows[1][1:3] == ["TOKENIZE", "BOX"]
    assert conn.rows[2][1:3] == ["IGNORE", "IGNORE"]
    assert conn.rows[3][1:3] == ["IGNORE", "IGNORE"]
    assert conn.rows[4][1:3] == ["IGNORE", "IGNORE"]
    assert conn.rows[5][1:3] == ["TOKENIZE", "BOX"]
    for sql, params in conn.calls:
        assert type(sql) is str
        for value in params or ():
            if isinstance(value, str):
                assert f"'{value}'" not in sql, sql
    assert any(sql.startswith("INSERT INTO cache_settings") for sql, _ in conn.calls)

    conn.calls.clear()
    assert pg.migrate_default_policies() == 0
    assert not any(sql.startswith(("UPDATE rules", "INSERT INTO cache_settings"))
                   for sql, _ in conn.calls)


def test_fresh_database_bootstrap_adds_the_source_column():
    statements = models.basic_ddl_statements()
    assert "ALTER TABLE rules ADD COLUMN IF NOT EXISTS source TEXT;" in statements
    create = next(s for s in statements if s.startswith("CREATE TABLE IF NOT EXISTS rules "))
    assert "source" in create


# --------------------------------------------------------------------------- #
# The admin API: source on save, and the Layer 2/3 notice values
# --------------------------------------------------------------------------- #
class _Auth:
    issuer = "https://idp.example.test"

    def __init__(self, groups_claim):
        self.claims = {
            ADMIN: {"sub": "admin-sub", "email": "admin@example.test",
                    groups_claim: ["pii-firewall-admins"]},
            USER: {"sub": "user-sub", "email": "user@example.test", groups_claim: []},
        }

    def authenticate(self, *, authorization, oidc_data, session_token=None):
        value = (authorization or "").removeprefix("Bearer ").strip()
        if value in self.claims:
            return self.claims[value]
        raise app_module.AuthError("unknown test credential")

    def login_url(self, state=None):
        return "https://login.example.test/"

    def can_complete_login(self):
        return False


@pytest.fixture(params=sorted(IDP_MODES))
def env(request, monkeypatch):
    groups_claim = IDP_MODES[request.param]
    for var in ("RULESDB_URL", "VECTORDB_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(app_module, "authenticator", _Auth(groups_claim))
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    monkeypatch.setattr(app_module.settings, "admin_group", "pii-firewall-admins")
    monkeypatch.setattr(app_module.settings, "groups_claim", groups_claim)
    monkeypatch.setattr(app_module.settings, "guardrail_id", "gr-example123")
    monkeypatch.setattr(app_module.settings, "guardrail_version", "DRAFT")
    rules = RulesDBClient(backend=_MemoryRulesBackend())
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "_invalidate_result_cache", lambda *a, **k: None)
    client = TestClient(app_module.app, follow_redirects=False)

    def call(method, path, token=ADMIN, **kw):
        return client.request(method, path, headers={"Authorization": f"Bearer {token}"}, **kw)

    def sources():
        return {r["entity_type"]: r.get("source") for r in rules.list_rules()}

    return SimpleNamespace(call=call, rules=rules, sources=sources)


def test_saving_the_default_actions_records_source_default(env):
    resp = env.call("PUT", "/admin/policies/CITY",
                    json={"text_action": "TOKENIZE", "image_action": "BOX", "enabled": False})
    assert resp.status_code == 200, resp.text
    assert env.sources()["CITY"] == models.RULE_SOURCE_DEFAULT


def test_saving_another_action_records_source_admin(env):
    resp = env.call("PUT", "/admin/policies/CITY",
                    json={"text_action": "IGNORE", "image_action": "BOX", "enabled": True})
    assert resp.status_code == 200, resp.text
    assert env.sources()["CITY"] == models.RULE_SOURCE_ADMIN
    # The admin's Ignore survives the default migration.
    assert env.rules.migrate_default_policies() == 0
    rows = {p["entity_type"]: p for p in env.call("GET", "/admin/policies").json()}
    assert rows["CITY"]["text_action"] == Action.IGNORE
    assert rows["CITY"]["source"] == models.RULE_SOURCE_ADMIN


def test_a_type_without_a_row_reads_the_new_default(env):
    rows = {p["entity_type"]: p for p in env.call("GET", "/admin/policies").json()}
    for etype in ("CITY", "STATE"):
        assert rows[etype]["text_action"] == Action.TOKENIZE
        assert rows[etype]["default_text_action"] == Action.TOKENIZE
        assert rows[etype]["source"] == models.RULE_SOURCE_DEFAULT
    assert rows["AGE"]["text_action"] == Action.IGNORE


def test_a_row_saved_before_the_source_column_reads_as_admin(env):
    env.rules.add_rule("STATE", action="IGNORE", image_action="IGNORE")
    rows = {p["entity_type"]: p for p in env.call("GET", "/admin/policies").json()}
    assert rows["STATE"]["source"] == models.RULE_SOURCE_ADMIN
    assert rows["STATE"]["text_action"] == Action.IGNORE


def test_policy_options_show_the_guardrail_and_the_prompt_location(env):
    resp = env.call("GET", "/admin/policy-options")
    assert resp.status_code == 200
    layers = resp.json()["other_layers"]
    l2, l3 = layers["layer2"], layers["layer3"]
    assert (l2["guardrail_id"], l2["guardrail_version"], l2["enabled"]) == \
        ("gr-example123", "DRAFT", True)
    assert l2["blocked_pii_types"] == [e["Type"] for e in _guardrail_policy()["PiiEntitiesConfig"]]
    assert l2["blocked_regexes"] == [r["Name"] for r in _guardrail_policy()["RegexesConfig"]]
    assert "AGE" not in l2["blocked_pii_types"]
    assert "infra/pii-firewall-stack.yaml" in l2["configured_in"]
    assert "Bedrock console" in l2["configured_in"]
    assert "backend/config/system_prompt.txt" in l3["configured_in"]
    assert app_module._SYSTEM_PROMPT_PATH.parts[-2:] == ("config", "system_prompt.txt")


def test_policy_options_report_layer2_off_without_a_guardrail(env, monkeypatch):
    monkeypatch.setattr(app_module.settings, "guardrail_id", None)
    l2 = env.call("GET", "/admin/policy-options").json()["other_layers"]["layer2"]
    assert l2["enabled"] is False and l2["guardrail_id"] is None


def test_policy_options_are_admin_only(env):
    assert env.call("GET", "/admin/policy-options", token=USER).status_code == 403
