# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""E2E: the services behind the Backend, checked on their hosts.

scripts/e2e.sh runs each check ON its host through SSM Run Command
(scripts/host/e2e-check.sh, files staged through the artifacts bucket and SHA-256
checked) and writes one result file per check; these tests read those results
(tests/e2e/host_checks.py).

* Listeners: ``/ocr`` on the PII-Detection host answers 401 without a token (checked
  from the Backend).
* OCR service: the runtime line (paddlepaddle 3.2.2, oneDNN on, 4 threads).
* Vault and LUKS: Vault unsealed, the Backend's token-map round trip, the LUKS volumes
  open on the Backend and the Vault host, no secret value in the env files.
* Bedrock: a call through the interface endpoint works; the same call sent to the
  public endpoint is denied (when EnforceBedrockSourceVpce is true).
"""
from __future__ import annotations

import os

import pytest

from host_checks import require_pass

pytestmark = [pytest.mark.e2e, pytest.mark.host]


class TestListeners:
    """The Backend, PII-Detection and Gemma-VL refusals are in test_e2e.py TestAuth."""

    def test_ocr_without_a_token_gets_401(self, host_result):
        fields = require_pass(host_result("backend.listeners", "listeners"))
        assert fields.get("ocr") == "401", fields


class TestOcrService:
    def test_the_runtime_is_paddle_322_with_onednn_and_four_threads(self, host_result):
        fields = require_pass(host_result("pii_detect.ocr_runtime", "ocr_runtime"))
        assert fields.get("paddle") == "3.2.2", fields
        assert fields.get("mkldnn") == "1", fields
        assert fields.get("threads") == "4", fields


class TestVaultAndLuks:
    def test_vault_is_unsealed(self, host_result):
        fields = require_pass(host_result("vault.vault_health", "vault_health"))
        assert fields.get("sealed") == "false" and fields.get("initialized") == "true", fields

    def test_the_backend_token_map_round_trip_works(self, host_result):
        require_pass(host_result("backend.vault_roundtrip", "vault_roundtrip"))

    def test_the_backend_reaches_postgresql_with_a_vault_credential(self, host_result):
        """database/creds/piifw-app from Vault, then SELECT 1 over verify-full TLS."""
        fields = require_pass(host_result("backend.db", "db"))
        assert fields.get("vault_creds") == "1" and fields.get("select1") == "1", fields

    @pytest.mark.parametrize("check_id,volume,mount", [
        ("backend.luks", "data", "/var/lib/pii-firewall"),
        ("vault.luks", "pgsql", "/var/lib/pgsql"),
    ])
    def test_the_luks_volume_is_open(self, host_result, check_id, volume, mount):
        fields = require_pass(host_result(check_id, "luks"))
        assert fields.get("volume") == volume and fields.get("state") == "open", fields
        assert fields.get("type", "").upper() == "LUKS2", fields
        assert fields.get("mounted") == mount, fields

    @pytest.mark.parametrize("check_id", ["backend.env_secrets", "pii_detect.env_secrets"])
    def test_no_secret_in_the_env_files(self, host_result, check_id):
        result = host_result(check_id, "env_secrets")
        assert result.passed, (f"secret-looking variables (names only): "
                               f"{result.fields.get('secret_names', '?')}; {result.describe()}")


class TestBedrock:
    def test_through_the_endpoint_works_and_outside_is_denied(self, host_result):
        fields = require_pass(host_result("backend.bedrock", "bedrock"))
        assert fields.get("through") == "ok", fields
        assert fields.get("private_dns") == "1", fields
        enforced = os.environ.get("E2E_ENFORCE_BEDROCK_SOURCE_VPCE", "true").lower()
        if enforced == "true":
            assert fields.get("outside") == "denied", fields
        else:
            assert fields.get("outside") in ("allowed", "denied"), fields
