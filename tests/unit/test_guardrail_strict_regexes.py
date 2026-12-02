"""The guardrail matches IP and MAC addresses with strict regexes, not the built-in types.

The built-in IP_ADDRESS / MAC_ADDRESS types also matched gene variant notation
("p.M1043I 21 c.3129G>C") and hex-like lab IDs, so a clean medical report could not be
published. The regexes in the template match only the real formats; these tests run
them with Python's ``re`` on the same strings that were measured against the guardrail.
"""
from __future__ import annotations

import re

import pytest

from deploy_test_support import load_template
from orchestrator import entity_policy as ep


def _policy():
    return load_template()["Resources"]["Guardrail"]["Properties"][
        "SensitiveInformationPolicyConfig"]


def _regex(name):
    for entry in _policy()["RegexesConfig"]:
        if entry["Name"] == name:
            return re.compile(entry["Pattern"])
    raise AssertionError(f"no regex {name}")


def test_the_builtin_ip_and_mac_types_are_not_used():
    types = {e["Type"] for e in _policy()["PiiEntitiesConfig"]}
    assert not types & {"IP_ADDRESS", "MAC_ADDRESS"}


def test_the_strict_regexes_block_and_map_to_their_layer1_types():
    entries = {e["Name"]: e for e in _policy()["RegexesConfig"]}
    for name, canonical in (("mac-address", "MAC_ADDRESS"), ("ipv4-address", "IP_ADDRESS"),
                            ("ipv6-address", "IP_ADDRESS")):
        assert entries[name]["Action"] == "BLOCK"
        assert ep.GUARDRAIL_REGEX_TO_CANONICAL[name] == canonical
    assert {"MAC_ADDRESS", "IP_ADDRESS"} <= set(ep.guardrail_blocked_types())


def test_no_pattern_uses_a_lookaround():
    for entry in _policy()["RegexesConfig"]:
        assert not re.search(r"\(\?<?[=!]", entry["Pattern"]), entry["Name"]


@pytest.mark.parametrize("name, text", [
    ("mac-address", "Modemimin MAC adresi 00:1A:2B:3C:4D:5E, bağlantı kopuyor."),
    ("mac-address", "Modem MAC\n00-1a-2b-3c-4d-5e\nFiber"),
    ("mac-address", "Switch port 3 has device 001a.2b3c.4d5e attached."),
    ("ipv4-address", "Sunucunun IP adresi 192.168.10.24, erişemiyorum."),
    ("ipv4-address", "IP Adresi\n10.0.2.74\nAğ Geçidi"),
    ("ipv6-address", "Host 2001:0db8:85a3:0000:0000:8a2e:0370:7334 is down."),
    ("ipv6-address", "Host 2001:db8:85a3::8a2e:370:7334 is down."),
])
def test_a_real_address_matches(name, text):
    assert _regex(name).search(text)


@pytest.mark.parametrize("text", [
    "PIK3CA Seq DNA-Tumor Pathogenic Variant p.M1043I 21 c.3129G>C 24",
    "ARID1A Seq DNA-Tumor Likely Pathogenic Variant p.S2096* 20 c.6287C>A 30",
    "Reference sequences: NM_006218.4, NM_004333.6, NM_000546.6 (GRCh37).",
    "Run 12:30:45 on build 4.2.1, ISO 15189:2012, CLIA 05D2047316.",
    "Sample IDs AB12-CD34-EF56 and 1A2B3C4D5E6F were sequenced.",
    "IP 256.1.1.1 is not an address.",
    "Modem MAC <PII:MAC_ADDRESS:3fa9c1e0b7d2a4f8c6e1b9d3a7f5c2e8b4d6a1f9c3e7b5d2a8f4c6e1b3d9a7f2>",
    "IP Adresi <PII:IP_ADDRESS:7f2a9c1de4b8a6f3c9e2d7b1a5f8c4e6d2b9a3f7c1e5d8b4a6f2c9e3d7b1a5f8>",
])
def test_technical_text_and_tokens_do_not_match(text):
    for name in ("mac-address", "ipv4-address", "ipv6-address"):
        assert not _regex(name).search(text), name
