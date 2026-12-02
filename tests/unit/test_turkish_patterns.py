# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Checksum-validated Turkish identifiers in Layer 1.

A plain digit-count regex would also box the reference and record numbers in a
medical document's headers and footers. These tests pin both sides: valid identifiers
in their common written forms ARE found, and the number shapes that fill a hospital
document's margins are NOT.
"""
from __future__ import annotations

import secrets

import pytest

from orchestrator import entity_policy, turkish_patterns
from orchestrator.turkish_patterns import detect, iban_valid, tckn_valid, vkn_valid



def make_tckn(first9: str) -> str:
    d = [int(c) for c in first9]
    tenth = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    return first9 + str(tenth) + str((sum(d) + tenth) % 10)


def make_vkn(first9: str) -> str:
    return next(first9 + c for c in "0123456789" if vkn_valid(first9 + c))


def make_iban(bban: str) -> str:
    """A TR IBAN with correct check digits for a 22-digit BBAN."""
    numeric = "".join(str(int(ch, 36)) for ch in bban + "TR00")
    return f"TR{98 - int(numeric) % 97:02d}{bban}"


def _types(text):
    return [(e["type"], e["text"]) for e in detect(text)]


def _random_digits(n, first="123456789"):
    return secrets.choice(first) + "".join(secrets.choice("0123456789") for _ in range(n - 1))


# --------------------------------------------------------------------------- #
# TC Kimlik
# --------------------------------------------------------------------------- #
def test_the_tckn_check_digits_follow_the_official_rule():
    assert tckn_valid("10000000146")
    assert not tckn_valid("10000000145")    # 11th digit wrong
    assert not tckn_valid("10000000156")    # 10th digit wrong
    assert not tckn_valid("01000000146")    # leading zero
    assert not tckn_valid("1000000014")     # 10 digits


def test_valid_tckns_are_found_in_text():
    for _ in range(50):
        number = make_tckn(_random_digits(9))
        assert _types(f"Hasta T.C. No: {number}, yatış.") == [("TC_KIMLIK", number)]


def test_random_eleven_digit_numbers_that_fail_the_checksum_are_not_matched():
    misses = 0
    for _ in range(500):
        number = _random_digits(11)
        if tckn_valid(number):
            continue
        misses += 1
        assert _types(f"Kayıt {number} tamam") == [], number
    assert misses > 450


@pytest.mark.parametrize("wrapper", ["INV{}", "{}X", "1.{}", "{}.5", "x/{}", "{}/2", "+{}",
                                     "{}-01", "AB-{}"])
def test_a_valid_tckn_inside_a_longer_token_is_not_matched(wrapper):
    assert _types(wrapper.format("10000000146")) == []


# --------------------------------------------------------------------------- #
# Phone
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("phone", [
    "+90 532 123 45 67", "+905321234567", "0090 532 123 4567", "0532 123 45 67",
    "0532-123-45-67", "0 532 123 45 67", "(0532) 123 45 67", "+90 (212) 555 12 34",
    "0212 555 12 34", "0312.444.55.66", "0850 222 33 44", "05321234567",
])
def test_turkish_phone_formats_are_found(phone):
    assert _types(f"Tel: {phone} (iş)") == [("PHONE", phone)]


@pytest.mark.parametrize("text", [
    "5321234567",               # no prefix
    "Hasta No 0123456789",      # 0 + 1xx is not an area code
    "0712 345 67 89",           # 7xx is not a Turkish area code
    "+1 532 123 45 67",         # another country
    "0532 123 45",              # too short
    "Tel 0532 123 45 678",      # trailing extra digit
])
def test_non_turkish_or_malformed_numbers_are_not_phones(text):
    assert [t for t, _ in _types(text) if t == "PHONE"] == []


# --------------------------------------------------------------------------- #
# IBAN
# --------------------------------------------------------------------------- #
def test_tr_ibans_are_found_spaced_or_compact_and_mod97_checked():
    iban = "TR330006100519786457841326"
    spaced = "TR33 0006 1005 1978 6457 8413 26"
    assert iban_valid(iban) and iban_valid(spaced)
    assert _types(f"IBAN: {spaced}.") == [("IBAN", spaced)]
    assert _types(f"IBAN {iban}") == [("IBAN", iban)]
    for _ in range(30):
        generated = make_iban("".join(secrets.choice("0123456789") for _ in range(22)))
        assert iban_valid(generated)
        assert _types(f"hesap {generated}") == [("IBAN", generated)]


def test_an_iban_with_one_wrong_digit_is_not_matched():
    bad = "TR330006100519786457841327"
    assert not iban_valid(bad)
    assert [t for t, _ in _types(bad)] == []


# --------------------------------------------------------------------------- #
# VKN
# --------------------------------------------------------------------------- #
def test_vkn_needs_a_valid_check_digit_and_a_nearby_keyword():
    vkn = make_vkn("123456789")
    for prefix in ("Vergi No: ", "VKN ", "V.K.N.: ", "VERGİ KİMLİK NO ", "vergi kimlik "):
        assert _types(prefix + vkn) == [("TR_TAX_ID", vkn)], prefix
    assert _types(f"Fatura no {vkn}") == []
    assert _types(f"Vergi dairesi Kadıköy {' ' * 60} kayıt {vkn}") == []
    bad = vkn[:-1] + str((int(vkn[-1]) + 1) % 10)
    assert _types(f"Vergi No: {bad}") == []


# --------------------------------------------------------------------------- #
# Medical header/footer number shapes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text", [
    "Tarih: 12.03.2024  Saat: 14:35",
    "2024-03-12T09:30:00",
    "Sayfa 1/3", "Sayfa 2 / 12", "Page 3 of 7",
    "Protokol No: 20240312001",
    "Dosya No: 2024/000123",
    "Fatura No: FTR2024000000123",
    "Barkod: 8690123456789",
    "ISO 9001:2015  ISO/IEC 27001:2013",
    "Rapor No: 1234567890",
    "ICD-10: J18.9  LOINC 2345-7",
    "Ref: 98765432109",
    "Lab örnek no 5321234567",
    "SGK sicil 1234567",
])
def test_header_and_footer_numbers_stay_unmatched(text):
    assert detect(text) == [], text


# --------------------------------------------------------------------------- #
# Turkish street addresses
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("line, address", [
    ("Adres\nAtatürk Mah. Cumhuriyet Cad. No:45/7, Beşiktaş, İstanbul\nCep Telefonu",
     "Atatürk Mah. Cumhuriyet Cad. No:45/7, Beşiktaş, İstanbul"),
    ("Adres\nBağdat Cad. No:123/4, Kadıköy, İstanbul\nAKADEMIK DURUM",
     "Bağdat Cad. No:123/4, Kadıköy, İstanbul"),
    ("Adres: Bagdat Caddesi 42, Kadikoy, Istanbul",
     "Bagdat Caddesi 42, Kadikoy, Istanbul"),
    ("Moda Mahallesi Şair Nefi Sokak No 12 Daire 3, Kadıköy",
     "Moda Mahallesi Şair Nefi Sokak No 12 Daire 3, Kadıköy"),
    ("İnönü Blv. No. 8, Çankaya", "İnönü Blv. No. 8, Çankaya"),
])
def test_turkish_street_addresses_are_found_without_their_field_label(line, address):
    found = [e for e in detect(line) if e["type"] == "ADDRESS"]
    assert [e["text"] for e in found] == [address]
    assert found[0]["raw_type"] == "TR_PATTERN:ADDRESS"
    assert found[0]["score"] == turkish_patterns.SCORE


@pytest.mark.parametrize("text", [
    "Hasta Cumhuriyet Cad. tarafına sevk edildi.",   # a street, but no building number
    "Mah. 12",                                         # a marker without a street name
    "Kronik Böbrek Hastalığı (ICD-10: N18.3)",
    "Fatura No TT-2024-0091823",
    "Genel Not Ort. (GNO) 3.64 / 4.00",
    "Sınıf 11-B",
])
def test_text_without_a_street_and_a_number_is_not_an_address(text):
    assert [e for e in detect(text) if e["type"] == "ADDRESS"] == [], text


# --------------------------------------------------------------------------- #
# Policy keys + Layer 1 wiring
# --------------------------------------------------------------------------- #
def test_every_type_is_a_canonical_policy_key():
    for etype in ("TC_KIMLIK", "PHONE", "IBAN", "TR_TAX_ID", "ADDRESS"):
        assert entity_policy.normalize_type(etype) == etype
        assert etype in entity_policy.DEFAULT_POLICIES
    sample = (f"TC 10000000146, tel +90 532 123 45 67, IBAN TR330006100519786457841326, "
              f"VKN {make_vkn('123456789')}")
    assert {e["type"] for e in detect(sample)} == {"TC_KIMLIK", "PHONE", "IBAN", "TR_TAX_ID"}
    assert all(e["score"] == turkish_patterns.SCORE for e in detect(sample))


def test_layer1_merges_a_checksum_valid_tckn_over_a_weak_gliner_span(monkeypatch):
    import orchestrator.app as app_module
    from orchestrator.layer1_rules import Layer1RuleEngine

    class _Gliner:
        configured = True

        def detect(self, text):
            pos = text.find("10000000146")
            # What GLiNER did on the live stack: a low-score span of the wrong type.
            return [{"type": "PHONE", "text": "10000000146", "start": pos,
                     "end": pos + 11, "score": 0.67}]

    monkeypatch.setattr(app_module, "detector", _Gliner())
    monkeypatch.setattr(app_module, "layer1_rules",
                        Layer1RuleEngine(lambda: {"patterns": [], "allowlist": []}))
    found = app_module._layer1_text_detect("Hasta TCKN 10000000146 yatırıldı")
    assert [(e["type"], e["text"], e["score"]) for e in found] == [
        ("TC_KIMLIK", "10000000146", turkish_patterns.SCORE)]


def test_chat_blocks_a_tckn_gliner_missed_because_tc_kimlik_defaults_to_block(monkeypatch):
    import secrets

    from fastapi.testclient import TestClient

    import orchestrator.app as app_module
    from orchestrator.layer1_rules import Layer1RuleEngine
    from orchestrator.tokenizer import PIITokenizer
    from rulesdb.client import RulesDBClient

    class _Blind:
        configured = True

        def detect(self, text):
            return []

    class _Bedrock:
        calls = 0

        def invoke(self, *a, **k):
            _Bedrock.calls += 1
            return "ok"

    monkeypatch.delenv("RULESDB_URL", raising=False)
    monkeypatch.setattr(app_module, "authenticator", None)
    monkeypatch.setattr(app_module.settings, "api_auth_token", None)
    rules = RulesDBClient()
    monkeypatch.setattr(app_module, "rulesdb", rules)
    monkeypatch.setattr(app_module, "layer1_rules", Layer1RuleEngine(rules.load_layer1_rules))
    monkeypatch.setattr(app_module, "detector", _Blind())
    monkeypatch.setattr(app_module, "bedrock", _Bedrock())
    monkeypatch.setattr(app_module, "tokenizer", PIITokenizer(secret_key=secrets.token_hex(16)))
    resp = TestClient(app_module.app).post(
        "/chat", json={"message": "TCKN 10000000146 kime ait?", "session_id": "s-tr"})
    assert resp.status_code == 200
    assert resp.json()["was_blocked"] is True
    assert resp.json()["blocked_types"] == ["TC_KIMLIK"]
    assert _Bedrock.calls == 0
