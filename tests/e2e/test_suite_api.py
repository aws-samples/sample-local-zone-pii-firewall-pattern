# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""E2E: the user-facing API of a deployed stack, through its public entry point.

Covers health and authorization, Layer 1 on a Turkish chat message (per the stored
policies), Name = Mask and Name = Block, a chat naming a city (pseudonymised, not
blocked), a patient summary that keeps the name, date of birth and patient ID tokens,
session history (badges, notices, blocked
turns not replayed), the alert settings defaults, the Step 8 response cache and the
review queue item a Layer 2 block creates.

Every PII value is synthetic (tests/e2e/e2e_support.py) and failure messages show
fingerprints and counts only. Policy changes are restored after each test.
"""
from __future__ import annotations

import random
import secrets

import pytest

from e2e_support import EMAIL, NAME, PHONE, covered, fp, tc_kimlik, tr_iban

pytestmark = [pytest.mark.e2e]

_RNG = random.Random()
TCKN = tc_kimlik(_RNG)
IBAN = tr_iban(_RNG)


def _text_actions(policies) -> dict:
    return {etype: (row.get("text_action") or "").upper()
            for etype, row in policies.current().items()}


def _assert_values_covered(message: str, payload: dict, values: dict) -> dict:
    """Every planted value lies under a detected span; returns type -> actions."""
    seen = {}
    for label, value in values.items():
        spans = covered(message, value, payload.get("pii_detected") or [])
        assert spans, f"{label} ({fp(value)}) was not detected"
        seen[label] = {str(s.get("action", "")).lower() for s in spans}
    return seen


def _review_items(api, session_id: str) -> list:
    items = api.get("/admin/review-queue", params={"status": "pending"}).json()["items"]
    return [i for i in items if i.get("session_id") == session_id]


def _dismiss(api, items: list) -> None:
    """Leave the queue as it was: the suite's own items are dismissed."""
    for item in items:
        api.post(f"/admin/review-queue/{item['id']}/dismiss")


# Harmless words for a per-run nonce in chat text.
# Plural common nouns: unlike single words such as "erik" (also the given name Erik),
# no combination of these reads as a person's name, so the guardrail's NAME filter
# does not act on the nonce.
_NONCE_WORDS = ("elmalar", "armutlar", "kirazlar", "erikler", "incirler", "narlar",
                "ayvalar", "dutlar", "masalar", "kalemler", "defterler", "bardaklar")


# =========================================================================== #
# Health and authorization
# =========================================================================== #
@pytest.mark.auth
class TestHealthAndAuth:
    def test_health_answers_200_without_a_credential(self, anonymous_api):
        resp = anonymous_api.get("/health")
        assert resp.status_code == 200 and resp.json().get("status") == "ok"

    def test_chat_without_a_credential_is_refused(self, anonymous_api):
        resp = anonymous_api.post("/chat", json={"message": "hello", "session_id": "e2e"})
        assert resp.status_code in (302, 401, 403), f"/chat answered {resp.status_code}"

    def test_the_test_user_is_an_admin(self, api):
        assert api.get("/admin/policies").status_code == 200

    def test_a_non_admin_user_gets_403_on_the_admin_api(self, non_admin_api):
        assert non_admin_api.get("/health").status_code == 200
        assert non_admin_api.get("/admin/policies").status_code == 403
        assert non_admin_api.get("/admin/cache").status_code == 403


# =========================================================================== #
# Layer 1 on a Turkish chat message
# =========================================================================== #
@pytest.mark.pipeline
class TestLayer1Chat:
    def test_turkish_message_follows_the_configured_policies(self, api, policies):
        actions = _text_actions(policies)
        message = (f"Merhaba, ben {NAME}. TC Kimlik No: {TCKN}, telefon {PHONE}, "
                   f"IBAN {IBAN}, e-posta {EMAIL}. Randevumu teyit eder misiniz?")
        planted = {"NAME": NAME, "TC_KIMLIK": TCKN, "PHONE": PHONE, "IBAN": IBAN,
                   "EMAIL": EMAIL}
        payload = api.chat(api.new_session(), message)
        seen = _assert_values_covered(message, payload, planted)
        blocking = {t for t in planted if actions.get(t) == "BLOCK"}
        if blocking:
            assert payload["was_blocked"] is True
            assert payload["blocked_layer"] == "L1"
            assert blocking <= set(payload.get("blocked_types") or []), \
                f"blocked_types {payload.get('blocked_types')} lack {sorted(blocking)}"
            assert payload.get("blocked_reason")
        else:
            assert payload["was_blocked"] is False
        for label, acts in seen.items():
            assert acts & {"tokenize", "mask", "block"}, \
                f"{label} left the zone unchanged (actions {sorted(acts)})"
        for value in planted.values():
            assert value not in (payload.get("response") or ""), \
                f"a raw value ({fp(value)}) is in the reply"

    def test_tokenized_values_are_rehydrated_and_never_sent_raw(self, api, policies):
        for etype in ("NAME", "PHONE", "EMAIL"):
            policies.set(etype, "TOKENIZE")
        message = (f"Müşterimiz {NAME} ({PHONE}, {EMAIL}) için kısa bir karşılama "
                   "mesajı yazar mısın? Adını aynen kullan.")
        planted = {"NAME": NAME, "PHONE": PHONE, "EMAIL": EMAIL}
        payload = api.chat(api.new_session(), message)
        assert payload["was_blocked"] is False, \
            f"blocked at {payload.get('blocked_layer')}: {payload.get('blocked_reason')}"
        seen = _assert_values_covered(message, payload, planted)
        for label, acts in seen.items():
            assert "tokenize" in acts, f"{label} was not tokenized ({sorted(acts)})"
        assert payload["tokenized_count"] >= len(planted)
        # The owner's view of the turn is re-hydrated from Vault ...
        for label, value in planted.items():
            assert value in payload["processed_input"], \
                f"{label} ({fp(value)}) was not re-hydrated in processed_input"
        # ... and no token is left unresolved in the reply.
        assert "<PII:" not in payload["response"]

    def test_name_mask_gives_five_asterisks(self, api, policies):
        policies.set("NAME", "MASK")
        message = f"Hastamız {NAME} bugün kontrole geldi, ona iyi dileklerimi ilet."
        payload = api.chat(api.new_session(), message)
        assert payload["was_blocked"] is False
        (acts,) = _assert_values_covered(message, payload, {"NAME": NAME}).values()
        assert acts == {"mask"}, f"NAME actions {sorted(acts)}"
        assert "*****" in payload["processed_input"]
        assert NAME not in payload["processed_input"]
        assert payload["masked_count"] >= 1

    def test_name_block_gives_a_blocked_turn_with_layer_and_reason(self, api, policies):
        policies.set("NAME", "BLOCK")
        message = f"Hastamız {NAME} bugün kontrole geldi."
        payload = api.chat(api.new_session(), message)
        assert payload["was_blocked"] is True
        assert payload["blocked_layer"] == "L1"
        assert "NAME" in (payload.get("blocked_types") or [])
        assert "NAME" in (payload.get("blocked_reason") or "")
        assert NAME not in payload["response"]

    def test_a_chat_naming_a_city_is_not_blocked_and_the_city_is_pseudonymised(
            self, api, policies):
        """CITY defaults to Pseudonymize, so Bedrock and the guardrail's ADDRESS type see
        a token, not the city. The model is asked to repeat the token only, so its reply
        names no place either, and the city comes back re-hydrated."""
        city = "Ankara"
        row = policies.current()["CITY"]
        assert row["default_text_action"] == "TOKENIZE", row["default_text_action"]
        if (row.get("text_action") or "").upper() != "TOKENIZE":
            policies.set("CITY", "TOKENIZE")     # an admin row; restored afterwards
        message = (f"Şu şehir adını aynen tekrar et, başka hiçbir şey yazma: {city}")
        payload = api.chat(api.new_session(), message)
        assert payload["was_blocked"] is False, \
            f"blocked at {payload.get('blocked_layer')}: {payload.get('blocked_reason')}"
        spans = covered(message, city, payload.get("pii_detected") or [])
        assert spans, "the city was not detected"
        acts = {str(s.get("action", "")).lower() for s in spans}
        assert acts == {"tokenize"}, f"city actions {sorted(acts)}"
        assert payload["tokenized_count"] >= 1
        assert city in payload["processed_input"], "the city was not re-hydrated"
        assert (payload.get("response") or "").strip()
        assert "<PII:" not in payload["response"]
        assert city in payload["response"], "the token in the reply was not re-hydrated"


    def test_a_patient_summary_keeps_the_name_birth_date_and_patient_id_tokens(
            self, api, policies):
        """The model reads each token's TYPE from the prompt's type table and refers to
        it; it never sees a value. The three values are tokenized before the call, the
        guardrail finds nothing raw (no block, no review item), and every value comes
        back in the reply: a token the model changed, guessed or dropped could not be
        re-hydrated, so the reply holding each real value and no ``<PII:`` left shows
        the three tokens were kept verbatim."""
        for etype in ("NAME", "DATE_OF_BIRTH", "PATIENT_ID"):
            policies.set(etype, "TOKENIZE")
        dob, patient_id = "14.02.1987", f"HN-{_RNG.randint(10000, 99999)}"
        message = (f"Hasta: {NAME}\nDoğum Tarihi: {dob}\nHasta No: {patient_id}\n"
                   "Bu hasta için tek satırlık bir özet yaz; adı, doğum tarihini ve "
                   "hasta numarasını aynen kullan.")
        planted = {"NAME": NAME, "DATE_OF_BIRTH": dob, "PATIENT_ID": patient_id}
        session_id = api.new_session()
        payload = api.chat(session_id, message)
        assert payload["was_blocked"] is False, \
            f"blocked at {payload.get('blocked_layer')}: {payload.get('blocked_reason')}"
        for label, value in planted.items():
            spans = covered(message, value, payload.get("pii_detected") or [])
            assert spans, f"{label} ({fp(value)}) was not detected"
            assert {str(s.get("type")) for s in spans} == {label}, \
                f"{label} detected as {sorted({str(s.get('type')) for s in spans})}"
            assert {str(s.get("action", "")).lower() for s in spans} == {"tokenize"}, \
                f"{label} was not tokenized"
        assert payload["tokenized_count"] >= len(planted)
        assert not _review_items(api, session_id), "the guardrail found a raw value"
        reply = payload.get("response") or ""
        assert "<PII:" not in reply, "a token in the reply was not re-hydrated"
        for label, value in planted.items():
            assert value in reply, f"the reply does not refer to the {label} ({fp(value)})"
            assert value in payload["processed_input"], f"{label} was not re-hydrated"
        assert len([line for line in reply.strip().splitlines() if line.strip()]) <= 3, \
            "the summary is not short"


# =========================================================================== #
# History
# =========================================================================== #
@pytest.mark.history
class TestHistory:
    def test_reload_returns_badges_and_notices_and_skips_blocked_turns(self, api, policies):
        policies.set("NAME", "TOKENIZE")
        policies.set("TC_KIMLIK", "BLOCK")
        session_id = api.new_session()
        first = api.chat(session_id, f"Hastamız {NAME} için randevu oluşturur musun?")
        assert first["was_blocked"] is False
        blocked = api.chat(session_id, f"TC Kimlik No {TCKN} olan kaydı da ekle.")
        assert blocked["was_blocked"] is True and blocked["blocked_layer"] == "L1"
        # A Layer 2 block records how many stored turns were replayed to Bedrock.
        # Turn 1 and its reply are replayed (2); the blocked turn and its notice are not.
        policies.set("EMAIL", "IGNORE")
        third = api.chat(session_id, f"Bana {EMAIL} adresinden de yazabilirsin.")
        assert third["was_blocked"] is True and third["blocked_layer"] == "L2", \
            f"expected a Layer 2 block, got {third.get('blocked_layer')}"
        rows = api.get("/admin/audit", params={"layer": 2, "page_size": 100}).json()["rows"]
        reasons = [r.get("reason") or "" for r in rows if r.get("request_id") == session_id]
        assert reasons, "no Layer 2 audit row for this session"
        assert any("history turns replayed=2" in r for r in reasons), \
            f"replayed counts: {[r.rsplit('replayed=', 1)[-1] for r in reasons]}"

        resp = api.get(f"/sessions/{session_id}/messages")
        assert resp.status_code == 200
        messages = resp.json()["messages"]
        users = [m for m in messages if m["role"] == "user"]
        assert len(users) == 3
        assert users[0]["was_blocked"] is False and users[0]["tokenized_count"] >= 1
        assert NAME in users[0]["content"], "the reloaded turn was not re-hydrated"
        assert users[1]["was_blocked"] is True
        assert users[1]["blocked_layer"] == "L1"
        assert users[1]["blocked_reason"]
        assert "TC_KIMLIK" in users[1]["blocked_types"]
        assert users[2]["was_blocked"] is True and users[2]["blocked_layer"] == "L2"
        assert users[2]["blocked_reason"]
        # Each blocked turn is followed by its stored notice.
        notices = [m for m in messages if m["role"] == "assistant"]
        assert len(notices) == 3
        _dismiss(api, _review_items(api, session_id))


# =========================================================================== #
# Admin settings, cache, review queue
# =========================================================================== #
@pytest.mark.admin
class TestAdmin:
    def test_alert_settings_default_to_off_and_empty(self, api):
        resp = api.get("/admin/alert-settings")
        assert resp.status_code == 200
        body = resp.json()
        assert body["email_enabled"] is False
        assert body["recipients"] == []

    def test_a_second_identical_turn_in_a_new_chat_is_a_cache_hit(self, api):
        status = api.get("/admin/cache").json()
        assert status.get("available"), f"cache unavailable: {status.get('reason')}"
        if not status.get("enabled"):
            assert api.put("/admin/cache", json={"enabled": True}).status_code == 200
        try:
            # No personal data, no place names and no code-like strings (a random hex
            # nonce can read as a credential to the guardrail), so neither layer acts.
            nonce = " ".join(secrets.choice(_NONCE_WORDS) for _ in range(3))
            message = (f"Kısa bir soru ({nonce}): Bir yılda kaç ay vardır? "
                       "Tek cümleyle cevapla.")
            first, second = api.new_session(), api.new_session()
            for session_id in (first, second):
                reply = api.chat(session_id, message)
                assert reply["was_blocked"] is False, (
                    f"the cache probe was blocked at {reply.get('blocked_layer')} "
                    f"({reply.get('blocked_types')}); nonce {nonce!r}")
            rows = api.get("/admin/audit", params={"action": "CACHE_HIT",
                                                   "page_size": 100}).json()["rows"]
            assert any(r.get("request_id") == second for r in rows), \
                "no CACHE_HIT audit row for the second chat"
        finally:
            if not status.get("enabled"):
                api.put("/admin/cache", json={"enabled": False})

    def test_a_layer2_block_creates_a_review_item_with_type_and_side(self, api, policies):
        # Layer 1 lets the e-mail address through, so the guardrail sees it on INPUT.
        policies.set("EMAIL", "IGNORE")
        session_id = api.new_session()
        payload = api.chat(session_id, f"Bana {EMAIL} adresinden ulaşabilirsiniz.")
        assert payload["was_blocked"] is True
        assert payload["blocked_layer"] == "L2", f"blocked at {payload.get('blocked_layer')}"
        mine = _review_items(api, session_id)
        assert mine, "the Layer 2 block left no review item"
        assert any(i.get("entity_type") == "EMAIL" and i.get("source") == "INPUT"
                   and str(i.get("layer")) in ("L2", "2") for i in mine), \
            f"items: {[(i.get('entity_type'), i.get('source'), i.get('layer')) for i in mine]}"
        _dismiss(api, mine)
