# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for orchestrator.masker.mask_entity (one-way PII masking)."""
from __future__ import annotations

import pytest

from orchestrator.masker import mask_entity


# --------------------------------------------------------------------------
# Names / free text -> keep each word's first letter
# --------------------------------------------------------------------------
def test_full_name_is_a_fixed_five_asterisks():
    # No initial and no length survive, so a reply like "Your name is *****."
    # no longer reads as a NAME to Bedrock Guardrails.
    assert mask_entity("Ali Yılmaz", "NAME") == "*****"


def test_name_single_word_is_a_fixed_mask():
    assert mask_entity("Ali", "NAME") == "*****"


@pytest.mark.parametrize("etype", ["NAME", "FIRST_NAME", "MIDDLE_NAME", "LAST_NAME",
                                   "PERSON", "first name", "surname", "given_name"])
@pytest.mark.parametrize("value", ["O", "Orkun", "Öztürk", "Ayşe-Nur Yılmaz Kaya"])
def test_every_name_type_masks_to_five_asterisks_regardless_of_length(etype, value):
    out = mask_entity(value, etype)
    assert out == "*****"
    assert value[0] not in out


def test_other_partial_formats_are_unchanged():
    assert mask_entity("+90 532 111 2233", "PHONE") == "+90 *** *** ****"
    assert mask_entity("ali@example.com", "EMAIL") == "a**@example.com"
    assert mask_entity("Bağdat Caddesi", "ADDRESS") == "B***** C******"


def test_unknown_type_falls_back_to_word_initial():
    assert mask_entity("Red Tesla", "SOMETHING_NEW") == "R** T****"


# --------------------------------------------------------------------------
# Phones -> keep the +CC country code, mask the subscriber digits
# --------------------------------------------------------------------------
def test_tr_phone_keeps_country_code():
    assert mask_entity("+90 532 111 2233", "TR_PHONE") == "+90 *** *** ****"


def test_national_phone_without_plus_is_fully_masked():
    # No leading '+' -> the country code (the only safe-to-show part) is absent.
    assert mask_entity("0532 111 2233", "PHONE") == "**** *** ****"


# --------------------------------------------------------------------------
# Structured identifiers -> no digit survives; letters at the ends may
# --------------------------------------------------------------------------
def test_tc_kimlik_keeps_no_digit():
    assert mask_entity("12345678901", "TC_KIMLIK") == "***********"


def test_iban_keeps_the_country_letters_and_spacing_only():
    iban = "TR330006100519786457841326"  # TR + 24 digits = 26 chars
    masked = mask_entity(iban, "INTERNATIONAL_BANK_ACCOUNT_NUMBER")
    assert masked == "TR" + "*" * 24
    assert mask_entity("TR33 0006 1005 1978 6457 8413 26", "IBAN") == \
        "TR** **** **** **** **** **** **"


@pytest.mark.parametrize("etype, value", [
    ("TC_KIMLIK", "45678901280"), ("TR_TAX_ID", "8760543219"),
    ("CREDIT_CARD", "4508 3412 7856 9012"), ("IBAN", "TR33 0006 1005 1978 6457 8413 26"),
    ("PASSPORT_NUMBER", "U12345678"), ("LICENSE_PLATE", "34 ABC 123"),
    ("IP_ADDRESS", "192.168.1.10"), ("MAC_ADDRESS", "AA:BB:CC:DD:EE:FF"),
    ("CREDIT_CARD_CVV", "123"), ("CREDIT_CARD_EXPIRY", "05/27"), ("DRIVER_ID", "B1234567"),
])
def test_no_digit_of_an_identifier_survives_the_mask(etype, value):
    masked = mask_entity(value, etype)
    assert not any(ch.isdigit() for ch in masked), masked
    assert len(masked) == len(value)


def test_ip_and_mac_addresses_keep_only_their_separators():
    assert mask_entity("AA:BB:CC:DD:EE:FF", "MAC_ADDRESS") == "**:**:**:**:**:**"
    assert mask_entity("192.168.1.10", "IP_ADDRESS") == "***.***.*.**"


def test_letters_at_the_ends_of_a_code_still_show():
    assert mask_entity("TGBATRISXXX", "SWIFT_CODE") == "TGB*****XXX"


def test_short_identifier_keeps_at_most_a_leading_letter():
    # Fewer than 8 alphanumerics -> keeping both ends would reveal almost all of
    # it, so only a leading letter survives (a leading digit does not).
    assert mask_entity("12345", "TC_KIMLIK") == "*****"
    assert mask_entity("AB123", "DRIVER_ID") == "A****"


# --------------------------------------------------------------------------
# Email -> keep one local char + the whole domain
# --------------------------------------------------------------------------
def test_email_keeps_first_char_and_domain():
    assert mask_entity("ali@example.com", "EMAIL") == "a**@example.com"


# --------------------------------------------------------------------------
# High-sensitivity / short values -> mask everything
# --------------------------------------------------------------------------
def test_date_of_birth_is_fully_masked():
    assert mask_entity("1990-05-21", "DATE_OF_BIRTH") == "****-**-**"


# --------------------------------------------------------------------------
# Edge cases
# --------------------------------------------------------------------------
def test_empty_input_is_returned_unchanged():
    assert mask_entity("", "NAME") == ""


def test_type_is_case_insensitive():
    assert mask_entity("12345678901", "tc_kimlik") == "***********"


def test_mask_is_irreversible_no_original_substring():
    original = "Ali Yılmaz"
    masked = mask_entity(original, "NAME")
    # The rest of the name must be gone; only the initials remain.
    assert "li" not in masked and "ılmaz" not in masked
