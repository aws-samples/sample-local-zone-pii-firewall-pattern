# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Fixed-shape values in the Backend: boxes, OCR fragments, credentials and tokens."""
from __future__ import annotations

import pytest

import db_connection
from db_connection import VaultCredentials
from redactor import picture_candidates, redact
from redactor.redact import to_bbox
from throwaway import _throwaway_secret


# --------------------------------------------------------------------------
# Boxes
# --------------------------------------------------------------------------
def test_to_bbox_returns_four_floats():
    assert to_bbox([1, "2", 3.5, 4]) == (1.0, 2.0, 3.5, 4.0)


@pytest.mark.parametrize("values", [[1, 2, 3], [1, 2, 3, 4, 5], []])
def test_to_bbox_refuses_anything_but_four_values(values):
    with pytest.raises(ValueError):
        to_bbox(values)


def test_picture_candidate_boxes_are_four_ints():
    assert picture_candidates._int_box([1.9, 2.0, 30.2, 40.7]) == (1, 2, 30, 40)
    with pytest.raises(ValueError):
        picture_candidates._int_box([1.0, 2.0, 3.0])


def test_rebuild_redaction_accepts_the_stored_list_geometry(monkeypatch):
    from PIL import Image

    class _Page:
        image = Image.new("RGB", (40, 40), "white")

    monkeypatch.setattr(redact, "rasterize", lambda data, content_type, dpi: [_Page()])
    images, drawn = redact.rebuild_redaction(
        b"", "image/png", [{"box": [[0.0, 0.0, 10.0, 10.0]], "blur": []}])
    assert drawn == 1
    assert images[0].getpixel((5, 5)) == (0, 0, 0)


# --------------------------------------------------------------------------
# OCR fragments
# --------------------------------------------------------------------------
def test_a_two_element_fragment_has_no_confidence():
    box = (0.0, 0.0, 1.0, 1.0)
    assert redact._fragment_parts(("Ahmet", box)) == ("Ahmet", box, None)


def test_a_three_element_fragment_carries_its_confidence():
    box = (0.0, 0.0, 1.0, 1.0)
    assert redact._fragment_parts(("Ahmet", box, 0.42)) == ("Ahmet", box, 0.42)


def test_an_unreadable_fragment_confidence_is_treated_as_absent():
    box = (0.0, 0.0, 1.0, 1.0)
    assert redact._fragment_parts(("Ahmet", box, "n/a")) == ("Ahmet", box, None)


# --------------------------------------------------------------------------
# Vault database credential
# --------------------------------------------------------------------------
def test_the_credential_is_read_once_and_served_until_its_refresh_time():
    reads = []
    cred = _throwaway_secret()

    def read():
        reads.append(1)
        return {"username": f"v-user-{len(reads)}", "password": cred,
                "lease_id": "database/creds/piifw-app/1", "lease_duration": 3600}

    now = [0.0]
    creds = VaultCredentials(read, clock=lambda: now[0])
    assert creds.get() == ("v-user-1", cred)
    assert creds.get() == ("v-user-1", cred)
    now[0] = 2401.0
    assert creds.get() == ("v-user-2", cred)
    assert len(reads) == 2


def test_the_connection_class_subclasses_the_drivers_connection():
    class _Driver:
        class OperationalError(Exception):
            pass

        class Connection:
            @classmethod
            def connect(cls, conninfo="", **kwargs):
                return cls

    driver = _Driver()
    cls = db_connection.connection_class(driver)
    assert issubclass(cls, _Driver.Connection)
    assert cls.__name__ == "VaultCredentialConnection"
    assert cls._operational_error is _Driver.OperationalError
    db_connection.set_credentials(VaultCredentials(
        lambda: {"username": "u", "password": _throwaway_secret(), "lease_duration": 3600}))
    try:
        # The driver's connect receives the subclass, so the pool gets that class back.
        assert cls.connect("postgresql://db/piifw") is cls
    finally:
        db_connection.set_credentials(None)
