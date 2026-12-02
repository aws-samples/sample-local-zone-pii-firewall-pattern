# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The self-signed test certificate is renewed in place before it expires."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import deploy


class _FakeAcm:
    def __init__(self, not_after):
        self.not_after = not_after
        self.imports = []

    def describe_certificate(self, CertificateArn):
        return {"Certificate": {"CertificateArn": CertificateArn, "NotAfter": self.not_after}}

    def import_certificate(self, **kwargs):
        self.imports.append(kwargs)
        return {"CertificateArn": kwargs.get("CertificateArn", "arn:aws:acm:eu-central-1:111122223333:certificate/new")}


class _FakeSession:
    def __init__(self, acm):
        self._acm = acm

    def client(self, name):
        assert name == "acm"
        return self._acm


ARN = "arn:aws:acm:eu-central-1:111122223333:certificate/existing"
ARGS = SimpleNamespace(certificate_arn=None, stack_name="pii-firewall")


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    monkeypatch.setattr(deploy, "state", {"certificate_arn": ARN})


def test_a_certificate_close_to_its_end_date_is_reimported_into_the_same_arn():
    acm = _FakeAcm(datetime.now(timezone.utc) + timedelta(hours=1))
    deploy.ensure_certificate(_FakeSession(acm), ARGS)
    assert len(acm.imports) == 1
    assert acm.imports[0]["CertificateArn"] == ARN
    assert deploy.state["certificate_arn"] == ARN
    assert deploy.state["certificate_managed"] is True


def test_a_certificate_with_time_left_is_reused_unchanged():
    acm = _FakeAcm(datetime.now(timezone.utc) + timedelta(days=deploy.CERT_RENEW_DAYS + 5))
    deploy.ensure_certificate(_FakeSession(acm), ARGS)
    assert acm.imports == []
    assert deploy.state["certificate_arn"] == ARN


def test_new_certificates_are_valid_longer_than_the_renewal_window():
    assert deploy.CERT_VALID_DAYS > deploy.CERT_RENEW_DAYS
    cert_pem, _ = deploy._self_signed_cert_cryptography()
    from cryptography import x509

    cert = x509.load_pem_x509_certificate(cert_pem)
    lifetime = cert.not_valid_after_utc - cert.not_valid_before_utc
    assert lifetime >= timedelta(days=deploy.CERT_VALID_DAYS)


def test_a_missing_end_date_counts_as_needing_renewal():
    assert deploy._certificate_needs_renewal({}) is True
