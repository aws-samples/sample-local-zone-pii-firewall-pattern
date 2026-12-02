# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Tests for what ``Storage.put_bytes`` sends to S3, per bucket type.

WHY THIS FILE EXISTS
--------------------
A document upload against the deployed stack failed with:

    InvalidStorageClass: The storage class you specified is not valid

The code was already directory-bucket aware; it sent
``StorageClass=EXPRESS_ONEZONE``, which is correct for an S3 Express One Zone bucket
in an Availability Zone and INVALID for a directory bucket in a Local Zone, where the
class is ``ONEZONE_IA``. Two flavours of directory bucket, one hardcoded class, and
the object store was the only party that actually knew which applied.

Verified against the live Local Zone bucket
(``pii-firewall-docs-dev-...--euc1-ist1-az1--x-s3``):

    no StorageClass  -> OK, object stored as ONEZONE_IA
    EXPRESS_ONEZONE  -> InvalidStorageClass
    ONEZONE_IA       -> OK
    STANDARD         -> InvalidStorageClass

So the client sends neither StorageClass nor ServerSideEncryption to a directory
bucket and let it apply its own. These tests pin that, because the failure only
appears against a real bucket in a real zone - the code path looks perfectly
reasonable in review, and the wrong constant is one word.
"""
from __future__ import annotations

from typing import Any, Dict, List

import pytest

import orchestrator.app as app_module


_LOCAL_ZONE_BUCKET = "pii-firewall-docs-dev-111122223333--euc1-ist1-az1--x-s3"
_EXPRESS_BUCKET = "pii-firewall-docs-dev-111122223333--euc1-az1--x-s3"
_REGULAR_BUCKET = "pii-firewall-docs-dev-111122223333"


class _RecordingS3:
    """Captures put_object kwargs instead of calling AWS."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def put_object(self, **kwargs):
        self.calls.append(kwargs)
        return {}


def _storage(bucket: str, storage_class: str = "STANDARD") -> tuple:
    store = app_module.Storage(
        bucket=bucket, region="eu-central-1", storage_class=storage_class
    )
    fake = _RecordingS3()
    store._s3 = fake  # bypass the lazy boto3 client
    return store, fake


@pytest.mark.parametrize("bucket", [_LOCAL_ZONE_BUCKET, _EXPRESS_BUCKET])
def test_directory_buckets_are_recognised_by_their_suffix(bucket):
    store, _ = _storage(bucket)
    assert store.is_directory_bucket is True


def test_a_regular_bucket_is_not_treated_as_a_directory_bucket():
    store, _ = _storage(_REGULAR_BUCKET)
    assert store.is_directory_bucket is False


@pytest.mark.parametrize("bucket", [_LOCAL_ZONE_BUCKET, _EXPRESS_BUCKET])
def test_no_storage_class_is_sent_to_a_directory_bucket(bucket):
    """Naming any class here hardcodes the zone type into the S3 call.

    EXPRESS_ONEZONE is right in an Availability Zone and rejected in a Local Zone;
    ONEZONE_IA is the reverse. The bucket knows, so let it decide.
    """
    store, fake = _storage(bucket)
    store.put_bytes("docs/x.pdf", b"%PDF-1.4", "application/pdf")
    (call,) = fake.calls
    assert "StorageClass" not in call, f"{call.get('StorageClass')!r} would be rejected"
    # Same reasoning: a directory bucket applies its own SSE-S3 and rejects an
    # explicit override.
    assert "ServerSideEncryption" not in call


@pytest.mark.parametrize("bucket", [_LOCAL_ZONE_BUCKET, _EXPRESS_BUCKET])
def test_a_configured_storage_class_is_still_not_sent_to_a_directory_bucket(bucket):
    """S3_STORAGE_CLASS must not leak through to a bucket that would reject it."""
    store, fake = _storage(bucket, storage_class="ONEZONE_IA")
    store.put_bytes("docs/x.pdf", b"data", "application/pdf")
    assert "StorageClass" not in fake.calls[0]


def test_a_regular_bucket_still_gets_its_storage_class_and_encryption():
    """The directory-bucket carve-out must not disarm the normal path."""
    store, fake = _storage(_REGULAR_BUCKET, storage_class="INTELLIGENT_TIERING")
    store.put_bytes("docs/x.pdf", b"data", "application/pdf")
    (call,) = fake.calls
    assert call["StorageClass"] == "INTELLIGENT_TIERING"
    assert call["ServerSideEncryption"] == "AES256"


def test_the_object_body_and_metadata_are_unchanged_by_the_carve_out():
    store, fake = _storage(_LOCAL_ZONE_BUCKET)
    uri = store.put_bytes("docs/report.pdf", b"%PDF-1.4 body", "application/pdf")
    (call,) = fake.calls
    assert call["Bucket"] == _LOCAL_ZONE_BUCKET
    assert call["Key"] == "docs/report.pdf"
    assert call["Body"] == b"%PDF-1.4 body"
    assert call["ContentType"] == "application/pdf"
    assert uri == f"s3://{_LOCAL_ZONE_BUCKET}/docs/report.pdf"


def test_an_empty_storage_class_is_omitted_for_a_regular_bucket():
    store, fake = _storage(_REGULAR_BUCKET, storage_class="")
    store.put_bytes("docs/x.pdf", b"data", "application/pdf")
    assert "StorageClass" not in fake.calls[0]
