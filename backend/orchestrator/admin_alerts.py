# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Admin alerts on Amazon SNS. Metadata only, never content.

``ADMIN_ALERT_TOPIC_ARN`` names a KMS-encrypted topic (infra/pii-firewall-stack.yaml)
that the Backend reaches through an interface VPC endpoint. The Backend may publish
to it and manage its email subscriptions (``sns:Publish``, ``sns:Subscribe``,
``sns:Unsubscribe``, ``sns:ListSubscriptionsByTopic`` on that topic only).

Who gets email is an admin-console setting (``alert_settings`` in the Rules DB):
a checkbox, off by default, and a recipient list, empty by default. The recipient
list IS the topic's email subscriptions: :meth:`AdminAlerter.reconcile` subscribes
new addresses and unsubscribes confirmed subscriptions whose address was removed.
A PENDING subscription has no ARN yet, so it cannot be removed; it expires on its
own. In case its owner confirms it after it was removed from the list,
:meth:`AdminAlerter.publish_to` first unsubscribes every confirmed subscription
that is not on the list, and does not publish if it cannot check.

The CALLER gates publishing: orchestrator.app publishes only when the setting is on
AND the list is non-empty. Otherwise a block is logged and recorded in the review
queue, and nothing is sent.

What a message may contain is fixed by :func:`build_message`: the event name, the
layer, review-item ids, entity TYPES with counts, a UTC timestamp and a link to the
admin review page. Matched text, tokens, session content, session ids and user
identities are not parameters of that function, so they cannot end up in an alert.

Publishing is best effort: a failure is logged and never fails the request that
triggered it.
"""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import botocore.exceptions

# An SNS call: a service error, an SDK, credential or endpoint error, the socket layer,
# and reading its response.
_SNS_ERRORS = (botocore.exceptions.ClientError, botocore.exceptions.BotoCoreError, OSError,
               ValueError, TypeError, KeyError)

logger = logging.getLogger("pii_firewall.admin_alerts")

ALERT_EVENTS = ("layer2_block", "layer3_block", "layer1_unavailable", "test")
_TYPE_RE = re.compile(r"^[A-Z0-9_]{1,64}$")
_ARN_RE = re.compile(r"^arn:aws[a-z-]*:sns:[a-z0-9-]+:\d{12}:[A-Za-z0-9_-]{1,256}$")

# --------------------------------------------------------------------------- #
# Recipient validation
# --------------------------------------------------------------------------- #
MAX_RECIPIENTS = 20
MAX_ADDRESS_LEN = 254
# Deliberately simple and strict: printable atext in the local part, dot-separated
# LDH labels in the domain (at least one dot). No quoted local parts, no IP literals.
_LOCAL_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}$")
_DOMAIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
                        r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$")
_CONTROL_CHARS = ("\r", "\n", "\x00")

STATUS_CONFIRMED = "Confirmed"
STATUS_PENDING = "Pending confirmation"
STATUS_NOT_SUBSCRIBED = "Not subscribed"
STATUS_UNKNOWN = "Unknown"
_PENDING_ARN = "pendingconfirmation"


def normalize_address(value: str) -> Optional[str]:
    """``local@domain`` with the domain lower-cased, or None if it is not acceptable.

    Rejects (never strips) CR, LF and NUL anywhere, so a value cannot smuggle a
    header or a second address into anything it is later placed in.
    """
    if not isinstance(value, str) or any(c in value for c in _CONTROL_CHARS):
        return None
    address = value.strip()
    if not address or len(address) > MAX_ADDRESS_LEN or address.count("@") != 1:
        return None
    local, domain = address.split("@")
    if not _LOCAL_RE.match(local) or not _DOMAIN_RE.match(domain):
        return None
    return f"{local}@{domain.lower()}"


def validate_recipients(values: Sequence[Any]) -> Tuple[List[str], List[str]]:
    """Return (normalized unique addresses in input order, invalid entries).

    Duplicates collapse case-insensitively on the domain (the local part is kept as
    typed: it is case-sensitive by RFC 5321, even if few servers treat it so).
    Blank lines are ignored. Invalid entries come back truncated to 100 chars with
    control characters shown as escapes, for the 422 response.
    """
    clean: List[str] = []
    invalid: List[str] = []
    seen = set()
    for raw in values or []:
        if isinstance(raw, str) and not raw.strip(" \t"):
            continue
        address = normalize_address(raw) if isinstance(raw, str) else None
        if address is None:
            shown = raw if isinstance(raw, str) else repr(raw)
            invalid.append(shown.encode("unicode_escape").decode("ascii")[:100])
            continue
        if address not in seen:
            seen.add(address)
            clean.append(address)
    return clean, invalid


def build_message(event: str, *, layer: Optional[str], review_item_ids: Iterable[int],
                  entity_type_counts: Dict[str, int], link: str) -> Dict[str, Any]:
    if event not in ALERT_EVENTS:
        raise ValueError(f"unknown alert event {event!r}")
    counts = {t: int(n) for t, n in (entity_type_counts or {}).items() if _TYPE_RE.match(str(t))}
    return {
        "event": event,
        "layer": layer if layer in ("L1", "L2", "L3") else None,
        "review_item_ids": [int(i) for i in review_item_ids if i is not None][:100],
        "entity_types": counts,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "review_url": link if link.startswith("https://") else "",
    }


class AdminAlerter:
    def __init__(self, topic_arn: Optional[str] = None, *, region: Optional[str] = None,
                 client=None) -> None:
        arn = (topic_arn if topic_arn is not None
               else os.environ.get("ADMIN_ALERT_TOPIC_ARN", "")).strip()
        self.topic_arn = arn if _ARN_RE.match(arn) else ""
        if arn and not self.topic_arn:
            logger.warning("ADMIN_ALERT_TOPIC_ARN is not a valid SNS topic ARN; alerts off.")
        self.region = region or (arn.split(":")[3] if self.topic_arn else None)
        self._client = client

    @property
    def configured(self) -> bool:
        return bool(self.topic_arn)

    def _sns(self):
        if self._client is None:
            import boto3  # local import: dev mode never needs it

            self._client = boto3.client("sns", region_name=self.region)
        return self._client

    # -- subscriptions ---------------------------------------------------------
    def list_email_subscriptions(self) -> List[Dict[str, Any]]:
        """Email subscriptions of the topic: ``[{address, arn, pending}]``.

        ``address`` is normalized like :func:`normalize_address` (raw endpoint if it
        does not parse). ``arn`` is None for a pending subscription. RAISES on an SNS
        error so callers can tell "none" from "could not list".
        """
        if not self.configured:
            return []
        out: List[Dict[str, Any]] = []
        next_page: Optional[str] = None
        for _ in range(50):  # 100 per page; 5000 is far beyond any admin list
            kwargs = {"TopicArn": self.topic_arn}
            if next_page:
                kwargs["NextToken"] = next_page
            resp = self._sns().list_subscriptions_by_topic(**kwargs) or {}
            for sub in resp.get("Subscriptions") or []:
                if str(sub.get("Protocol", "")).lower() != "email":
                    continue
                endpoint = str(sub.get("Endpoint") or "")
                arn = str(sub.get("SubscriptionArn") or "")
                if arn.lower() == "deleted":
                    continue
                pending = arn.replace(" ", "").lower() == _PENDING_ARN
                out.append({
                    "address": normalize_address(endpoint) or endpoint,
                    "arn": None if pending or not arn.startswith("arn:") else arn,
                    "pending": pending,
                })
            next_page = resp.get("NextToken")
            if not next_page:
                break
        return out

    @staticmethod
    def statuses(recipients: Sequence[str],
                 subscriptions: Optional[Sequence[Dict[str, Any]]]) -> List[Dict[str, str]]:
        """``[{address, status}]`` for the admin page. ``subscriptions=None`` = unknown."""
        if subscriptions is None:
            return [{"address": a, "status": STATUS_UNKNOWN} for a in recipients]
        by_address: Dict[str, str] = {}
        for sub in subscriptions:
            if sub.get("arn"):
                by_address[sub["address"]] = STATUS_CONFIRMED
            elif sub.get("pending"):
                by_address.setdefault(sub["address"], STATUS_PENDING)
        return [{"address": a, "status": by_address.get(a, STATUS_NOT_SUBSCRIBED)}
                for a in recipients]

    def _remove_unlisted(self, wanted: set,
                         subscriptions: Sequence[Dict[str, Any]]) -> int:
        removed = 0
        for sub in subscriptions:
            if sub["address"] in wanted or not sub.get("arn"):
                continue  # on the list, or pending (no ARN to unsubscribe)
            self._sns().unsubscribe(SubscriptionArn=sub["arn"])
            removed += 1
        return removed

    def reconcile(self, recipients: Sequence[str]) -> List[Dict[str, str]]:
        """Make the topic's email subscriptions match ``recipients``.

        Subscribes (Protocol ``email``) each address that has no subscription yet,
        and unsubscribes each CONFIRMED subscription whose address is not on the
        list. Pending ones that are no longer listed are left to expire. Returns
        the per-address statuses. RAISES on an SNS error. Addresses are never
        logged; only counts are.
        """
        if not self.configured:
            return self.statuses(recipients, None)
        wanted = list(recipients)
        subs = self.list_email_subscriptions()
        removed = self._remove_unlisted(set(wanted), subs)
        known = {sub["address"] for sub in subs}
        added = 0
        for address in wanted:
            if address in known:
                continue
            self._sns().subscribe(TopicArn=self.topic_arn, Protocol="email",
                                  Endpoint=address, ReturnSubscriptionArn=False)
            subs.append({"address": address, "arn": None, "pending": True})
            added += 1
        kept = [s for s in subs if s["address"] in set(wanted) or not s.get("arn")]
        logger.info("Admin alert subscriptions reconciled: %d subscribed, %d removed, "
                    "%d listed.", added, removed, len(wanted))
        return self.statuses(wanted, kept)

    # -- publishing ------------------------------------------------------------
    def publish_to(self, message: Dict[str, Any], recipients: Sequence[str]) -> Optional[str]:
        """Publish ``message`` for the current recipient list. Returns the MessageId.

        First unsubscribes any confirmed subscription that is not on ``recipients``
        (an address removed while its subscription was still pending and confirmed
        since). If that check fails nothing is published, so a removed address never
        receives an alert. Never raises.
        """
        if not self.configured or not recipients:
            return None
        try:
            self._remove_unlisted(set(recipients), self.list_email_subscriptions())
        except _SNS_ERRORS as exc:  # alerting must never fail a request
            logger.error("Admin alert not sent (event=%s): could not check the topic's "
                         "subscriptions: %s", message.get("event"), type(exc).__name__)
            return None
        return self.publish(message)

    def publish(self, message: Dict[str, Any]) -> Optional[str]:
        """Publish a message from :func:`build_message`. Returns the MessageId or None.

        Ungated: callers use :meth:`publish_to`, which applies the recipient list.
        """
        if not self.configured:
            return None
        subject = f"PII Firewall alert: {message.get('event')}"[:100]
        try:
            resp = self._sns().publish(
                TopicArn=self.topic_arn,
                Subject=subject,
                Message=json.dumps(message, sort_keys=True),
            )
        except _SNS_ERRORS as exc:  # alerting must never fail a request
            logger.error("Admin alert publish failed (event=%s): %s",
                         message.get("event"), type(exc).__name__)
            return None
        return (resp or {}).get("MessageId")
