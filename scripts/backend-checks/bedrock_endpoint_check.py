#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Check the Backend's Bedrock path, run ON THE BACKEND by the E2E suite.

Two calls with the Backend's own instance-role credentials:

1. **Through the Bedrock interface endpoint.** ``bedrock-runtime.<region>.amazonaws.com``
   resolves to the endpoint's private address (private DNS), and a minimal Converse
   call with BEDROCK_MODEL_ID succeeds.
2. **Forced outside the endpoint.** The public address of the same host name is read
   with DNS over HTTPS (the in-VPC resolver only returns the endpoint), and the same
   signed Converse request is sent there through the NAT instance, with TLS verified
   against the real host name. With EnforceBedrockSourceVpce=true the role's policy
   requires ``aws:SourceVpce``, so Bedrock must answer 403 AccessDeniedException.

Output, one line, no model text and no credential:
``BEDROCK_ENDPOINT through=<ok|fail> private_dns=<0|1> outside=<denied|allowed|unknown>
http=<status> error=<code>``. Exit status 0 when both calls ran; the caller decides
what the outcome must be for the stack's EnforceBedrockSourceVpce setting.
"""
from __future__ import annotations

import ipaddress
import json
import os
import socket
import ssl
import sys
import urllib.parse

import boto3
import botocore.exceptions
import botocore.session
import requests
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from requests.adapters import HTTPAdapter

from check_common import DEFAULT_ENV_FILE, load_env_file


_DOH_HOST = "dns.google"
_PROMPT = "Reply with the single word OK."

# What the outside call can raise: the HTTPS request, the socket layer, the DNS answer
# or address parsing, the signing step (no credentials), and "no public A record".
_OUTSIDE_ERRORS = (requests.RequestException, OSError, ValueError, RuntimeError,
                   botocore.exceptions.BotoCoreError)


class _TlsAdapter(HTTPAdapter):
    """HTTPS with the default certificate and host name checks, TLS 1.2 or later.

    ``server_hostname`` sends that name as SNI and verifies the certificate against
    it, for a request addressed to an IP address.
    """

    def __init__(self, server_hostname: str | None = None, **kwargs):
        self.server_hostname = server_hostname
        super().__init__(**kwargs)

    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        context = ssl.create_default_context()
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        pool_kwargs["ssl_context"] = context
        if self.server_hostname:
            pool_kwargs["server_hostname"] = self.server_hostname
            pool_kwargs["assert_hostname"] = self.server_hostname
        super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)


def _session(server_hostname: str | None = None) -> requests.Session:
    session = requests.Session()
    # Direct connections only (through the NAT instance), as the host's own calls are.
    session.trust_env = False
    session.mount("https://", _TlsAdapter(server_hostname))
    return session


def _private(host: str) -> int:
    try:
        addrs = {info[4][0] for info in socket.getaddrinfo(host, 443, socket.AF_INET)}
    except OSError:
        return 0
    return int(bool(addrs) and all(ipaddress.ip_address(a).is_private for a in addrs))


def _public_address(host: str) -> str:
    with _session() as session:
        resp = session.get(f"https://{_DOH_HOST}/resolve", params={"name": host, "type": "A"},
                           headers={"Accept": "application/dns-json"}, timeout=10,
                           verify=True)
        document = json.loads(resp.content.decode("utf-8"))
    answers = document.get("Answer") if isinstance(document, dict) else None
    for answer in answers or []:
        if isinstance(answer, dict) and answer.get("type") == 1:
            address = str(answer.get("data", ""))
            if not ipaddress.ip_address(address).is_private:
                return address
    raise RuntimeError("no public A record")


def _signed_converse(host: str, region: str, model_id: str):
    path = f"/model/{urllib.parse.quote(model_id, safe='')}/converse"
    body = json.dumps({"messages": [{"role": "user", "content": [{"text": _PROMPT}]}],
                       "inferenceConfig": {"maxTokens": 8}})
    request = AWSRequest(method="POST", url=f"https://{host}{path}", data=body,
                         headers={"Content-Type": "application/json"})
    credentials = botocore.session.get_session().get_credentials()
    SigV4Auth(credentials, "bedrock", region).add_auth(request)
    return path, body, dict(request.headers.items())


def _outside_call(host: str, region: str, model_id: str):
    """(outcome, http status, error code) of the call sent to the public address."""
    address = _public_address(host)
    path, body, headers = _signed_converse(host, region, model_id)
    # The request goes to the public address; SNI, the certificate check and the
    # signed Host header all use the real host name.
    headers["Host"] = host
    with _session(server_hostname=host) as session:
        resp = session.post(f"https://{address}{path}", data=body.encode("utf-8"),
                            headers=headers, timeout=(15, 30), verify=True,
                            allow_redirects=False)
        status = resp.status_code
        error = resp.headers.get("x-amzn-ErrorType", "") or ""
    error = error.split(":", 1)[0]
    if status == 200:
        return "allowed", status, "-"
    if status == 403 and "AccessDenied" in error:
        return "denied", status, error
    return "unknown", status, error or "-"


def main() -> int:
    try:
        load_env_file(os.environ.get("PII_FW_ENV_FILE", DEFAULT_ENV_FILE))
    except OSError as exc:
        print(f"BEDROCK_ENDPOINT through=fail private_dns=0 outside=unknown http=0 "
              f"error=env-{type(exc).__name__}")
        return 1
    region = os.environ.get("BEDROCK_REGION") or os.environ.get("AWS_REGION") or ""
    model_id = os.environ.get("BEDROCK_MODEL_ID", "")
    host = f"bedrock-runtime.{region}.amazonaws.com"
    private_dns = _private(host)

    through = "ok"
    try:
        boto3.client("bedrock-runtime", region_name=region).converse(
            modelId=model_id,
            messages=[{"role": "user", "content": [{"text": _PROMPT}]}],
            inferenceConfig={"maxTokens": 8},
        )
    except (botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError) as exc:
        # Reported as a code, never a message.
        through = f"fail-{type(exc).__name__}"

    try:
        outside, status, error = _outside_call(host, region, model_id)
    except _OUTSIDE_ERRORS as exc:
        outside, status, error = "unknown", 0, f"{type(exc).__name__}"
    print(f"BEDROCK_ENDPOINT through={through} private_dns={private_dns} "
          f"outside={outside} http={status} error={error}")
    return 0 if through == "ok" and outside != "unknown" else 1


if __name__ == "__main__":
    sys.exit(main())
