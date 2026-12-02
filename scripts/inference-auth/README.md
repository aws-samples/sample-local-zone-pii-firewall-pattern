# Inference-tier auth middleware

Puts a token-verifying reverse proxy in front of **both** inference servers so that
no endpoint on either instance is reachable without an IdP token (Cognito or
Keycloak) the host can verify — the same "no open ports / redirect unauthenticated"
posture the ALB and orchestrator enforce.

```
                    :8000 (SG-exposed)                :8001 (localhost only)
  Backend  ─────►  auth_middleware.py  ───────────►  GLiNER / vLLM (Gemma 4 E2B)
  (Authorization:   RS256 signature + issuer +        (127.0.0.1 only, so it is
   Bearer <fresh    expiry against the pool JWKS,      unreachable except via
   M2M access       then EITHER a user token for       the middleware)
   token>)          the browser client OR an access
                    token with client_id = the M2M
                    client and scope
                    pii-firewall/inference.
                    Anything else: 302 → login.
```

Two kinds of caller are accepted, both verified the same way:

| Caller | Credential | Extra claim checks |
|---|---|---|
| A human / the ALB | Cognito user token | `aud` or `client_id` = `COGNITO_CLIENT_ID` |
| The Backend | `client_credentials` access token | `token_use = access`, `client_id` = `COGNITO_M2M_CLIENT_ID`, `scope` contains `pii-firewall/inference` |

| Instance | Role | Middleware (public) | Model (localhost) |
|----------|------|---------------------|-------------------|
| `i-0123456789abcdef0` | GLiNER NER | `0.0.0.0:8000` | `127.0.0.1:8001` |
| `i-0abcdef1234567890` | VL (vLLM CPU: Gemma 4 E2B for picture labels, the safety check, the /chat second opinion and the low-confidence span check; nomic-embed-text for semantic rules) | `0.0.0.0:8000` | `127.0.0.1:8001` (Gemma 4 E2B), `127.0.0.1:8003` (embeddings) |

Both models on the VL host are public on Hugging Face (not gated), so the deploy needs no Hugging Face token.

### Upstream routes

`UPSTREAM_ROUTES` in `/etc/pii-firewall-auth.env` maps a path (exact, or as a
`<path>/` prefix) to another loopback server; every other path goes to `BACKEND_URL`.
A routed path takes the same token check and scopes as the rest, unless it is also in
`M2M_ONLY_PATHS`.

| Host | `UPSTREAM_ROUTES` | `M2M_ONLY_PATHS` |
|---|---|---|
| PII-Detection | `/ocr=http://127.0.0.1:8002` (OCR service) | `/ocr` |
| VL | `/v1/embeddings=http://127.0.0.1:8003` (embedding server) | (none) |

Paths with dot segments, empty segments or encoded slashes are refused with 400
before routing, so a path cannot be written to reach the embedding server while
matching another rule.

### Why a token and no shared key

The only credential the middleware accepts is a signed token. The M2M token is
signed by the IdP, expires in about an hour, names the client that requested it and
the scope it is good for, and is checked by the same code path as a human token. The only long-lived credential left is the
M2M app client's **secret**, which lives on the Backend alone; these hosts receive
just the client **id**, which is public.

Files:
- `../../backend/auth_middleware.py` — the reusable middleware (single source of truth).
- `../../backend/log_safety.py` — the logging filter the middleware imports; installed next to it.
- `../../backend/orchestrator/cognito_m2m.py` — the Backend side: fetches and caches tokens.
- `pii-firewall-auth.service` — reference systemd unit (`install.sh` generates the live copy).
- `pii-firewall-auth.env.example` — every config variable, documented.
- `install.sh` — idempotent, node-local installer (run on each instance).
- `smoke_test.py` — offline behaviour test (no AWS, no Cognito).

## 1. Deploy to both instances via SSM

Push the middleware, `log_safety.py` and the installer to each host, then run `install.sh`. Provide the
Cognito values from the stack outputs (`CognitoUserPoolId`,
`CognitoUserPoolClientId`, `CognitoM2MClientId`, `CognitoDomain`) and the model
server's systemd unit name so the installer can flip it to `127.0.0.1:8001`.

Nothing secret is sent to these hosts — every value below is a public identifier.

```bash
REGION=eu-central-1
POOL=<CognitoUserPoolId>
CLIENT=<CognitoUserPoolClientId>
M2M=<CognitoM2MClientId>
DOMAIN=<host from CognitoDomain, no scheme>

for pair in "i-0123456789abcdef0:gliner.service" "i-0abcdef1234567890:gemma.service"; do
  IID="${pair%%:*}"; UNIT="${pair##*:}"
  MW_B64="$(base64 < ../../backend/auth_middleware.py | tr -d '\n')"
  LOG_B64="$(base64 < ../../backend/log_safety.py | tr -d '\n')"
  INSTALL_B64="$(base64 < install.sh | tr -d '\n')"
  aws ssm send-command --region "$REGION" --instance-ids "$IID" \
    --document-name AWS-RunShellScript \
    --comment "deploy pii-firewall auth middleware" \
    --parameters commands="[
      \"set -e\",
      \"mkdir -p -m 755 /var/lib/pii-firewall/stage/inference-auth\",
      \"echo $MW_B64 | base64 -d > /var/lib/pii-firewall/stage/inference-auth/auth_middleware.py\",
      \"echo $LOG_B64 | base64 -d > /var/lib/pii-firewall/stage/inference-auth/log_safety.py\",
      \"echo $INSTALL_B64 | base64 -d > /var/lib/pii-firewall/stage/inference-auth/install.sh\",
      \"chmod +x /var/lib/pii-firewall/stage/inference-auth/install.sh\",
      \"sudo COGNITO_REGION=$REGION COGNITO_USER_POOL_ID=$POOL COGNITO_CLIENT_ID=$CLIENT COGNITO_M2M_CLIENT_ID=$M2M COGNITO_DOMAIN=$DOMAIN INFERENCE_UNIT=$UNIT /var/lib/pii-firewall/stage/inference-auth/install.sh\"
    ]"
done
```

> Replace `gliner.service` / `gemma.service` with the actual model unit names on
> each host (`systemctl list-units --type=service | grep -Ei 'gliner|gemma|uvicorn'`).
> If you omit `INFERENCE_UNIT`, the installer leaves the model untouched — you
> must then move it to `127.0.0.1:8001` yourself, or the middleware will 502.

## 2. Wire the Backend to mint tokens

The Backend holds the M2M client's secret and exchanges it for a scoped access
token. Only these variables are needed, and only on the Backend:

```bash
# On the Backend (/etc/pii-firewall.env, root-owned 0600):
COGNITO_DOMAIN=<pool>.auth.<region>.amazoncognito.com
COGNITO_M2M_CLIENT_ID=<CognitoM2MClientId>
COGNITO_M2M_CLIENT_SECRET=<that client's secret>
```

`scripts/deploy.py` reads the secret with `cognito-idp:DescribeUserPoolClient` and
writes it there over SSM (step 9). It is never put in UserData, which stays
readable from instance metadata for the life of the host.

Call sites then do nothing special — `orchestrator/cognito_m2m.py` caches the
token until two minutes before expiry, so asking for one per request costs a dict
lookup:

```python
from orchestrator.cognito_m2m import SCOPE_INFERENCE, get_token

headers = {"Authorization": f"Bearer {get_token(SCOPE_INFERENCE)}"}
requests.post("http://<pii-detect-host>:8000/detect", json=payload, headers=headers)
```

The callers already wired this way are `orchestrator/litellm_client.py` (the
vision path) and `orchestrator/semantic_rules.py` (embeddings). For the optional
LiteLLM-proxy topology, `backend/litellm_m2m_hook.py` does the same per upstream
call — a static `extra_headers` entry read once from the environment cannot work
with a credential that expires hourly.

## 3. Verify

Offline (no AWS, no Cognito), from the repo root:

```bash
python3 scripts/inference-auth/smoke_test.py   # deny paths, retired header, proxied token
python3 -m pytest tests/unit/test_auth_middleware_proxy.py -q
```

On the instances:

```bash
# On an inference host (or from the Backend, which is allowed by the SG):
curl -i http://127.0.0.1:8000/health                                      # => 302 -> Cognito
curl -i -H "Authorization: Bearer nonsense" http://127.0.0.1:8000/health  # => 302 (unverifiable)

# The authorized call needs a real token, so it has to be minted first:
TOKEN=$(curl -s -u "$M2M_CLIENT_ID:$M2M_CLIENT_SECRET" \
  -d 'grant_type=client_credentials&scope=pii-firewall/inference' \
  "https://$DOMAIN/oauth2/token" | python3 -c 'import json,sys;print(json.load(sys.stdin)["access_token"])')
curl -i -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/health    # => proxied to the model
```

From another VPC host that is not in the Backend SG, `:8000` should still be
unreachable (the security group remains the outer boundary; the middleware is
defense-in-depth on top of it).

## Rollback

```bash
systemctl stop pii-firewall-auth && systemctl disable pii-firewall-auth
# If the model unit was flipped to localhost, restore it:
mv /etc/systemd/system/<unit>.pii-firewall.bak /etc/systemd/system/<unit>
systemctl daemon-reload && systemctl restart <unit>
```

## Notes / design decisions

- **Signature verification.** Unlike the reference `infra/scripts/tier_bootstrap.sh`
  (which only base64-decodes the JWT and checks `exp`/`iss`/`kid` presence — i.e.
  forgeable), this middleware fully verifies the RS256 signature against the pool
  JWKS via PyJWT, matching `backend/orchestrator/app.py`.
- **`token_use` is required on the M2M path.** Cognito also issues *id* tokens to
  a client, and those carry no scopes. Requiring `token_use == "access"` stops an
  id token from standing in for a scoped access token.
- **The middleware refuses to start** without `COGNITO_REGION` +
  `COGNITO_USER_POOL_ID`, or without PyJWT importable. A token is the only
  credential it accepts, so a host that cannot verify one would reject every
  request; failing at start-up makes that obvious instead of silent.
- **No `poweroff`.** The reference unit powers the host off if auth can't start.
  Here the model binds to `127.0.0.1:8001`, so a stopped middleware already means
  no unauthenticated path exists; powering off a slow-to-warm inference host on a
  transient error would be a self-inflicted outage.
- **OPTIONS/health require auth by default.** Set `PUBLIC_PATHS` only if a load
  balancer genuinely needs an unauthenticated path.
