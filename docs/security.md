# Security overview

What is defended, where, and what is knowingly not. Operational steps are in
[runbooks/security.md](runbooks/security.md); the session design is in
[ADR 0005](adr/0005-refresh-token-rotation-and-revocation.md).

## Threat model

| Threat | Mitigation | Where | Residual risk |
|---|---|---|---|
| Stolen access token (XSS, logs, shoulder-surf) | 15-min lifetime; memory-only in the SPA; session/user revocation denylist | `app/auth.py`, `app/token_revocation.py` | Up to 15 min of use; denylist fails open if Redis is down |
| Stolen refresh token | HttpOnly cookie (JS cannot read it); rotation; reuse detection revokes the family; hashed at rest | `app/refresh_tokens.py` | An attacker who steals it *and* uses it first is detected when the victim next refreshes |
| CSRF on cookie endpoints | SameSite=Strict, path-scoped cookie, Origin check | `app/routers/auth.py` | Non-browser clients can omit Origin (not CSRF-able) |
| Cross-site data theft via CORS | One explicit origin, explicit methods/headers; wildcard origin aborts startup | `api.py`, `app/security_config.py` | - |
| Credential stuffing / brute force | Per-account and per-IP failure throttle with Retry-After; constant-time unknown-user path | `app/login_throttle.py`, `app/users.py` | Distributed attacks across many IPs against one account are bounded by the per-account limit (a lockout nuisance) |
| Account takeover persisting after change | Deactivation, role change, admin action, logout-all revoke every session | `app/users.py`, `app/routers/admin.py` | As above (denylist) |
| Weak or leaked secrets | Required JWT secret; refusal to start in non-dev with weak DB password / stub mode / non-Secure cookie; `*_FILE` secrets; gitleaks in CI | `app/config.py`, `app/security_config.py`, `.github/workflows/secret-scan.yml` | Secrets already in git history must be rotated, not just deleted |
| Malicious or oversized upload | Body-size cut-off before parsing; streaming size cap; `%PDF-` magic; structural parse; encrypted/corrupt/too-many-pages rejected; filename sanitised; per-user count and storage quotas; optional ClamAV | `app/upload_limits.py`, `app/upload_validation.py`, `app/malware_scan.py` | Page count trusts the PDF's own `/Count`; ClamAV is signature-based; quotas can be exceeded slightly under concurrency |
| Runaway LLM spend (abuse, bug, loop) | Per-user daily/monthly budgets, global ceiling, kill switch; checked before work and between agent steps | `app/cost_budget.py` | One in-flight request can overshoot its budget by its own cost |
| Spoofed client IP | `X-Forwarded-For` only trusted for `TRUSTED_PROXY_COUNT` hops | `app/client_ip.py` | Wrong count = wrong IP |

## Not covered
TLS termination (done by whatever fronts the stack), network policy between
containers, dependency vulnerability scanning, audit-log shipping, and
encryption at rest for Postgres/S3/Qdrant.
