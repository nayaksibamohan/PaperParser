# Security runbook

## Deploying the hardening release (one time)
1. Rebuild images: `pypdf` is a new dependency (`requirements.txt`).
2. Migrate the existing database **before** starting the new code:
   `python scripts/migrate_security_hardening.py` (idempotent; adds
   `documents.size_bytes`, `call_costs.user_id`, an index; creates
   `refresh_tokens`). The API and worker refuse to start with a clear message if
   this was skipped.
3. Everyone signs in once more: the SPA no longer reads the old token from
   `localStorage`, and there is no refresh cookie until the next login.

## Setting APP_ENV
`APP_ENV=production` (or `staging`) makes startup fail on: weak/default DB
password, missing OpenAI key, `ALLOW_EPHEMERAL_JWT_SECRET`, `STUB_EXTERNALS`,
non-Secure refresh cookie, http `FRONTEND_ORIGIN`. A wildcard `FRONTEND_ORIGIN` is
fatal in every environment. The error lists every problem at once.

## Rotating secrets
- **OpenAI / provider keys:** create the new key, update the secret
  (`secrets/openai_api_key` or `.env`), restart api and worker, then revoke the
  old key at the provider. Keys that ever sat in a committed or shared `.env`
  must be treated as leaked and rotated.
- **JWT secret:** change it and restart *all* replicas together. Every access
  token becomes invalid (users refresh transparently from their cookie within
  minutes; refresh tokens are not signed with this key).
- **DB password:** change the role's password in Postgres, update the secret,
  restart.
- Docker secrets: `./scripts/init_secrets.sh`, then
  `docker compose -f docker-compose.yml -f docker-compose.secrets.yml up -d`.

## Revoking sessions
- One user, everywhere: `POST /admin/users/{id}/revoke-sessions` (admin token).
- Deactivating the user or changing their role does the same automatically.
- Everybody (suspected signing-key leak): rotate the JWT secret and
  `UPDATE refresh_tokens SET revoked_at = now(), revoked_reason = 'incident' WHERE revoked_at IS NULL;`

## Cost incident
- Stop all LLM spend now: `PUT /admin/llm-kill-switch {"enabled": true}` (shared
  through Redis; resume with `false`). `LLM_KILL_SWITCH=true` in the environment
  forces it on and cannot be turned off from the API.
- Tune limits with `USER_DAILY_BUDGET_USD`, `USER_MONTHLY_BUDGET_USD`,
  `GLOBAL_DAILY_BUDGET_USD` (0 = no limit). Users see their own numbers at
  `GET /auth/me/usage`; metric `paperparser_budget_rejections_total{scope}`.
- Spend history is the `call_costs` table (`user_id`, `created_at`).

## Login lockouts
A legitimate user locked out by the throttle waits out `Retry-After` (default
window 15 min). To clear early, delete the Redis keys under the `login:` prefix (or restart the
API when Redis is not configured).

## Uploads
- Rejections are counted in `paperparser_uploads_rejected_total{reason}`.
- ClamAV: `docker compose --profile malware-scan up -d clamav`, set
  `CLAMAV_HOST=clamav`. `CLAMAV_FAIL_OPEN=false` (default) returns 503 when the
  scanner is down; set `true` only if availability matters more than scanning.
  clamd's `StreamMaxLength` must be at least `MAX_UPLOAD_BYTES`.

## Useful signals
`paperparser_refresh_token_events_total{event="reuse_detected"}` - a spike means
stolen tokens or a client bug. `paperparser_revocation_check_unavailable_total`
- the denylist was skipped because Redis was unreachable.
