# ADR 0005: Short access tokens, rotating refresh tokens, and a revocation denylist

Status: accepted

## Context
Login issued one JWT valid for a long time and the SPA kept it in
`localStorage`. That has three problems:

- any script running in the page (an XSS bug, a compromised dependency) can read
  `localStorage` and walk away with a credential that works for hours or days;
- a stateless JWT cannot be revoked: logout only deleted the browser's copy, and
  a stolen, deactivated-user or demoted-admin token kept working until expiry;
- a long lifetime is the only way to avoid constant re-login, so the exposure
  window could not be shortened.

## Decision
- **Access token: JWT, 15 minutes**, held in page memory only. Claims add `sid`
  (session id), `jti` and `iatm` (issued-at, ms).
- **Refresh token: opaque 256-bit random value** in an `HttpOnly`,
  `SameSite=Strict`, `Secure` (when https) cookie scoped to the auth routes.
  Page JavaScript cannot read it. Only its SHA-256 is stored (table
  `refresh_tokens`), so a database leak does not yield usable tokens.
- **Rotation with reuse detection.** Each refresh consumes the token and issues
  the next one in the same *family* (= session). Presenting an already-used
  token means two parties hold it, so the whole family is revoked. A 10 s grace
  window tolerates two browser tabs refreshing at once; inside it the request is
  refused (401) without revoking and without clearing the cookie.
- **Lifetimes:** 14-day sliding, 30-day absolute per family.
- **Revocation denylist** (Redis, plus an in-process copy) with two key kinds:
  `sid` (one session) and a per-user "tokens issued before T are dead" cutoff.
  Access tokens are checked against it on every request. Entries live only as
  long as an access token can (lifetime + 60 s), so the list stays tiny.
  Logout revokes the session; logout-all, user deactivation, role change and the
  admin "revoke sessions" action set the user cutoff.
- **CSRF** for the two cookie-authenticated endpoints: `SameSite=Strict`, cookie
  path scoping, and an `Origin` check against `FRONTEND_ORIGIN`. Bearer-header
  endpoints are not CSRF-able.
- **Login throttling** per account and per client IP (Redis counters), and a
  dummy password hash verified for unknown users so response time does not
  reveal which emails exist.

## Consequences
- A stolen access token is useful for at most 15 minutes, and immediately
  useless after logout or an admin revoke (when Redis is reachable).
- **The denylist fails open if Redis is down:** revocations are then enforced
  only on the replica that processed them, bounded by the 15-minute lifetime.
  Refresh-token revocation lives in Postgres and is always enforced, so a
  revoked session cannot be extended either way. We accept this to avoid taking
  the API down with Redis (ADR 0004).
- Every API call is a Redis lookup; the cost is one round trip, and the
  circuit breaker from ADR 0004 applies.
- The frontend must refresh on 401 and before opening an `EventSource`
  (which cannot retry). `web/src/api/client.ts` does both, single-flight.
- Behind the web container's `/api` proxy the cookie path must be `/api/auth`
  (`REFRESH_COOKIE_PATH`); `TRUSTED_PROXY_COUNT` must equal the number of
  proxies in front of the API or the IP throttle keys on the wrong address.

## Alternatives considered
- *Keep a long JWT, store it in an HttpOnly cookie only:* removes the XSS read
  but not revocation, and makes every endpoint CSRF-exposed.
- *Server-side sessions only (no JWT):* simplest revocation, but a database or
  Redis hit per request and a bigger change to the existing auth.
- *Denylist that fails closed:* stronger, but makes Redis a hard dependency of
  every authenticated request.
