"""Startup gate for security-relevant configuration.

app.auth.validate_auth_config already refuses to start without a real JWT
secret. This module covers the rest of what must not be left at a convenient
default once the service is reachable by anyone else:

- the database password (a well-known "changeme" is fine on a laptop, not in
  staging/production),
- CORS / cookie settings that browsers or an attacker could turn against us,
- dev-only switches (ephemeral JWT key, stubbed OpenAI) left on by accident.

Strictness follows APP_ENV: in dev/test the problems are logged as warnings so
`docker compose up` keeps working on a fresh checkout; in any other environment
they stop the process before it serves a request. Like validate_auth_config,
this is called from the startup hooks (api.py, worker.py), never at import.
"""

from app.config import Settings, settings as _default_settings
from app.logging_config import get_logger

logger = get_logger(__name__)

# Values that are never acceptable as a real credential.
WEAK_SECRET_VALUES = frozenset(
    {"", "changeme", "change-me", "change_me", "password", "secret", "postgres", "admin", "test", "paperparser"}
)
MIN_DB_PASSWORD_LENGTH = 12


def security_config_problems(s: Settings | None = None) -> list[str]:
    """Every misconfiguration found, as human-readable lines (empty = fine).
    Some apply in every environment (a wildcard CORS origin is never valid with
    credentials); the rest only outside dev."""
    s = s or _default_settings
    problems: list[str] = []

    origin = (s.frontend_origin or "").strip()
    if not origin or "*" in origin:
        problems.append(
            "FRONTEND_ORIGIN must be one concrete origin such as https://app.example.com - the API sends "
            "credentialed CORS responses, which a wildcard would expose to every website."
        )
    if s.refresh_cookie_samesite not in ("strict", "lax", "none"):
        problems.append("REFRESH_COOKIE_SAMESITE must be strict, lax or none.")
    if s.refresh_cookie_samesite == "none" and not s.refresh_cookie_secure:
        problems.append("REFRESH_COOKIE_SAMESITE=none requires REFRESH_COOKIE_SECURE=true (browsers drop the cookie).")
    if not s.refresh_cookie_path.startswith("/"):
        problems.append("REFRESH_COOKIE_PATH must start with '/'.")

    if s.is_dev_env:
        return problems

    password = s.postgres_password or ""
    if password.lower() in WEAK_SECRET_VALUES or len(password) < MIN_DB_PASSWORD_LENGTH:
        problems.append(
            f"POSTGRES_PASSWORD is missing, a well-known default, or shorter than {MIN_DB_PASSWORD_LENGTH} "
            "characters. Set a real one (or POSTGRES_PASSWORD_FILE)."
        )
    if not s.openai_api_key and not s.stub_externals:
        problems.append("OPENAI_API_KEY is not set (use OPENAI_API_KEY_FILE for a mounted secret).")
    if s.allow_ephemeral_jwt_secret:
        problems.append("ALLOW_EPHEMERAL_JWT_SECRET is a dev-only switch; unset it outside dev.")
    if s.stub_externals:
        problems.append("STUB_EXTERNALS replaces OpenAI with canned answers; never enable it outside dev.")
    if not s.refresh_cookie_secure:
        problems.append(
            "The refresh cookie is not marked Secure. Serve the frontend over https (FRONTEND_ORIGIN=https://...) "
            "or set REFRESH_COOKIE_SECURE=true."
        )
    if origin.startswith("http://"):
        problems.append(f"FRONTEND_ORIGIN {origin!r} is plain http; use https outside dev.")
    return problems


def validate_secrets(s: Settings | None = None) -> None:
    """Raises RuntimeError (crashing startup) if security_config_problems finds
    anything. In dev that list only holds the always-invalid settings (wildcard
    origin, malformed cookie options); the convenience defaults a fresh local
    checkout relies on are simply not reported there."""
    s = s or _default_settings
    problems = security_config_problems(s)
    if not problems:
        warn_if_default_dev_secrets(s)
        return
    raise RuntimeError(
        f"Refusing to start (APP_ENV={s.app_env}): insecure configuration:\n  - " + "\n  - ".join(problems)
    )


def warn_if_default_dev_secrets(s: Settings | None = None) -> None:
    """In dev the well-known DB password is allowed; say so once at startup so
    it is never mistaken for a real deployment."""
    s = s or _default_settings
    if s.is_dev_env and (s.postgres_password or "").lower() in WEAK_SECRET_VALUES:
        logger.warning("dev_default_database_password_in_use", extra={"app_env": s.app_env})
