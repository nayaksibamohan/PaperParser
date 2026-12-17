"""validate_auth_config: the API refuses to start with a missing/weak JWT secret
(every replica must share one), unless explicitly told it is a throwaway dev
process."""

import dataclasses

import pytest

from app import auth


def _with(monkeypatch, **overrides):
    monkeypatch.setattr(auth, "settings", dataclasses.replace(auth.settings, **overrides))


def test_missing_secret_refuses_to_start(monkeypatch):
    _with(monkeypatch, jwt_secret_key="", allow_ephemeral_jwt_secret=False)
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY is not set"):
        auth.validate_auth_config()


def test_missing_secret_is_allowed_only_with_the_explicit_dev_flag(monkeypatch):
    _with(monkeypatch, jwt_secret_key="", allow_ephemeral_jwt_secret=True)
    auth.validate_auth_config()  # no exception


def test_short_secret_is_rejected(monkeypatch):
    _with(monkeypatch, jwt_secret_key="too-short", allow_ephemeral_jwt_secret=False)
    with pytest.raises(RuntimeError, match="too short"):
        auth.validate_auth_config()


def test_short_secret_is_rejected_even_with_the_dev_flag(monkeypatch):
    """The flag excuses having NO secret, not a weak one."""
    _with(monkeypatch, jwt_secret_key="too-short", allow_ephemeral_jwt_secret=True)
    with pytest.raises(RuntimeError, match="too short"):
        auth.validate_auth_config()


def test_a_real_secret_passes(monkeypatch):
    _with(monkeypatch, jwt_secret_key="x" * 64, allow_ephemeral_jwt_secret=False)
    auth.validate_auth_config()


def test_importing_auth_does_not_create_a_signing_key():
    """The random per-process key used to be made at import time, so any process
    importing app.auth (worker, scripts) could sign tokens nobody else could verify."""
    assert not hasattr(auth, "_JWT_SECRET_KEY")


def test_signing_without_a_secret_raises(monkeypatch):
    _with(monkeypatch, jwt_secret_key="", allow_ephemeral_jwt_secret=False)
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY is not set"):
        auth._signing_key()


def test_configured_secret_is_the_signing_key(monkeypatch):
    _with(monkeypatch, jwt_secret_key="k" * 40, allow_ephemeral_jwt_secret=False)
    assert auth._signing_key() == "k" * 40


def test_ephemeral_key_is_only_made_with_the_dev_flag_and_is_stable(monkeypatch):
    monkeypatch.setattr(auth, "_ephemeral_key", None)
    _with(monkeypatch, jwt_secret_key="", allow_ephemeral_jwt_secret=True)
    first = auth._signing_key()
    assert len(first) >= auth.MIN_JWT_SECRET_LENGTH
    assert auth._signing_key() == first


def test_token_roundtrip_uses_the_configured_secret(monkeypatch):
    from types import SimpleNamespace

    _with(monkeypatch, jwt_secret_key="r" * 40, allow_ephemeral_jwt_secret=False)
    monkeypatch.setattr(auth.token_revocation, "is_revoked", lambda *a, **k: False)
    user = SimpleNamespace(id="u1", email="a@b.co", role="user")
    principal = auth._decode_token(auth.create_access_token(user))
    assert principal is not None and principal.id == "u1"

    _with(monkeypatch, jwt_secret_key="o" * 40, allow_ephemeral_jwt_secret=False)
    assert auth._decode_token(auth.create_access_token(user)) is not None  # signed with the new key
