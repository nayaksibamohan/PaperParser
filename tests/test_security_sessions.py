"""Refresh-token sessions, revocation, login throttling, CSRF and cookie flags."""

import dataclasses
import time

import fakeredis
import pytest
from fastapi.testclient import TestClient

import api
from app import login_throttle, redis_client, refresh_tokens, token_revocation
from app.auth import create_access_token
from app.routers import auth as auth_router
from app.users import create_user, update_user
from tests.conftest import reset_app_db

ORIGIN = "http://localhost:5173"


@pytest.fixture
def client(monkeypatch):
    reset_app_db()
    monkeypatch.setattr(api, "settings", dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None))
    monkeypatch.setattr(
        auth_router, "settings", dataclasses.replace(auth_router.settings, frontend_origin=ORIGIN)
    )
    token_revocation.reset_for_tests()
    login_throttle.reset_for_tests()
    yield TestClient(api.app)
    token_revocation.reset_for_tests()
    login_throttle.reset_for_tests()


def _login(client, email="u@example.com", password="password123"):
    return client.post("/auth/login", json={"email": email, "password": password})


def _bearer(body):
    return {"Authorization": f"Bearer {body['access_token']}"}


@pytest.fixture
def user(client):
    return create_user("u@example.com", "password123")


def test_login_returns_short_token_and_sets_hardened_cookie(client, user):
    response = _login(client)
    assert response.status_code == 200
    body = response.json()
    assert body["expires_in"] == 15 * 60
    cookie = response.headers["set-cookie"].lower()
    assert "pp_refresh=" in cookie
    assert "httponly" in cookie
    assert "samesite=strict" in cookie
    assert "path=/auth" in cookie


def test_refresh_rotates_cookie_and_returns_working_token(client, user):
    login = _login(client)
    old_cookie = client.cookies.get("pp_refresh")
    response = client.post("/auth/refresh")
    assert response.status_code == 200
    assert client.cookies.get("pp_refresh") != old_cookie
    me = client.get("/auth/me", headers=_bearer(response.json()))
    assert me.status_code == 200 and me.json()["email"] == "u@example.com"
    assert login.json()["access_token"] != response.json()["access_token"]


def test_refresh_without_cookie_is_401(client, user):
    assert client.post("/auth/refresh").status_code == 401


def test_replayed_refresh_token_revokes_the_whole_session(client, user):
    _login(client)
    stolen = client.cookies.get("pp_refresh")
    assert client.post("/auth/refresh").status_code == 200  # legitimate rotation
    legit_new = client.cookies.get("pp_refresh")

    time.sleep(0.05)
    # Attacker replays the old token after the grace window.
    attacker = TestClient(api.app)
    attacker.cookies.set("pp_refresh", stolen, path="/auth")
    import app.refresh_tokens as rt

    rt_settings = dataclasses.replace(rt.settings, refresh_reuse_grace_s=0)
    from _pytest.monkeypatch import MonkeyPatch

    with MonkeyPatch.context() as mp:
        mp.setattr(rt, "settings", rt_settings)
        assert attacker.post("/auth/refresh").status_code == 401
        # ... and the victim's newest token died with the family.
        client.cookies.set("pp_refresh", legit_new, path="/auth")
        assert client.post("/auth/refresh").status_code == 401


def test_two_tab_race_inside_grace_window_does_not_kill_session(client, user):
    _login(client)
    first_cookie = client.cookies.get("pp_refresh")
    assert client.post("/auth/refresh").status_code == 200
    # Second tab still holds the previous cookie and refreshes immediately.
    tab2 = TestClient(api.app)
    tab2.cookies.set("pp_refresh", first_cookie, path="/auth")
    response = tab2.post("/auth/refresh")
    assert response.status_code == 401
    assert "pp_refresh" not in response.headers.get("set-cookie", "")  # cookie NOT cleared
    # The session itself survives: the first tab's newest cookie still works.
    assert client.post("/auth/refresh").status_code == 200


def test_logout_revokes_refresh_and_access_token(client, user):
    body = _login(client).json()
    assert client.post("/auth/logout", headers=_bearer(body)).status_code == 204
    assert client.post("/auth/refresh").status_code == 401
    assert client.get("/auth/me", headers=_bearer(body)).status_code == 401


def test_logout_works_with_cookie_only(client, user):
    _login(client)
    assert client.post("/auth/logout").status_code == 204
    assert client.post("/auth/refresh").status_code == 401


def test_logout_all_kills_every_session(client, user):
    first = _login(client).json()
    other = TestClient(api.app)
    second = _login(other).json()
    assert client.post("/auth/logout-all", headers=_bearer(first)).status_code == 204
    assert other.post("/auth/refresh").status_code == 401
    assert other.get("/auth/me", headers=_bearer(second)).status_code == 401


def test_deactivating_a_user_revokes_sessions(client, user):
    body = _login(client).json()
    update_user(user.id, is_active=False)
    assert client.get("/auth/me", headers=_bearer(body)).status_code == 401
    assert client.post("/auth/refresh").status_code == 401


def test_cross_origin_refresh_and_logout_refused(client, user):
    _login(client)
    assert client.post("/auth/refresh", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/auth/logout", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/auth/refresh", headers={"Origin": ORIGIN}).status_code == 200


def test_refresh_token_is_stored_only_as_a_hash(client, user):
    _login(client)
    plaintext = client.cookies.get("pp_refresh")
    from app.db import get_session
    from app.models import RefreshToken

    with get_session() as session:
        hashes = [row.token_hash for row in session.query(RefreshToken).all()]
    assert len(hashes) == 1
    assert hashes[0] != plaintext
    assert hashes[0] == refresh_tokens.hash_token(plaintext)


# --- revocation store -------------------------------------------------------


@pytest.fixture
def fake_redis(monkeypatch):
    server = fakeredis.FakeServer()
    patched = dataclasses.replace(redis_client.settings, redis_url="redis://fake:6379/0")
    monkeypatch.setattr(redis_client, "settings", patched)
    monkeypatch.setattr(redis_client, "_build_client", lambda url: fakeredis.FakeRedis(server=server, decode_responses=True))
    redis_client.reset_for_tests()
    token_revocation.reset_for_tests()
    yield server
    redis_client.reset_for_tests()
    token_revocation.reset_for_tests()


def test_revoked_session_is_visible_to_another_replica_via_redis(fake_redis):
    token_revocation.revoke_session("sid-1")
    # Simulate a second replica: empty in-process denylist, same Redis.
    token_revocation._local.clear() if hasattr(token_revocation._local, "clear") else None
    assert token_revocation.is_revoked("sid-1", "u1", int(time.time() * 1000))
    assert not token_revocation.is_revoked("sid-2", "u1", int(time.time() * 1000))


def test_user_cutoff_revokes_only_older_tokens(fake_redis):
    old = int(time.time() * 1000) - 5
    token_revocation.revoke_user_tokens("u1")
    time.sleep(0.01)
    new = int(time.time() * 1000)
    assert token_revocation.is_revoked(None, "u1", old)
    assert not token_revocation.is_revoked(None, "u1", new)


def test_revocation_works_without_redis_in_process():
    redis_client.reset_for_tests()
    token_revocation.reset_for_tests()
    token_revocation.revoke_session("sid-x")
    assert token_revocation.is_revoked("sid-x", "u", int(time.time() * 1000))


# --- login throttle ---------------------------------------------------------


def _throttle_settings(monkeypatch, **kw):
    monkeypatch.setattr(login_throttle, "settings", dataclasses.replace(login_throttle.settings, **kw))


def test_per_account_throttle_blocks_with_retry_after_and_success_resets(client, user, monkeypatch):
    _throttle_settings(monkeypatch, login_max_failures_per_email=3, login_max_failures_per_ip=100)
    for _ in range(3):
        assert _login(client, password="wrong-password").status_code == 401
    blocked = _login(client, password="password123")  # even the right password is refused
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1

    login_throttle.reset_for_tests()
    assert _login(client, password="wrong-password").status_code == 401
    assert _login(client).status_code == 200
    # success cleared the account's counter
    for _ in range(2):
        assert _login(client, password="wrong-password").status_code == 401
    assert _login(client).status_code == 200


def test_per_ip_throttle_spans_accounts(client, user, monkeypatch):
    _throttle_settings(monkeypatch, login_max_failures_per_email=100, login_max_failures_per_ip=3)
    for i in range(3):
        assert _login(client, email=f"nobody{i}@example.com", password="x" * 12).status_code == 401
    assert _login(client, email="another@example.com", password="x" * 12).status_code == 429


def test_unknown_user_still_verifies_a_password_hash(monkeypatch):
    from app import users

    calls = []
    real = users.verify_password
    monkeypatch.setattr(users, "verify_password", lambda p, h: calls.append(h) or real(p, h))
    reset_app_db()
    assert users.authenticate_user("ghost@example.com", "whatever-123") is None
    assert len(calls) == 1  # work was done, so timing does not reveal the account is unknown


# --- client ip --------------------------------------------------------------


def test_client_ip_ignores_forwarded_header_unless_proxies_trusted(monkeypatch):
    from types import SimpleNamespace

    from app import client_ip as mod

    req = SimpleNamespace(client=SimpleNamespace(host="10.0.0.9"), headers={"x-forwarded-for": "1.2.3.4, 5.6.7.8"})
    monkeypatch.setattr(mod, "settings", dataclasses.replace(mod.settings, trusted_proxy_count=0))
    assert mod.client_ip(req) == "10.0.0.9"
    monkeypatch.setattr(mod, "settings", dataclasses.replace(mod.settings, trusted_proxy_count=1))
    assert mod.client_ip(req) == "5.6.7.8"
    monkeypatch.setattr(mod, "settings", dataclasses.replace(mod.settings, trusted_proxy_count=2))
    assert mod.client_ip(req) == "1.2.3.4"
