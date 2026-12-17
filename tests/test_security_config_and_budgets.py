"""Startup security validation, *_FILE secrets, CORS, cost budgets, admin controls."""

import dataclasses
import importlib
from types import SimpleNamespace

import fakeredis
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import api
from app import config, cost_budget, redis_client, security_config, token_revocation
from app.auth import Principal, create_access_token
from app.cost_tracking import record_cost
from app.models import CallCost
from app.trace_context import bind_trace_id
from app.users import create_user
from tests.conftest import reset_app_db


def _s(**kw):
    base = dataclasses.replace(
        config.settings,
        app_env="production",
        frontend_origin="https://app.example.com",
        refresh_cookie_secure=True,
        refresh_cookie_samesite="strict",
        refresh_cookie_path="/auth",
        postgres_password="a-long-random-password",
        openai_api_key="sk-test",
        allow_ephemeral_jwt_secret=False,
        stub_externals=False,
    )
    return dataclasses.replace(base, **kw)


# --- security_config --------------------------------------------------------


def test_good_production_config_has_no_problems():
    assert security_config.security_config_problems(_s()) == []
    security_config.validate_secrets(_s())


@pytest.mark.parametrize(
    "override,fragment",
    [
        ({"postgres_password": "changeme"}, "POSTGRES_PASSWORD"),
        ({"postgres_password": "short"}, "POSTGRES_PASSWORD"),
        ({"openai_api_key": ""}, "OPENAI_API_KEY"),
        ({"allow_ephemeral_jwt_secret": True}, "EPHEMERAL"),
        ({"stub_externals": True}, "STUB_EXTERNALS"),
        ({"refresh_cookie_secure": False}, "Secure"),
        ({"frontend_origin": "http://app.example.com"}, "http"),
    ],
)
def test_production_rejects_insecure_settings(override, fragment):
    problems = security_config.security_config_problems(_s(**override))
    assert any(fragment in p for p in problems), problems
    with pytest.raises(RuntimeError):
        security_config.validate_secrets(_s(**override))


def test_wildcard_origin_is_fatal_even_in_dev():
    dev = _s(app_env="dev", frontend_origin="*")
    assert security_config.security_config_problems(dev)
    with pytest.raises(RuntimeError):
        security_config.validate_secrets(dev)


def test_samesite_none_requires_secure_even_in_dev():
    dev = _s(app_env="dev", refresh_cookie_samesite="none", refresh_cookie_secure=False)
    assert security_config.security_config_problems(dev)


def test_dev_defaults_are_allowed_in_dev():
    dev = _s(app_env="dev", frontend_origin="http://localhost:5173", postgres_password="changeme", refresh_cookie_secure=False)
    assert security_config.security_config_problems(dev) == []


# --- *_FILE secrets ---------------------------------------------------------


def test_secret_file_wins_over_plain_env(monkeypatch, tmp_path):
    f = tmp_path / "s"
    f.write_text("from-file\n")
    monkeypatch.setenv("PP_TEST_SECRET", "from-env")
    monkeypatch.setenv("PP_TEST_SECRET_FILE", str(f))
    assert config._secret("PP_TEST_SECRET") == "from-file"


def test_secret_falls_back_to_env_and_default(monkeypatch):
    monkeypatch.delenv("PP_TEST_SECRET_FILE", raising=False)
    monkeypatch.setenv("PP_TEST_SECRET", "plain")
    assert config._secret("PP_TEST_SECRET") == "plain"
    monkeypatch.delenv("PP_TEST_SECRET")
    assert config._secret("PP_TEST_SECRET", "dflt") == "dflt"


def test_unreadable_secret_file_is_a_hard_error(monkeypatch, tmp_path):
    monkeypatch.setenv("PP_TEST_SECRET_FILE", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError):
        config._secret("PP_TEST_SECRET")


def test_changeme_default_only_in_dev(monkeypatch):
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)
    monkeypatch.delenv("POSTGRES_PASSWORD_FILE", raising=False)
    monkeypatch.setenv("APP_ENV", "production")
    assert config.Settings().postgres_password in ("", None)
    monkeypatch.setenv("APP_ENV", "dev")
    assert config.Settings().postgres_password == "changeme"


# --- CORS -------------------------------------------------------------------


def test_cors_allows_only_configured_origin_and_methods():
    client = TestClient(api.app)
    ok = client.options(
        "/auth/login",
        headers={
            "Origin": api.settings.frontend_origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert ok.headers.get("access-control-allow-origin") == api.settings.frontend_origin
    assert ok.headers.get("access-control-allow-credentials") == "true"
    evil = client.options(
        "/auth/login", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"}
    )
    assert "access-control-allow-origin" not in evil.headers
    put = client.options(
        "/auth/login",
        headers={"Origin": api.settings.frontend_origin, "Access-Control-Request-Method": "PUT"},
    )
    assert put.status_code == 400  # PUT not in the allow-list


# --- budgets ----------------------------------------------------------------


@pytest.fixture
def budget(monkeypatch):
    reset_app_db()
    redis_client.reset_for_tests()
    cost_budget.reset_for_tests()
    monkeypatch.setattr(
        cost_budget,
        "settings",
        dataclasses.replace(
            cost_budget.settings,
            user_daily_budget_usd=1.0,
            user_monthly_budget_usd=3.0,
            global_daily_budget_usd=0,
            llm_kill_switch=False,
        ),
    )
    yield
    redis_client.reset_for_tests()
    cost_budget.reset_for_tests()


def _spend(user_id, usd, model="gpt-4o-mini"):
    from app.cost_tracking import _persist_call_cost

    with bind_trace_id("t-" + user_id, user_id=user_id):
        _persist_call_cost("chat", model, 10, 10, usd)
        cost_budget.add_spend(user_id, usd)


def _p(uid):
    return Principal(id=uid, email=f"{uid}@x.com", role="user")


def test_under_budget_passes(budget):
    _spend("b1", 0.5)
    cost_budget.enforce_budget(_p("b1"))


def test_daily_limit_is_429_with_retry_after(budget):
    _spend("b2", 1.0)
    with pytest.raises(HTTPException) as exc:
        cost_budget.enforce_budget(_p("b2"))
    assert exc.value.status_code == 429
    assert int(exc.value.headers["Retry-After"]) >= 1


def test_budgets_are_per_user(budget):
    _spend("b3", 5.0)
    cost_budget.enforce_budget(_p("someone-else"))


def test_monthly_limit(budget, monkeypatch):
    monkeypatch.setattr(cost_budget, "settings", dataclasses.replace(cost_budget.settings, user_daily_budget_usd=0))
    _spend("b4", 3.0)
    with pytest.raises(HTTPException) as exc:
        cost_budget.enforce_budget(_p("b4"))
    assert exc.value.status_code == 429 and "Monthly" in exc.value.detail


def test_global_ceiling_is_503(budget, monkeypatch):
    monkeypatch.setattr(cost_budget, "settings", dataclasses.replace(cost_budget.settings, global_daily_budget_usd=2.0))
    _spend("g1", 1.0)
    _spend("g2", 1.0)
    with pytest.raises(HTTPException) as exc:
        cost_budget.enforce_budget(_p("g3"))
    assert exc.value.status_code == 503


def test_kill_switch_runtime_and_env(budget, monkeypatch):
    cost_budget.set_kill_switch(True)
    with pytest.raises(HTTPException) as exc:
        cost_budget.enforce_budget(_p("k1"))
    assert exc.value.status_code == 503
    cost_budget.set_kill_switch(False)
    cost_budget.enforce_budget(_p("k1"))
    monkeypatch.setattr(cost_budget, "settings", dataclasses.replace(cost_budget.settings, llm_kill_switch=True))
    with pytest.raises(HTTPException):
        cost_budget.enforce_budget(_p("k1"))


def test_zero_disables_limits(budget, monkeypatch):
    monkeypatch.setattr(
        cost_budget, "settings", dataclasses.replace(cost_budget.settings, user_daily_budget_usd=0, user_monthly_budget_usd=0)
    )
    _spend("z1", 1000.0)
    cost_budget.enforce_budget(_p("z1"))


def test_record_cost_attributes_spend_to_bound_user(budget):
    with bind_trace_id("trace-attr", user_id="attr-user"):
        record_cost("chat", "gpt-4o-mini", 1000, 1000)
    from app.db import get_session

    with get_session() as session:
        owners = {c.user_id for c in session.query(CallCost).all()}
    assert owners == {"attr-user"}


def test_redis_counter_tracks_new_spend_without_hitting_db(budget, monkeypatch):
    server = fakeredis.FakeServer()
    monkeypatch.setattr(redis_client, "settings", dataclasses.replace(redis_client.settings, redis_url="redis://fake/0"))
    monkeypatch.setattr(redis_client, "_build_client", lambda url: fakeredis.FakeRedis(server=server, decode_responses=True))
    redis_client.reset_for_tests()
    cost_budget.reset_for_tests()
    cost_budget.enforce_budget(_p("r1"))  # seeds the counter from Postgres (0)
    _spend("r1", 1.0)  # add_spend bumps the existing counter
    with pytest.raises(HTTPException):
        cost_budget.enforce_budget(_p("r1"))
    # the kill switch is shared through Redis too
    cost_budget.set_kill_switch(True)
    cost_budget._local_kill_switch = False
    assert cost_budget.kill_switch_active()


def test_budget_exhausted_now_reads_user_from_context(budget):
    _spend("ctx", 1.0)
    assert cost_budget.budget_exhausted_now() is None  # no user bound
    with bind_trace_id("x", user_id="ctx"):
        assert cost_budget.budget_exhausted_now() is not None


# --- endpoints --------------------------------------------------------------


@pytest.fixture
def http(monkeypatch, budget):
    monkeypatch.setattr(api, "settings", dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None))
    token_revocation.reset_for_tests()
    return TestClient(api.app)


def _hdr(uid, role="user"):
    u = SimpleNamespace(id=uid, email=f"{uid}@example.com", role=role)
    return {"Authorization": f"Bearer {create_access_token(u)}"}


def test_me_usage_reports_spend_and_limits(http):
    _spend("use1", 0.25)
    body = http.get("/auth/me/usage", headers=_hdr("use1")).json()
    assert body["spent_today_usd"] == pytest.approx(0.25)
    assert body["daily_limit_usd"] == 1.0 and body["monthly_limit_usd"] == 3.0


def test_search_is_refused_when_over_budget(http):
    _spend("over1", 1.0)
    response = http.post("/search", json={"query": "anything", "user_group_id": "ug", "document_group_id": "dg"}, headers=_hdr("over1"))
    assert response.status_code == 429
    assert "Retry-After" in response.headers


def test_admin_kill_switch_endpoints(http):
    assert http.put("/admin/llm-kill-switch", json={"enabled": True}, headers=_hdr("u", "user")).status_code == 403
    admin = _hdr("adm", "admin")
    assert http.put("/admin/llm-kill-switch", json={"enabled": True}, headers=admin).json()["enabled"] is True
    assert http.post("/search", json={"query": "q", "user_group_id": "ug", "document_group_id": "dg"}, headers=_hdr("anyone")).status_code == 503
    assert http.put("/admin/llm-kill-switch", json={"enabled": False}, headers=admin).json()["enabled"] is False
    assert http.get("/admin/llm-kill-switch", headers=admin).json()["enabled"] is False


def test_admin_revoke_sessions(http):
    target = create_user("victim@example.com", "password123")
    session = http.post("/auth/login", json={"email": "victim@example.com", "password": "password123"}).json()
    token = {"Authorization": f"Bearer {session['access_token']}"}
    assert http.get("/auth/me", headers=token).status_code == 200
    assert http.post(f"/admin/users/{target.id}/revoke-sessions", headers=_hdr("u", "user")).status_code == 403
    assert http.post(f"/admin/users/{target.id}/revoke-sessions", headers=_hdr("adm", "admin")).status_code == 204
    assert http.get("/auth/me", headers=token).status_code == 401
    assert http.post("/auth/refresh").status_code == 401
    assert http.post("/admin/users/nope/revoke-sessions", headers=_hdr("adm", "admin")).status_code == 404
