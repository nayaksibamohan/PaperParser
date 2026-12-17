"""/healthz (liveness) and /readyz (readiness) on the real FastAPI app, plus the
startup gate that makes a replica without a JWT secret refuse to start.

The TestClient is used WITHOUT `with`, so FastAPI's startup hooks (which load
the reranker and SPLADE models) do not run; the tests flip app.state.ready
themselves.
"""

import asyncio
import dataclasses

import anyio.to_thread
import pytest
from fastapi.testclient import TestClient

import api
from app import auth, concurrency


class _Session:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, statement):
        return 1


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api.app.state, "ready", True, raising=False)
    monkeypatch.setattr(api, "get_session", lambda: _Session())
    monkeypatch.setattr(api, "get_qdrant_client", lambda: object_with_collection())
    monkeypatch.setattr(api.redis_client, "ping", lambda: None)  # Redis not configured
    return TestClient(api.app)


class object_with_collection:
    def get_collection(self, collection_name):
        return {"name": collection_name}


def test_healthz_depends_on_nothing(monkeypatch):
    monkeypatch.setattr(api.app.state, "ready", False, raising=False)  # not even ready
    response = TestClient(api.app).get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readyz_is_503_until_startup_has_finished(monkeypatch):
    monkeypatch.setattr(api.app.state, "ready", False, raising=False)
    response = TestClient(api.app).get("/readyz")
    assert response.status_code == 503
    assert response.json()["status"] == "starting"


def test_readyz_ok_when_postgres_and_qdrant_answer(client):
    response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json()["checks"] == {"postgres": "ok", "qdrant": "ok", "redis": "not_configured"}


def test_readyz_503_when_postgres_is_down(client, monkeypatch):
    class Broken(_Session):
        def execute(self, statement):
            raise RuntimeError("connection refused")

    monkeypatch.setattr(api, "get_session", lambda: Broken())
    response = client.get("/readyz")
    assert response.status_code == 503
    assert response.json()["checks"]["postgres"].startswith("error")


def test_readyz_503_when_qdrant_is_down(client, monkeypatch):
    def down():
        raise RuntimeError("qdrant unreachable")

    monkeypatch.setattr(api, "get_qdrant_client", down)
    response = client.get("/readyz")
    assert response.status_code == 503
    assert response.json()["checks"]["qdrant"].startswith("error")


def test_redis_down_degrades_readiness_info_but_does_not_fail_it(client, monkeypatch):
    """The API runs without Redis (per-process cache and rate limit), so a Redis
    outage must not make the load balancer pull every replica out of rotation."""
    monkeypatch.setattr(api.redis_client, "ping", lambda: False)
    response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json()["checks"]["redis"] == "unavailable"


def test_probes_are_not_counted_as_traffic():
    from app import http_metrics

    assert {"/healthz", "/readyz"} <= http_metrics._UNMEASURED_PATHS


def test_startup_refuses_without_a_jwt_secret(monkeypatch):
    monkeypatch.setattr(
        auth, "settings", dataclasses.replace(auth.settings, jwt_secret_key="", allow_ephemeral_jwt_secret=False)
    )
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        asyncio.run(api.configure_runtime())


def test_startup_sizes_the_thread_pool(monkeypatch):
    monkeypatch.setattr(auth, "settings", dataclasses.replace(auth.settings, jwt_secret_key="s" * 40))
    monkeypatch.setattr(concurrency, "settings", dataclasses.replace(concurrency.settings, api_threadpool_size=64))

    async def run():
        await api.configure_runtime()
        return anyio.to_thread.current_default_thread_limiter().total_tokens

    assert asyncio.run(run()) == 64
