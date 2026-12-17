"""Composition root: builds the FastAPI app and wires in every route
module under app/routers/ - see each router's own docstring for what it
covers. Startup, CORS, and /metrics live here since they're app-wide
concerns, not any one router's.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text
from starlette.responses import JSONResponse, Response

from app import outbox, redis_client, telemetry
from app.auth import validate_auth_config
from app.security_config import validate_secrets
from app.upload_limits import MaxBodySizeMiddleware
from app.concurrency import configure_threadpool, cpu_slots
from app.config import settings
from app.db import get_session, init_db, verify_security_schema
from app.document_groups import get_or_create_default_document_group
from app.http_metrics import STUB_EXTERNALS_ENABLED, HttpMetricsMiddleware
from app.logging_config import get_logger
from app.metrics import start_metrics_server
from app.index_registry import bootstrap_serving_index
from app.qdrant_store import get_qdrant_client
from app.retrieval import get_sparse_provider
from app.reranker import get_reranker
from app.routers import admin, auth, document_groups, documents, feedback, query, sessions, user_groups

logger = get_logger(__name__)
# Before the app exists: the tracer provider must be installed first so the
# instrumentations below pick it up.
telemetry.configure_tracing("paperparser-api")
app = FastAPI(title="PaperParser Query API", version="1.0.0")

# The React frontend (web/) is a separately built and deployed module - its
# own container, talking to this API only over HTTP/JSON/SSE, never a
# same-origin static mount - so cross-origin requests from it are the normal
# case in every environment, not just local dev.
# Refuses an oversized POST /documents before the multipart body is parsed and
# spooled to disk. Added BEFORE CORS so CORS wraps it and the 413 is readable by
# the browser (a response without CORS headers surfaces as an opaque network error).
app.add_middleware(
    MaxBodySizeMiddleware, path="/documents", method="POST", max_body_bytes=lambda: settings.max_upload_bytes
)

# Credentialed CORS (the refresh cookie rides on it) for exactly one origin, and
# only the verbs/headers the SPA really uses - see settings.cors_allow_*.
# validate_secrets() (startup) refuses a wildcard FRONTEND_ORIGIN outright.
# Retry-After is exposed so the UI can say when a 429 budget/rate limit lifts.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin],
    allow_credentials=True,
    allow_methods=list(settings.cors_allow_methods),
    allow_headers=list(settings.cors_allow_headers),
    expose_headers=["Retry-After", "X-Trace-Id"],
    max_age=600,
)

# Outermost of our own middlewares, so it times everything inside it (CORS
# included) and sees the final status code.
app.add_middleware(HttpMetricsMiddleware)

app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(query.router)
app.include_router(sessions.router)
app.include_router(feedback.router)
app.include_router(admin.router)
app.include_router(user_groups.router)
app.include_router(document_groups.router)

# After the routers exist (it adds a span around every route except /metrics).
telemetry.instrument_fastapi(app)


@app.on_event("startup")
async def configure_runtime() -> None:
    """Runs first, inside the event loop, before any model is loaded - so a
    misconfigured replica dies in milliseconds with a clear message instead of
    after minutes of model downloads (or, worse, starts and serves traffic
    that the other replicas then reject).

    - validate_auth_config: every replica must share one JWT secret.
    - validate_secrets: no default DB password / wildcard CORS origin / insecure cookie
      outside dev (app.security_config).
    - configure_threadpool: anyio's limiter can only be reached from the loop.
    """
    validate_auth_config()
    validate_secrets()
    pool_size = configure_threadpool()
    logger.info(
        "api_runtime_configured",
        extra={
            "threadpool_size": pool_size,
            "cpu_slots": cpu_slots(),
            "db_pool_size": settings.db_pool_size,
            "db_max_overflow": settings.db_max_overflow,
        },
    )
    if not redis_client.is_configured():
        # Fine for one replica; with several, the cache, the rate limit and
        # the feedback store would each be per-process (see app.cache).
        logger.warning("redis_not_configured_shared_state_is_per_process")
    elif redis_client.ping() is not True:
        # Not fatal on purpose: the API degrades to per-process state and the
        # breaker keeps it fast (see app.redis_client). Loud, so it is seen.
        logger.error("redis_unreachable_at_startup_running_degraded")
    else:
        logger.info("redis_connected")


@app.on_event("startup")
def on_startup() -> None:
    STUB_EXTERNALS_ENABLED.set(1 if settings.stub_externals else 0)
    init_db()
    verify_security_schema()
    get_or_create_default_document_group()
    client = get_qdrant_client()
    bootstrap_serving_index(client)
    if settings.enable_metrics_server:
        start_metrics_server(settings.metrics_port)
    # Load the SPLADE query model now. It used to load lazily on the first
    # question, which downloaded/loaded it silently while the UI sat on "Asking".
    logger.info("preloading_sparse_model")
    get_sparse_provider()
    logger.info("sparse_model_ready")
    get_reranker()
    logger.info("reranker_ready")
    if settings.outbox_runner_enabled:
        # Cleanup owed by deletes (app.outbox) is applied by the workers too,
        # but the API must not depend on one being up: with workers scaled
        # down to zero, deleted papers would otherwise stay searchable.
        app.state.outbox_runner = outbox.make_runner().start()
    app.state.ready = True
    logger.info("api_started")


@app.on_event("shutdown")
def on_shutdown() -> None:
    runner = getattr(app.state, "outbox_runner", None)
    if runner is not None:
        runner.stop()


@app.get("/healthz")
async def healthz():
    """Liveness: the process is up and its event loop is answering. Depends on
    nothing (no database, no Qdrant, no thread pool) on purpose - an orchestrator
    that restarts a replica because Postgres blipped turns a brief outage into a
    fleet-wide restart storm."""
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    """Readiness, for the load balancer and the compose healthcheck: 503 until
    startup (models loaded) has finished, and again whenever Postgres or Qdrant
    can't be reached - a replica that can't answer queries should be taken out
    of rotation, not restarted. Redis is reported but never fails readiness:
    the API runs degraded without it (per-process cache and rate limit)."""
    if not getattr(app.state, "ready", False):
        return JSONResponse(status_code=503, content={"status": "starting"})

    checks: dict[str, str] = {}
    try:
        with get_session() as session:
            session.execute(text("SELECT 1"))
        checks["postgres"] = "ok"
    except Exception as exc:
        checks["postgres"] = f"error: {exc.__class__.__name__}"
    try:
        get_qdrant_client().get_collection(collection_name=settings.qdrant_collection)
        checks["qdrant"] = "ok"
    except Exception as exc:
        checks["qdrant"] = f"error: {exc.__class__.__name__}"

    redis_state = redis_client.ping()
    checks["redis"] = "not_configured" if redis_state is None else ("ok" if redis_state else "unavailable")

    ready = checks["postgres"] == "ok" and checks["qdrant"] == "ok"
    return JSONResponse(status_code=200 if ready else 503, content={"status": "ok" if ready else "unavailable", "checks": checks})


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host=settings.api_host, port=settings.api_port, reload=False)
