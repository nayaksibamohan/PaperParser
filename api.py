"""Composition root: builds the FastAPI app and wires in every route
module under app/routers/ - see each router's own docstring for what it
covers. Startup, CORS, and /metrics live here since they're app-wide
concerns, not any one router's.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.responses import Response

from app.config import settings
from app.db import init_db
from app.document_groups import get_or_create_default_document_group
from app.logging_config import get_logger
from app.metrics import start_metrics_server
from app.qdrant_store import ensure_collection, get_qdrant_client
from app.retrieval import get_sparse_provider
from app.reranker import get_reranker
from app.routers import admin, auth, document_groups, documents, feedback, query, sessions, user_groups

logger = get_logger(__name__)
app = FastAPI(title="PaperParser Query API", version="1.0.0")

# The React frontend (web/) is a separately built and deployed module - its
# own container, talking to this API only over HTTP/JSON/SSE, never a
# same-origin static mount - so cross-origin requests from it are the normal
# case in every environment, not just local dev.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(query.router)
app.include_router(sessions.router)
app.include_router(feedback.router)
app.include_router(admin.router)
app.include_router(user_groups.router)
app.include_router(document_groups.router)


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    get_or_create_default_document_group()
    client = get_qdrant_client()
    ensure_collection(client, settings.qdrant_collection)
    if settings.enable_metrics_server:
        start_metrics_server(settings.metrics_port)
    # Load the SPLADE query model now. It used to load lazily on the first
    # question, which downloaded/loaded it silently while the UI sat on "Asking".
    logger.info("preloading_sparse_model")
    get_sparse_provider()
    logger.info("sparse_model_ready")
    get_reranker()
    logger.info("reranker_ready")
    logger.info("api_started")


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host=settings.api_host, port=settings.api_port, reload=False)
