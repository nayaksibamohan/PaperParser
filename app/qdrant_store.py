"""Qdrant collection lifecycle and idempotent point storage.

Two production gaps this closes versus the original worker:
1. Point IDs were random UUID4s, so reprocessing the same PDF (retry,
   re-upload, redeploy) duplicated every chunk forever. IDs here are
   deterministic (UUID5 of filename+chunk content), so upserting the same
   content again overwrites the same point instead of duplicating it.
2. There was no way to remove stale vectors when a paper is deleted or
   replaced with a new version. `delete_points_for_file` handles that.
"""

import uuid
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    KeywordIndexParams,
    MatchValue,
    PointIdsList,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from app.config import settings
from app.logging_config import get_logger
from app.retry import qdrant_retry

logger = get_logger(__name__)

_STAGING_COLLECTION_SUFFIX = "_staging"

RELATIONAL_PAYLOAD_FIELDS = ["tools", "technologies", "strategies", "parent_id", "filename", "page_number"]


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    warn_if_insecure_transport()
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)


def warn_if_insecure_transport() -> None:
    """Neither TLS termination nor Qdrant's own auth can be provisioned from
    inside this application (they're deployment/infra decisions - a reverse
    proxy or Qdrant Cloud's managed TLS, real certificates, a non-default
    QDRANT_API_KEY), but a plaintext production connection shouldn't pass
    silently either. Logs once per process (via lru_cache on the caller)
    rather than failing startup - this codebase's local/dev docker-compose
    setup is cleartext by design (see docker-compose.yml's qdrant service
    comment), so hard-failing here would break the default dev workflow.
    """
    if not settings.qdrant_url.startswith("https://"):
        logger.warning(
            "qdrant_connection_not_encrypted_in_transit",
            extra={"qdrant_url": settings.qdrant_url},
        )


@qdrant_retry()
def ensure_collection(client: QdrantClient, collection_name: str) -> None:
    try:
        client.get_collection(collection_name=collection_name)
        logger.info("collection_found", extra={"collection": collection_name})
        return
    except Exception:
        pass

    logger.info("creating_collection", extra={"collection": collection_name})
    client.create_collection(
        collection_name=collection_name,
        vectors_config={"text-dense": VectorParams(size=settings.openai_embedding_dim, distance=Distance.COSINE)},
        sparse_vectors_config={"text-sparse": SparseVectorParams()},
    )
    for field_name in RELATIONAL_PAYLOAD_FIELDS:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=KeywordIndexParams(type="keyword"),
        )
        logger.info("payload_index_created", extra={"field": field_name})


def deterministic_point_id(filename: str, child_id_seed: str) -> str:
    """UUID5 derived from the paper filename + a stable per-chunk seed
    (parent index, child index, and a hash of the chunk text), so the same
    logical chunk always maps to the same point ID across reprocessing runs.
    """
    namespace = uuid.UUID(settings.qdrant_id_namespace)
    return str(uuid.uuid5(namespace, f"{filename}::{child_id_seed}"))


@qdrant_retry()
def delete_points_for_file(client: QdrantClient, collection_name: str, filename: str) -> None:
    """Removes all existing points for a filename before reindexing it, so a
    changed document (fewer/renumbered chunks) doesn't leave orphaned stale
    vectors behind alongside the fresh ones.
    """
    client.delete(
        collection_name=collection_name,
        points_selector=FilterSelector(
            filter=Filter(must=[FieldCondition(key="filename", match=MatchValue(value=filename))])
        ),
    )
    logger.info("deleted_existing_points_for_file", extra={"paper_filename": filename})


@qdrant_retry()
def upsert_points(client: QdrantClient, collection_name: str, points: list[PointStruct]) -> None:
    if not points:
        return
    client.upsert(collection_name=collection_name, points=points)
    logger.info("points_upserted", extra={"count": len(points), "collection": collection_name})


def staging_collection_name(production_collection: str) -> str:
    return settings.qdrant_staging_collection or f"{production_collection}{_STAGING_COLLECTION_SUFFIX}"


class StagingPromotionError(Exception):
    """Raised when points written to the staging collection can't be
    verified before promotion - worker.py's existing exception handling
    (per-message try/except in _process_record) already marks the document
    STATUS_FAILED and leaves the SQS message for redelivery on any
    exception, so this deliberately doesn't need its own recovery path.
    """


def promote_points(
    client: QdrantClient, staging_collection: str, production_collection: str, points: list[PointStruct]
) -> None:
    """Upserts to a staging collection first, verifies every point actually
    landed (retrieved back by id), and only then upserts the same points to
    the production collection that /ask and /search actually query -
    catching a partial or corrupted write before it ever reaches serving
    traffic, instead of promoting straight to production and finding out
    later. Successfully-promoted points are removed from staging afterward
    so it stays a small scratch space, not a second permanent copy of the
    index.

    Raises StagingPromotionError (never touching production) if verification
    fails, rather than silently promoting an incomplete write.
    """
    if not points:
        return

    ensure_collection(client, staging_collection)
    upsert_points(client, staging_collection, points)

    point_ids = [point.id for point in points]
    retrieved = client.retrieve(
        collection_name=staging_collection, ids=point_ids, with_payload=False, with_vectors=False
    )
    if len(retrieved) != len(point_ids):
        raise StagingPromotionError(
            f"Staging verification failed for '{staging_collection}': expected {len(point_ids)} points, "
            f"found {len(retrieved)}"
        )

    ensure_collection(client, production_collection)
    upsert_points(client, production_collection, points)
    logger.info(
        "points_promoted_from_staging",
        extra={"count": len(points), "staging": staging_collection, "production": production_collection},
    )

    client.delete(collection_name=staging_collection, points_selector=PointIdsList(points=point_ids))


def build_point(point_id: str, dense_vector: list[float], sparse_vector: SparseVector, payload: dict) -> PointStruct:
    return PointStruct(
        id=point_id,
        vector={"text-dense": dense_vector, "text-sparse": sparse_vector},
        payload=payload,
    )
