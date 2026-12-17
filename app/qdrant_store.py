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
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterator

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    HnswConfigDiff,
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

# Payload field every point of a schema-2 index carries, indexed as Qdrant's
# multitenancy "tenant" key (groups a Document Group's vectors together on
# disk). A query filters on this instead of on a list of filenames.
TENANT_FIELD = "document_group_id"
LEGACY_SCHEMA_VERSION = 1
GROUP_FILTER_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class IndexSpec:
    """Everything needed to create, write to, or query one physical Qdrant
    collection consistently: the models its vectors were built with (a query
    must be embedded with the SAME models) and its payload layout."""

    collection_name: str
    embedding_model: str
    embedding_dim: int
    sparse_model: str
    payload_schema_version: int = GROUP_FILTER_SCHEMA_VERSION

    @property
    def supports_group_filter(self) -> bool:
        return self.payload_schema_version >= GROUP_FILTER_SCHEMA_VERSION

    @property
    def dense_key(self) -> tuple[str, int]:
        return (self.embedding_model, self.embedding_dim)


def default_index_spec(collection_name: str, payload_schema_version: int = LEGACY_SCHEMA_VERSION) -> IndexSpec:
    """The spec of a collection nothing is registered for (a collection
    created before index versions existed): the configured models, legacy
    payload layout - i.e. exactly what the application did before."""
    return IndexSpec(
        collection_name=collection_name,
        embedding_model=settings.openai_embedding_model,
        embedding_dim=settings.openai_embedding_dim,
        sparse_model=settings.qdrant_sparse_model,
        payload_schema_version=payload_schema_version,
    )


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
def ensure_collection(client: QdrantClient, collection_name: str, spec: IndexSpec | None = None) -> None:
    """Creates the collection if missing. Without a `spec` it gets the legacy
    layout (configured dim, no tenant index) - what every caller got before
    index versions existed. With a schema-2 spec it also gets the tenant
    index on document_group_id (created BEFORE any data is written, which
    Qdrant requires for the tenant layout / per-tenant graphs to take
    effect)."""
    try:
        client.get_collection(collection_name=collection_name)
        logger.info("collection_found", extra={"collection": collection_name})
        return
    except Exception:
        pass

    effective = spec or default_index_spec(collection_name)
    logger.info("creating_collection", extra={"collection": collection_name})
    create_kwargs = {}
    if effective.supports_group_filter and settings.qdrant_per_tenant_hnsw:
        # No global graph; one small graph per document group.
        create_kwargs["hnsw_config"] = HnswConfigDiff(m=0, payload_m=16)
    client.create_collection(
        collection_name=collection_name,
        vectors_config={"text-dense": VectorParams(size=effective.embedding_dim, distance=Distance.COSINE)},
        sparse_vectors_config={"text-sparse": SparseVectorParams()},
        **create_kwargs,
    )
    if effective.supports_group_filter:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=TENANT_FIELD,
            field_schema=KeywordIndexParams(type="keyword", is_tenant=True),
        )
        logger.info("payload_index_created", extra={"field": TENANT_FIELD, "tenant": True})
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
    client: QdrantClient,
    staging_collection: str,
    production_collection: str,
    points: list[PointStruct],
    spec: IndexSpec | None = None,
    ensure_production: bool = True,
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

    `spec` gives the staging collection the same vector layout as the target
    (a candidate index may use a different embedding dimension).
    `ensure_production=False` is used for registered index versions: they
    must already exist, and silently CREATING one here would, in the moment
    between a legacy collection's deletion and its alias being created,
    recreate a collection under the alias's name and block the alias.
    """
    if not points:
        return

    ensure_collection(client, staging_collection, spec)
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

    if ensure_production:
        ensure_collection(client, production_collection, spec)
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


# ---------------------------------------------------------------------------
# Aliases
# ---------------------------------------------------------------------------


def get_alias_target(client: QdrantClient, alias_name: str) -> str | None:
    """The physical collection `alias_name` currently points at, or None if
    no such alias exists."""
    for alias in client.get_aliases().aliases:
        if alias.alias_name == alias_name:
            return alias.collection_name
    return None


def set_alias(client: QdrantClient, alias_name: str, collection_name: str) -> None:
    """Points `alias_name` at `collection_name`. Re-pointing an existing alias
    is ONE atomic request (delete + create in the same operation list): a
    concurrent search sees the old collection or the new one, never neither."""
    operations = []
    if get_alias_target(client, alias_name) is not None:
        operations.append(DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias_name)))
    operations.append(
        CreateAliasOperation(create_alias=CreateAlias(collection_name=collection_name, alias_name=alias_name))
    )
    client.update_collection_aliases(change_aliases_operations=operations)
    logger.info("alias_set", extra={"alias": alias_name, "collection": collection_name})


def collection_exists(client: QdrantClient, collection_name: str) -> bool:
    return bool(client.collection_exists(collection_name))


# ---------------------------------------------------------------------------
# Bulk reads / maintenance used by app.reindex
# ---------------------------------------------------------------------------


@qdrant_retry()
def _scroll_page(client, collection_name, limit, offset, with_payload, with_vectors, scroll_filter):
    return client.scroll(
        collection_name=collection_name,
        scroll_filter=scroll_filter,
        limit=limit,
        offset=offset,
        with_payload=with_payload,
        with_vectors=with_vectors,
    )


def scroll_points(
    client: QdrantClient,
    collection_name: str,
    batch_size: int = 256,
    with_payload=True,
    with_vectors=False,
    scroll_filter: Filter | None = None,
) -> Iterator[list]:
    """Yields every point of a collection (or of a filter) page by page."""
    offset = None
    while True:
        points, offset = _scroll_page(
            client, collection_name, batch_size, offset, with_payload, with_vectors, scroll_filter
        )
        if points:
            yield points
        if offset is None:
            return


def filename_filter(filename: str) -> Filter:
    return Filter(must=[FieldCondition(key="filename", match=MatchValue(value=filename))])


@qdrant_retry()
def count_points(client: QdrantClient, collection_name: str, filename: str | None = None) -> int:
    return client.count(
        collection_name=collection_name,
        count_filter=filename_filter(filename) if filename else None,
        exact=True,
    ).count


@qdrant_retry()
def set_group_for_file(client: QdrantClient, collection_name: str, filename: str, document_group_id: str) -> None:
    """Re-labels every point of one paper with a new document group - a
    payload-only update (no re-embedding). Needed when a document's group
    changes after its chunks were written."""
    client.set_payload(
        collection_name=collection_name,
        payload={TENANT_FIELD: document_group_id},
        points=filename_filter(filename),
    )
    logger.info(
        "document_group_label_updated",
        extra={"paper_filename": filename, "collection": collection_name, "document_group_id": document_group_id},
    )


@qdrant_retry()
def delete_collection(client: QdrantClient, collection_name: str) -> None:
    client.delete_collection(collection_name=collection_name)
    logger.info("collection_deleted", extra={"collection": collection_name})


def is_collection_missing_error(exc: Exception) -> bool:
    return isinstance(exc, UnexpectedResponse) and getattr(exc, "status_code", None) == 404
