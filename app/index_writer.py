"""Writes (and deletes) that reach every vector index that must stay current.

While a candidate index is being built, or while a previous index is kept as
a rollback target, a new upload, a replacement or a deletion has to land in
all of them - otherwise the candidate is stale the moment it goes live (and
a deleted paper could linger in it, searchable). See app.index_registry for
which collections count as write targets.

Failure policy: the FIRST target is the live index. A failure there fails the
operation, so the worker's existing retry/dead-letter handling applies
unchanged. A failure against any other target is logged and counted
(paperparser_index_dual_write_failures_total) but does NOT fail ingestion -
a broken experimental index must not stop the live one from ingesting -
and `python -m app.reindex verify` finds and repairs the difference before
that index can go live.
"""

from dataclasses import dataclass, field

from qdrant_client import QdrantClient
from qdrant_client.models import SparseVector

from app import openai_client, retrieval
from app.index_registry import get_write_targets
from app.logging_config import get_logger
from app.metrics import INDEX_DUAL_WRITE_FAILURES
from app.openai_client import embedding_dimensions_param
from app.qdrant_store import (
    IndexSpec,
    build_point,
    delete_points_for_file,
    promote_points,
    set_group_for_file,
    staging_collection_name,
)

logger = get_logger(__name__)

# SPLADE produces a (tokens x 30k-vocab) activation matrix per text, so
# fastembed's default batch of 256 puts every chunk of a paper in one batch
# and needs several GB of RAM - enough to get the container OOM-killed with
# no traceback. Small batches keep peak memory bounded.
SPARSE_EMBED_BATCH_SIZE = 8


@dataclass
class TargetVectors:
    """Embeddings of one list of texts, computed once per distinct model
    (several targets that share a model share its vectors)."""

    dense: dict[tuple[str, int], list[list[float]]] = field(default_factory=dict)
    sparse: dict[str, list[SparseVector]] = field(default_factory=dict)


def embed_dense(texts: list[str], model: str, dim: int) -> list[list[float]]:
    return openai_client.batch_embed_texts(texts, model=model, dimensions=embedding_dimensions_param(model, dim))


def embed_sparse(texts: list[str], model: str) -> list[SparseVector]:
    raw = list(retrieval.get_sparse_provider(model).embed(texts, batch_size=SPARSE_EMBED_BATCH_SIZE))
    return [SparseVector(indices=item.indices.tolist(), values=item.values.tolist()) for item in raw]


def embed_for_targets(texts: list[str], targets: tuple[IndexSpec, ...] | list[IndexSpec]) -> TargetVectors:
    vectors = TargetVectors()
    for target in targets:
        if target.dense_key not in vectors.dense:
            vectors.dense[target.dense_key] = embed_dense(texts, target.embedding_model, target.embedding_dim)
        if target.sparse_model not in vectors.sparse:
            vectors.sparse[target.sparse_model] = embed_sparse(texts, target.sparse_model)
    return vectors


def _tolerate_non_live(position: int, target: IndexSpec, operation: str, exc: Exception) -> None:
    if position == 0:
        raise exc
    INDEX_DUAL_WRITE_FAILURES.labels(collection=target.collection_name, operation=operation).inc()
    logger.error(
        "index_dual_write_failed",
        extra={"collection": target.collection_name, "operation": operation, "error": repr(exc)},
        exc_info=exc,
    )


def delete_points_for_file_everywhere(
    client: QdrantClient, collection_name: str, filename: str, targets: tuple[IndexSpec, ...] | None = None
) -> None:
    """Removes one paper's points from the live index and from every other
    index that receives writes."""
    for position, target in enumerate(targets or get_write_targets(client, collection_name)):
        try:
            delete_points_for_file(client, target.collection_name, filename)
        except Exception as exc:
            _tolerate_non_live(position, target, "delete", exc)


def set_document_group_everywhere(
    client: QdrantClient,
    collection_name: str,
    filename: str,
    document_group_id: str,
    targets: tuple[IndexSpec, ...] | None = None,
) -> None:
    """Re-labels a paper's points with its (new) document group in every
    write target - a payload update, no re-embedding."""
    for position, target in enumerate(targets or get_write_targets(client, collection_name)):
        if not target.supports_group_filter:
            continue
        try:
            set_group_for_file(client, target.collection_name, filename, document_group_id)
        except Exception as exc:
            _tolerate_non_live(position, target, "relabel", exc)


def write_points_to_targets(
    client: QdrantClient,
    targets: tuple[IndexSpec, ...],
    point_ids: list[str],
    payloads: list[dict],
    vectors: TargetVectors,
) -> None:
    """Stages, verifies and promotes the same logical points into each target,
    using each target's own embeddings."""
    for position, target in enumerate(targets):
        points = [
            build_point(
                point_id,
                vectors.dense[target.dense_key][index],
                vectors.sparse[target.sparse_model][index],
                payload,
            )
            for index, (point_id, payload) in enumerate(zip(point_ids, payloads))
        ]
        # An explicit staging override names ONE collection, which can't suit
        # targets with different vector sizes - so with several targets each
        # gets a staging collection derived from its own name.
        if len(targets) == 1:
            staging = staging_collection_name(target.collection_name)
        else:
            staging = f"{target.collection_name}_staging"
        try:
            promote_points(
                client, staging, target.collection_name, points, spec=target, ensure_production=False
            )
        except Exception as exc:
            _tolerate_non_live(position, target, "upsert", exc)
