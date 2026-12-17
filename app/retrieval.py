"""Hybrid (dense + sparse) retrieval against Qdrant using native RRF fusion.

Generalizes the ad-hoc script in the original test-query.py into a reusable
function with optional payload filtering, used by both the /search and
/ask API endpoints.
"""

import threading
from dataclasses import dataclass
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, Fusion, FusionQuery, MatchAny, MatchValue, Prefetch, SparseVector

from app.concurrency import cpu_bulkhead
from app.config import settings
from app.index_registry import invalidate_resolution_cache, resolve_index
from app import telemetry
from app.logging_config import get_logger
from app.openai_client import batch_embed_texts, embedding_dimensions_param
from app.qdrant_store import TENANT_FIELD, IndexSpec, is_collection_missing_error
from app.retry import qdrant_retry

logger = get_logger(__name__)

_sparse_providers: dict[str, SparseTextEmbedding] = {}
_sparse_lock = threading.Lock()


def get_sparse_provider(model_name: str | None = None) -> SparseTextEmbedding:
    """One loaded model per name: an index version can use a different sparse
    model than the configured default (and a reindex worker may hold both)."""
    name = model_name or settings.qdrant_sparse_model
    provider = _sparse_providers.get(name)
    if provider is None:
        with _sparse_lock:
            provider = _sparse_providers.get(name)
            if provider is None:
                provider = SparseTextEmbedding(model_name=name)
                _sparse_providers[name] = provider
    return provider


@dataclass
class RetrievedChunk:
    child_id: str
    parent_id: str
    text: str
    parent_text: str
    paper_title: str
    filename: str
    page_number: int | None
    tools: list[str]
    technologies: list[str]
    strategies: list[str]
    score: float
    language: str | None = None


def expand_to_parent_context(chunks: list[RetrievedChunk]) -> list[tuple[str, list[RetrievedChunk]]]:
    """Groups retrieved (child) chunks into context blocks keyed by parent,
    substituting each chunk's fuller parent_text for its own ~250-token
    child text - retrieval/reranking still operate on the precise child
    chunk (that's what's embedded and scored), but generation gets the
    more complete parent context instead of an isolated fragment. Chunks
    that share a parent_id are merged into one block (each chunk kept
    separately in the returned group for citation purposes) instead of
    repeating the same parent text once per matching child. A chunk with
    no parent_id falls back to its own child text and is never merged with
    another chunk (avoids accidentally merging unrelated chunks that both
    happen to have an empty parent_id).
    """
    blocks: list[tuple[str, list[RetrievedChunk]]] = []
    block_index_by_parent: dict[str, int] = {}
    for chunk in chunks:
        text = chunk.parent_text or chunk.text
        existing_index = block_index_by_parent.get(chunk.parent_id) if chunk.parent_id else None
        if existing_index is not None:
            blocks[existing_index][1].append(chunk)
            continue
        blocks.append((text, [chunk]))
        if chunk.parent_id:
            block_index_by_parent[chunk.parent_id] = len(blocks) - 1
    return blocks


@telemetry.traced("retrieval.embed_query")
def embed_query(query_text: str, index: IndexSpec | None = None) -> tuple[list[float], SparseVector]:
    """Embeds a query. With an `index`, uses the models that built THAT
    index (a query vector is only meaningful against vectors from the same
    model); without one, the configured defaults."""
    if index is None:
        dense_vector = batch_embed_texts([query_text])[0]
        with cpu_bulkhead("sparse_embed"):
            sparse_raw = list(get_sparse_provider().embed([query_text]))[0]
    else:
        dense_vector = batch_embed_texts(
            [query_text],
            model=index.embedding_model,
            dimensions=embedding_dimensions_param(index.embedding_model, index.embedding_dim),
        )[0]
        with cpu_bulkhead("sparse_embed"):
            sparse_raw = list(get_sparse_provider(index.sparse_model).embed([query_text]))[0]
    sparse_vector = SparseVector(indices=sparse_raw.indices.tolist(), values=sparse_raw.values.tolist())
    return dense_vector, sparse_vector


def build_query_filter(
    index: IndexSpec,
    filenames: list[str] | None,
    document_group_id: str | None,
    narrowed: bool = False,
) -> Filter | None:
    """How a search is scoped.

    On an index whose points all carry document_group_id (schema 2), a search
    for a Document Group filters on that one value - constant size however
    many papers the group holds. `filenames` is then only sent to Qdrant when
    the caller narrowed the search to specific files (`narrowed=True`);
    otherwise it is the group's full membership, which would be a huge,
    redundant list.

    On a legacy index (no group labels) the group id can't be used, so the
    full filename list is the only scope - exactly the previous behavior.
    """
    must = []
    if document_group_id and index.supports_group_filter:
        must.append(FieldCondition(key=TENANT_FIELD, match=MatchValue(value=document_group_id)))
        if narrowed and filenames:
            must.append(FieldCondition(key="filename", match=MatchAny(any=filenames)))
    elif filenames:
        must.append(FieldCondition(key="filename", match=MatchAny(any=filenames)))
    return Filter(must=must) if must else None


# Retry outermost, span inside: every attempt gets its own span, so a retried
# Qdrant call is visible in the trace instead of looking like one slow search.
@qdrant_retry()
@telemetry.traced("retrieval.hybrid_search")
def hybrid_search(
    client: QdrantClient,
    collection_name: str,
    query_text: str,
    filenames: list[str] | None = None,
    prefetch_limit: int | None = None,
    final_limit: int | None = None,
    document_group_id: str | None = None,
    narrowed: bool = False,
) -> list[RetrievedChunk]:
    """`collection_name` is the logical name (normally the alias,
    settings.qdrant_collection). It is resolved to a physical collection and
    that collection's own embedding models - see app.index_registry. Passing a
    specific physical collection name searches exactly that one (used to
    evaluate a candidate index before it goes live)."""
    prefetch_limit = prefetch_limit or settings.retrieval_prefetch_limit
    final_limit = final_limit or settings.retrieval_final_limit

    results = None
    for attempt in (1, 2):
        index = resolve_index(client, collection_name)
        query_dense, query_sparse = embed_query(query_text, index)
        query_filter = build_query_filter(index, filenames, document_group_id, narrowed)
        try:
            results = client.query_points(
                collection_name=index.collection_name,
                prefetch=[
                    Prefetch(query=query_dense, using="text-dense", limit=prefetch_limit, filter=query_filter),
                    Prefetch(query=query_sparse, using="text-sparse", limit=prefetch_limit, filter=query_filter),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                limit=final_limit,
            )
            break
        except Exception as exc:
            # The collection this process had resolved vanished (an index was
            # retired, or a legacy collection replaced by an alias): re-resolve
            # once and retry against what is live now.
            if attempt == 1 and collection_name == settings.qdrant_collection and is_collection_missing_error(exc):
                logger.warning("resolved_collection_missing_re_resolving", extra={"collection": index.collection_name})
                invalidate_resolution_cache()
                continue
            raise

    chunks = []
    for point in results.points:
        payload = point.payload or {}
        chunks.append(
            RetrievedChunk(
                child_id=payload.get("child_id", str(point.id)),
                parent_id=payload.get("parent_id", ""),
                text=payload.get("child_text", ""),
                parent_text=payload.get("parent_text", ""),
                paper_title=payload.get("paper_title", "Unknown Title"),
                filename=payload.get("filename", "Unknown File"),
                page_number=payload.get("page_number"),
                tools=payload.get("tools", []),
                technologies=payload.get("technologies", []),
                strategies=payload.get("strategies", []),
                score=point.score,
                language=payload.get("language"),
            )
        )
    telemetry.set_attributes(
        **{
            "retrieval.result_count": len(chunks),
            "retrieval.collection": index.collection_name,
            "retrieval.document_group_id": document_group_id,
            "retrieval.narrowed_to_files": bool(narrowed),
        }
    )
    logger.info("hybrid_search_completed", extra={"query": query_text, "result_count": len(chunks)})
    return chunks
