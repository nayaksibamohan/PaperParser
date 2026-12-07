"""Hybrid (dense + sparse) retrieval against Qdrant using native RRF fusion.

Generalizes the ad-hoc script in the original test-query.py into a reusable
function with optional payload filtering, used by both the /search and
/ask API endpoints.
"""

from dataclasses import dataclass
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, Fusion, FusionQuery, MatchAny, Prefetch, SparseVector

from app.config import settings
from app.logging_config import get_logger
from app.openai_client import batch_embed_texts
from app.retry import qdrant_retry

logger = get_logger(__name__)

_sparse_provider: SparseTextEmbedding | None = None


def get_sparse_provider() -> SparseTextEmbedding:
    global _sparse_provider
    if _sparse_provider is None:
        _sparse_provider = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")
    return _sparse_provider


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


def embed_query(query_text: str) -> tuple[list[float], SparseVector]:
    dense_vector = batch_embed_texts([query_text])[0]
    sparse_raw = list(get_sparse_provider().embed([query_text]))[0]
    sparse_vector = SparseVector(indices=sparse_raw.indices.tolist(), values=sparse_raw.values.tolist())
    return dense_vector, sparse_vector


@qdrant_retry()
def hybrid_search(
    client: QdrantClient,
    collection_name: str,
    query_text: str,
    filenames: list[str] | None = None,
    prefetch_limit: int | None = None,
    final_limit: int | None = None,
) -> list[RetrievedChunk]:
    query_dense, query_sparse = embed_query(query_text)
    prefetch_limit = prefetch_limit or settings.retrieval_prefetch_limit
    final_limit = final_limit or settings.retrieval_final_limit

    query_filter = None
    if filenames:
        query_filter = Filter(must=[FieldCondition(key="filename", match=MatchAny(any=filenames))])

    results = client.query_points(
        collection_name=collection_name,
        prefetch=[
            Prefetch(query=query_dense, using="text-dense", limit=prefetch_limit, filter=query_filter),
            Prefetch(query=query_sparse, using="text-sparse", limit=prefetch_limit, filter=query_filter),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=final_limit,
    )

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
    logger.info("hybrid_search_completed", extra={"query": query_text, "result_count": len(chunks)})
    return chunks
