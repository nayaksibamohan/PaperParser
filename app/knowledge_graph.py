"""Lightweight knowledge-graph layer: relationships between a paper and the
methods, datasets, tools, models, or metrics it uses/evaluates/compares/
extends/cites (app.openai_client.extract_relations_from_chunk), stored in
the Postgres `kg_edges` table (app.models.KnowledgeGraphEdge) and queried via
app.agent's query_graph tool.

This exists because of a known blind spot of plain vector RAG: a question like "which papers use method X" is poorly answered by
vector search alone, since no single chunk's embedding represents a whole
paper's relationships, and results degrade further as the corpus grows past
a handful of papers. It is deliberately NOT a general-purpose graph
database (no Cypher/SPARQL, no multi-hop traversal beyond one relation
hop) - a single edges table with the paper as the implicit subject is
enough to answer "which papers X" questions, which is the concrete,
recurring need; a heavier graph engine can replace this later if multi-hop
queries (e.g. "papers that use a method used by paper Y") become a real
requirement.

Indexing: the entity lookup is a case-insensitive substring match
(ILIKE '%entity%'), which a plain btree index can't serve. It is backed by
a pg_trgm GIN index on target_entity (ix_kg_edges_target_entity_trgm),
created by scripts/postgres_paper_stores.sql together with the pg_trgm
extension. It lives only in that script, not on the model, because
create_all would fail on a database without pg_trgm installed.
"""

from dataclasses import dataclass

from sqlalchemy import delete, insert, select

from app.config import settings
from app.db import get_session
from app.logging_config import get_logger
from app.models import KnowledgeGraphEdge
from app.openai_client import extract_relations_from_chunk, parse_graph_query

logger = get_logger(__name__)


@dataclass
class GraphMatch:
    filename: str
    paper_title: str
    page_number: int | None
    relation: str


@dataclass
class GraphAnswer:
    target_entity: str
    relation: str | None
    matches: list[GraphMatch]


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def extract_relations_for_paper(parents) -> list[dict]:
    """Runs relation extraction over every parent chunk of a paper (any
    object with .text/.page_number - app.chunking.ParentChunk in practice)
    and flattens the results, stamping each extracted relation with the
    page_number of the parent chunk it came from. Called once per ingested
    paper (worker.py), kept separate from register_relations_for_paper so
    extraction (LLM calls, no DB lock needed) and registration (Postgres
    write) can be sequenced independently, the same separation app.tables
    draws between parsing and registering tables.
    """
    if not settings.knowledge_graph_enabled:
        return []

    all_relations: list[dict] = []
    for parent in parents:
        for relation in extract_relations_from_chunk(parent.text):
            all_relations.append({**relation, "page_number": parent.page_number})
    return all_relations


def register_relations_for_paper(filename: str, paper_title: str, relations: list[dict]) -> None:
    """Replaces this filename's edges wholesale in one transaction
    (delete-then-insert, same idempotency shape as
    app.qdrant_store.delete_points_for_file) so reprocessing the same
    object_key never accumulates duplicate edges."""
    with get_session() as session:
        session.execute(delete(KnowledgeGraphEdge).where(KnowledgeGraphEdge.filename == filename))
        if relations:
            session.execute(
                insert(KnowledgeGraphEdge),
                [
                    {
                        "filename": filename,
                        "paper_title": paper_title,
                        "relation": relation["relation"],
                        "target_entity": relation["target_entity"],
                        "target_entity_type": relation.get("target_entity_type"),
                        "page_number": relation.get("page_number"),
                    }
                    for relation in relations
                ],
            )
    logger.info("graph_relations_registered", extra={"paper_filename": filename, "relation_count": len(relations)})


def delete_graph_for_paper(filename: str) -> None:
    with get_session() as session:
        session.execute(delete(KnowledgeGraphEdge).where(KnowledgeGraphEdge.filename == filename))


def query_graph(question: str, filenames: list[str] | None = None) -> GraphAnswer | None:
    """Parses `question` into a {target_entity, relation} lookup
    (app.openai_client.parse_graph_query) and matches it against registered
    edges. Returns None if the question names no specific entity, or if
    nothing matches - mirroring app.tables.answer_from_tables's "None means
    not applicable" contract, so app.agent's tool dispatch can treat both
    the tables and graph tools identically.

    filenames=None means no filter; an EMPTY list is an empty resolved
    scope and always yields None (ACCESS_CONTROL_DESIGN.md sec.4).
    """
    if filenames is not None and len(filenames) == 0:
        return None

    parsed = parse_graph_query(question)
    target_entity = parsed.get("target_entity", "")
    if not target_entity:
        return None
    relation = parsed.get("relation")

    stmt = (
        select(
            KnowledgeGraphEdge.filename,
            KnowledgeGraphEdge.paper_title,
            KnowledgeGraphEdge.page_number,
            KnowledgeGraphEdge.relation,
        )
        .distinct()
        .where(KnowledgeGraphEdge.target_entity.ilike(f"%{_escape_like(target_entity)}%", escape="\\"))
        .order_by(KnowledgeGraphEdge.filename, KnowledgeGraphEdge.page_number, KnowledgeGraphEdge.relation)
    )
    if relation:
        stmt = stmt.where(KnowledgeGraphEdge.relation == relation)
    if filenames is not None:
        stmt = stmt.where(KnowledgeGraphEdge.filename.in_(filenames))

    with get_session() as session:
        rows = session.execute(stmt).all()

    if not rows:
        return None

    matches = [
        GraphMatch(filename=row[0], paper_title=row[1], page_number=row[2], relation=row[3]) for row in rows
    ]
    return GraphAnswer(target_entity=target_entity, relation=relation, matches=matches)
