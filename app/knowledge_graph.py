"""Lightweight knowledge-graph layer: relationships between a paper and the
methods, datasets, tools, models, or metrics it uses/evaluates/compares/
extends/cites (app.openai_client.extract_relations_from_chunk), stored in
DuckDB alongside the extracted-tables store (app.tables) and queried via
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

Connection pattern mirrors app.tables exactly: DuckDB uses an exclusive
file lock for writers, so every function here opens a connection, does its
work, and closes it immediately, rather than holding one open.
"""

import os
import uuid
from dataclasses import dataclass

import duckdb

from app.config import settings
from app.logging_config import get_logger
from app.openai_client import extract_relations_from_chunk, parse_graph_query

logger = get_logger(__name__)

_CATALOG_TABLE = "_paperparser_kg_edges"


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


def _ensure_catalog(con) -> None:
    con.execute(
        f"CREATE TABLE IF NOT EXISTS {_CATALOG_TABLE} ("
        "id VARCHAR PRIMARY KEY, filename VARCHAR, paper_title VARCHAR, relation VARCHAR, "
        "target_entity VARCHAR, target_entity_type VARCHAR, page_number INTEGER)"
    )


def extract_relations_for_paper(parents) -> list[dict]:
    """Runs relation extraction over every parent chunk of a paper (any
    object with .text/.page_number - app.chunking.ParentChunk in practice)
    and flattens the results, stamping each extracted relation with the
    page_number of the parent chunk it came from. Called once per ingested
    paper (worker.py), kept separate from register_relations_for_paper so
    extraction (LLM calls, no DB lock needed) and registration (DuckDB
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
    """Replaces this filename's rows wholesale (delete-then-insert, same
    idempotency shape as app.qdrant_store.delete_points_for_file) so
    reprocessing the same object_key never accumulates duplicate edges."""
    os.makedirs(os.path.dirname(settings.duckdb_path) or ".", exist_ok=True)
    con = duckdb.connect(settings.duckdb_path)
    try:
        _ensure_catalog(con)
        con.execute(f"DELETE FROM {_CATALOG_TABLE} WHERE filename = ?", [filename])
        for relation in relations:
            con.execute(
                f"INSERT INTO {_CATALOG_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    str(uuid.uuid4()),
                    filename,
                    paper_title,
                    relation["relation"],
                    relation["target_entity"],
                    relation["target_entity_type"],
                    relation.get("page_number"),
                ],
            )
        logger.info(
            "graph_relations_registered", extra={"paper_filename": filename, "relation_count": len(relations)}
        )
    finally:
        con.close()


def delete_graph_for_paper(filename: str) -> None:
    if not os.path.exists(settings.duckdb_path):
        return
    con = duckdb.connect(settings.duckdb_path)
    try:
        _ensure_catalog(con)
        con.execute(f"DELETE FROM {_CATALOG_TABLE} WHERE filename = ?", [filename])
    finally:
        con.close()


def query_graph(question: str, filenames: list[str] | None = None) -> GraphAnswer | None:
    """Parses `question` into a {target_entity, relation} lookup
    (app.openai_client.parse_graph_query) and matches it against registered
    edges. Returns None if the question names no specific entity, or if
    nothing matches - mirroring app.tables.answer_from_tables's "None means
    not applicable" contract, so app.agent's tool dispatch can treat both
    the tables and graph tools identically.
    """
    if not os.path.exists(settings.duckdb_path):
        return None

    parsed = parse_graph_query(question)
    target_entity = parsed.get("target_entity", "")
    if not target_entity:
        return None
    relation = parsed.get("relation")

    con = duckdb.connect(settings.duckdb_path, read_only=True, config={"enable_external_access": False})
    try:
        sql = (
            f"SELECT DISTINCT filename, paper_title, page_number, relation FROM {_CATALOG_TABLE} "
            "WHERE lower(target_entity) LIKE '%' || lower(?) || '%'"
        )
        params: list = [target_entity]
        if relation:
            sql += " AND relation = ?"
            params.append(relation)
        if filenames:
            placeholders = ", ".join("?" for _ in filenames)
            sql += f" AND filename IN ({placeholders})"
            params.extend(filenames)

        rows = con.execute(sql, params).fetchall()
    except duckdb.CatalogException:
        return None
    finally:
        con.close()

    if not rows:
        return None

    matches = [
        GraphMatch(filename=row[0], paper_title=row[1], page_number=row[2], relation=row[3]) for row in rows
    ]
    return GraphAnswer(target_entity=target_entity, relation=relation, matches=matches)
