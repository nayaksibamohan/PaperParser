"""
Cross-paper duplicate detection: exact hashing plus MinHash/LSH-style
near-duplicate detection, the standard techniques for catching whole-document
duplication in a training/retrieval corpus (e.g. a preprint and its
camera-ready version under different filenames). Detection only in this pass;
duplicates are logged and counted, not skipped, since the user explicitly
uploaded the file and may still want it queryable.
"""

import hashlib
import os
import pickle
import re
from dataclasses import dataclass

import duckdb
from datasketch import MinHash
from prometheus_client import Counter

from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")
_SHINGLE_SIZE = 5

DUPLICATE_PAPERS_DETECTED = Counter(
    "paperparser_duplicate_papers_detected_total",
    "Papers flagged as exact or near-duplicates of a previously ingested paper",
    ["exact"],
)


@dataclass
class DuplicateInfo:
    matched_filename: str
    similarity: float
    exact: bool


def _normalize(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


def compute_content_hash(text: str) -> str:
    return hashlib.sha256(_normalize(text).encode("utf-8")).hexdigest()


def compute_minhash(text: str, num_perm: int = 128) -> MinHash:
    normalized = _normalize(text)
    words = normalized.split()
    if len(words) < _SHINGLE_SIZE:
        shingles = [normalized] if normalized else []
    else:
        shingles = [
            " ".join(words[i : i + _SHINGLE_SIZE]) for i in range(len(words) - _SHINGLE_SIZE + 1)
        ]

    minhash = MinHash(num_perm=num_perm)
    for shingle in shingles:
        minhash.update(shingle.encode("utf-8"))
    return minhash


def ensure_dedup_table(con) -> None:
    con.execute(
        "CREATE TABLE IF NOT EXISTS paperparser_dedup_signatures ("
        "filename VARCHAR PRIMARY KEY, content_hash VARCHAR, minhash_signature BLOB)"
    )


def register_signature(filename: str, text: str) -> None:
    content_hash = compute_content_hash(text)
    signature_blob = pickle.dumps(compute_minhash(text))

    os.makedirs(os.path.dirname(settings.duckdb_path) or ".", exist_ok=True)
    con = duckdb.connect(settings.duckdb_path)
    try:
        ensure_dedup_table(con)
        con.execute("DELETE FROM paperparser_dedup_signatures WHERE filename = ?", [filename])
        con.execute(
            "INSERT INTO paperparser_dedup_signatures VALUES (?, ?, ?)",
            [filename, content_hash, signature_blob],
        )
        logger.info("dedup_signature_registered", extra={"paper_filename": filename})
    finally:
        con.close()


def find_duplicate(filename: str, text: str, similarity_threshold: float = 0.9) -> DuplicateInfo | None:
    if not os.path.exists(settings.duckdb_path):
        return None

    con = duckdb.connect(settings.duckdb_path, read_only=True)
    try:
        rows = con.execute(
            "SELECT filename, content_hash, minhash_signature FROM paperparser_dedup_signatures "
            "WHERE filename != ?",
            [filename],
        ).fetchall()
    except duckdb.CatalogException:
        return None
    finally:
        con.close()

    if not rows:
        return None

    content_hash = compute_content_hash(text)
    for other_filename, other_hash, _ in rows:
        if other_hash == content_hash:
            return DuplicateInfo(matched_filename=other_filename, similarity=1.0, exact=True)

    minhash = compute_minhash(text)
    best_match: DuplicateInfo | None = None
    for other_filename, _, signature_blob in rows:
        other_minhash: MinHash = pickle.loads(signature_blob)
        similarity = minhash.jaccard(other_minhash)
        if similarity >= similarity_threshold and (best_match is None or similarity > best_match.similarity):
            best_match = DuplicateInfo(matched_filename=other_filename, similarity=similarity, exact=False)

    return best_match
