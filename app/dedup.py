"""
Cross-paper duplicate detection: an exact content hash plus MinHash
near-duplicate detection (e.g. a preprint and its camera-ready version under
different filenames), stored in Postgres.

Why LSH
-------
Comparing a new paper's MinHash against every stored signature is O(N) per
upload - fine for a few hundred papers, hopeless at a million. Instead each
signature is split into BANDS bands of ROWS_PER_BAND values, each band is
hashed, and the (band_index, band_hash) pairs are stored in an indexed table
(dedup_lsh_bands). Two papers become *candidates* only if at least one band
matches exactly - an indexed equality probe - and only those few candidates
get the full Jaccard estimate.

With b bands of r rows, two papers of true similarity s share at least one
band with probability 1 - (1 - s^r)^b. For b=21, r=6 (126 of 128 hash
values):

    s = 0.9  ->  ~100%    (the default near-duplicate threshold)
    s = 0.8  ->  99.8%
    s = 0.5  ->  28%      (filtered out by the exact Jaccard check)
    s = 0.3  ->  1.5%

so recall stays effectively total down to 0.8 while unrelated papers rarely
even become candidates.

Concurrency
-----------
"Is this a duplicate?" and "register me" must be one atomic step: if two
workers process near-identical uploads at the same time and both check
before either registers, neither sees the other and both get indexed.
claim_signature_or_find_duplicate holds a transaction-scoped Postgres
advisory lock across the check and the insert, so those decisions are
serialized across every worker on every host. The critical section is a
handful of indexed queries (milliseconds), so one global lock is not a
throughput concern at realistic upload rates.
"""

import hashlib
import re
from dataclasses import dataclass

from datasketch import MinHash
from prometheus_client import Counter
from sqlalchemy import delete, insert, select, text, tuple_

from app.config import settings
from app.db import get_session
from app.logging_config import get_logger
from app.models import DedupLshBand, DedupSignature

logger = get_logger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")
_SHINGLE_SIZE = 5
NUM_PERM = 128
BANDS = 21
ROWS_PER_BAND = 6
assert BANDS * ROWS_PER_BAND <= NUM_PERM

# Arbitrary fixed 64-bit key for pg_advisory_xact_lock - any value unique to
# this purpose within the database works.
_DEDUP_ADVISORY_LOCK_KEY = 0x5041504552444450  # "PAPERDDP"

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


def _normalize(text_value: str) -> str:
    return _WHITESPACE_RE.sub(" ", text_value).strip().lower()


def compute_content_hash(text_value: str) -> str:
    return hashlib.sha256(_normalize(text_value).encode("utf-8")).hexdigest()


def compute_minhash(text_value: str, num_perm: int = NUM_PERM) -> MinHash:
    normalized = _normalize(text_value)
    words = normalized.split()
    if len(words) < _SHINGLE_SIZE:
        shingles = [normalized] if normalized else []
    else:
        shingles = [" ".join(words[i : i + _SHINGLE_SIZE]) for i in range(len(words) - _SHINGLE_SIZE + 1)]

    minhash = MinHash(num_perm=num_perm)
    for shingle in shingles:
        minhash.update(shingle.encode("utf-8"))
    return minhash


def signature_values(minhash: MinHash) -> list[int]:
    """MinHash.hashvalues as plain ints that fit a Postgres BIGINT (values at
    or above 2**63 - only possible with a 64-bit hashing scheme - are stored
    in two's complement; equality, all LSH and similarity need, is kept)."""
    return [int(v) - 2**64 if int(v) >= 2**63 else int(v) for v in minhash.hashvalues]


def estimate_jaccard(a: list[int], b: list[int]) -> float:
    """The MinHash Jaccard estimate: the fraction of positions where the two
    signatures agree (what datasketch's MinHash.jaccard computes), done on
    stored values directly so no MinHash object has to be rebuilt."""
    if not a or len(a) != len(b):
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def compute_band_hashes(minhash_or_values) -> list[tuple[int, int]]:
    """[(band_index, band_hash), ...] - band_hash is the first 8 bytes of a
    SHA-1 over the band's values, as a signed int so it fits a Postgres
    BIGINT."""
    values = (
        signature_values(minhash_or_values) if isinstance(minhash_or_values, MinHash) else list(minhash_or_values)
    )
    bands = []
    for band_index in range(BANDS):
        band = values[band_index * ROWS_PER_BAND : (band_index + 1) * ROWS_PER_BAND]
        digest = hashlib.sha1(b"".join(v.to_bytes(8, "big", signed=True) for v in band)).digest()
        bands.append((band_index, int.from_bytes(digest[:8], "big", signed=True)))
    return bands


def _lock(session) -> None:
    session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _DEDUP_ADVISORY_LOCK_KEY})


def _find_duplicate_in_session(session, filename: str, content_hash: str, values: list[int], threshold: float):
    exact = session.execute(
        select(DedupSignature.filename)
        .where(DedupSignature.content_hash == content_hash, DedupSignature.filename != filename)
        .order_by(DedupSignature.created_at)
        .limit(1)
    ).scalar_one_or_none()
    if exact is not None:
        return DuplicateInfo(matched_filename=exact, similarity=1.0, exact=True)

    band_hashes = compute_band_hashes(values)
    candidates = session.execute(
        select(DedupSignature.filename, DedupSignature.minhash)
        .where(
            DedupSignature.filename.in_(
                select(DedupLshBand.filename)
                .where(tuple_(DedupLshBand.band_index, DedupLshBand.band_hash).in_(band_hashes))
                .where(DedupLshBand.filename != filename)
            )
        )
    ).all()

    best_match: DuplicateInfo | None = None
    for other_filename, other_values in candidates:
        similarity = estimate_jaccard(values, list(other_values))
        if similarity >= threshold and (best_match is None or similarity > best_match.similarity):
            best_match = DuplicateInfo(matched_filename=other_filename, similarity=similarity, exact=False)
    return best_match


def _register_in_session(session, filename: str, content_hash: str, values: list[int]) -> None:
    # ON DELETE CASCADE removes the old band rows along with the signature.
    session.execute(delete(DedupSignature).where(DedupSignature.filename == filename))
    session.execute(insert(DedupSignature).values(filename=filename, content_hash=content_hash, minhash=values))
    session.execute(
        insert(DedupLshBand),
        [
            {"filename": filename, "band_index": band_index, "band_hash": band_hash}
            for band_index, band_hash in compute_band_hashes(values)
        ],
    )


def register_signature(filename: str, text_value: str) -> None:
    """Upserts this filename's signature (replacing any previous one)."""
    content_hash = compute_content_hash(text_value)
    values = signature_values(compute_minhash(text_value))
    with get_session() as session:
        _lock(session)
        _register_in_session(session, filename, content_hash, values)
    logger.info("dedup_signature_registered", extra={"paper_filename": filename})


def find_duplicate(filename: str, text_value: str, similarity_threshold: float | None = None) -> DuplicateInfo | None:
    """Read-only check against every OTHER registered paper."""
    threshold = settings.dedup_similarity_threshold if similarity_threshold is None else similarity_threshold
    with get_session() as session:
        return _find_duplicate_in_session(
            session, filename, compute_content_hash(text_value), signature_values(compute_minhash(text_value)), threshold
        )


def claim_signature_or_find_duplicate(
    filename: str, text_value: str, similarity_threshold: float | None = None
) -> DuplicateInfo | None:
    """The worker's entry point: atomically (under the advisory lock) checks
    for a duplicate and - unless this paper is an EXACT duplicate, which is
    skipped and never indexed - registers its signature in the same
    transaction. A concurrent upload of the same or near-identical paper
    therefore always sees this one."""
    threshold = settings.dedup_similarity_threshold if similarity_threshold is None else similarity_threshold
    content_hash = compute_content_hash(text_value)
    values = signature_values(compute_minhash(text_value))
    with get_session() as session:
        _lock(session)
        duplicate = _find_duplicate_in_session(session, filename, content_hash, values, threshold)
        if duplicate is None or not duplicate.exact:
            _register_in_session(session, filename, content_hash, values)
    return duplicate


def delete_signature(filename: str) -> None:
    """Called when a paper is deleted or superseded, so a later re-upload of
    the same content isn't skipped as a duplicate of something that is no
    longer indexed."""
    with get_session() as session:
        session.execute(delete(DedupSignature).where(DedupSignature.filename == filename))
