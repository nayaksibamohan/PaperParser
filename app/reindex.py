"""Blue-green reindex of the vector store.

    python -m app.reindex status
    python -m app.reindex estimate
    python -m app.reindex build --embedding-model text-embedding-3-large
    python -m app.reindex verify  research_papers__v2
    python -m app.reindex evaluate research_papers__v2
    python -m app.reindex switch  research_papers__v2
    python -m app.reindex rollback
    python -m app.reindex retire  research_papers__v1 --delete-collection

The full procedure, with the reasoning, is docs/runbooks/reindex.md. In short:

1. `build` registers a candidate collection (status `building`). From that
   moment every upload/delete is written to it as well as to the live index
   (app.index_writer), so it can't fall behind. It then backfills the
   existing points from the live index - copying vectors untouched when the
   models are unchanged, re-embedding each chunk's stored text when they
   changed.
2. `verify` compares the candidate with the live index file by file
   (point ids + a hash of each chunk's text + group labels) and repairs any
   difference, until they match. Then the candidate is `ready`.
3. `evaluate` runs the retrieval eval set against both indexes; the
   candidate must not score worse than live (beyond a small tolerance).
4. `switch` re-verifies, then re-points the alias in one atomic Qdrant
   request. The old index becomes `standby` and KEEPS receiving writes, so
   `rollback` is the same atomic switch in reverse with nothing lost.
5. `retire` stops writing to an index and optionally deletes it.

What this does NOT do: change chunking or re-extract text from the PDFs. A
backfill reuses the chunk text already stored in each point's payload. A
chunking change needs the papers re-ingested through the worker.
"""

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sqlalchemy import select

from app import index_registry as registry
from app import index_writer
from app.cache import clear_response_cache
from app.config import settings
from app.db import get_session
from app.logging_config import get_logger
from app.metrics import REINDEX_POINTS_COPIED
from app.models import Document
from app.openai_client import _NATIVE_EMBEDDING_DIMS
from app.qdrant_store import (
    GROUP_FILTER_SCHEMA_VERSION,
    TENANT_FIELD,
    IndexSpec,
    collection_exists,
    delete_collection,
    delete_points_for_file,
    ensure_collection,
    filename_filter,
    get_alias_target,
    get_qdrant_client,
    scroll_points,
    set_alias,
    set_group_for_file,
    upsert_points,
)

logger = get_logger(__name__)

DEFAULT_EVAL_DATASET = Path(__file__).resolve().parent.parent / "eval" / "eval_dataset.json"
_EVAL_METRICS = ("precision", "recall", "mrr")


class ReindexError(Exception):
    """A precondition failed; the message says what to do about it."""


# ---------------------------------------------------------------------------
# Copying points between indexes
# ---------------------------------------------------------------------------


@dataclass
class CopyStats:
    scanned: int = 0
    written: int = 0
    skipped_existing: int = 0
    skipped_unknown_document: int = 0
    skipped_no_text: int = 0

    def summary(self) -> str:
        return (
            f"scanned={self.scanned} written={self.written} skipped_existing={self.skipped_existing} "
            f"skipped_unknown_document={self.skipped_unknown_document} skipped_no_text={self.skipped_no_text}"
        )


def load_document_groups() -> dict[str, str]:
    """object_key -> document_group_id for every document the database
    knows. A point whose paper isn't here is an orphan (nothing can reach it
    by group or by filename list) and is not copied into a new index."""
    with get_session() as session:
        return {key: group for key, group in session.execute(select(Document.object_key, Document.document_group_id))}


def _same_models(a: IndexSpec, b: IndexSpec) -> bool:
    return a.dense_key == b.dense_key and a.sparse_model == b.sparse_model


def _copy_page(
    client: QdrantClient,
    source: IndexSpec,
    target: IndexSpec,
    points: list,
    doc_groups: dict[str, str],
    *,
    skip_existing: bool,
    stats: CopyStats,
    mode: str,
) -> None:
    stats.scanned += len(points)
    copy_vectors = _same_models(source, target)

    eligible = []
    for point in points:
        payload = point.payload or {}
        if payload.get("filename") not in doc_groups:
            stats.skipped_unknown_document += 1
        elif not copy_vectors and not payload.get("child_text"):
            stats.skipped_no_text += 1
        else:
            eligible.append(point)

    if skip_existing and eligible:
        # A point already in the candidate was either copied earlier (resume)
        # or written by the live dual-write path, which is newer than what
        # this scan read - never overwrite it with the older copy.
        present = {
            str(r.id)
            for r in client.retrieve(
                collection_name=target.collection_name,
                ids=[p.id for p in eligible],
                with_payload=False,
                with_vectors=False,
            )
        }
        stats.skipped_existing += sum(1 for p in eligible if str(p.id) in present)
        eligible = [p for p in eligible if str(p.id) not in present]
    if not eligible:
        return

    payloads = []
    for point in eligible:
        payload = dict(point.payload)
        payload[TENANT_FIELD] = doc_groups[payload["filename"]]
        payloads.append(payload)

    if copy_vectors:
        dense = [p.vector["text-dense"] for p in eligible]
        sparse = [p.vector["text-sparse"] for p in eligible]
    else:
        texts = [p["child_text"] for p in payloads]
        dense = index_writer.embed_dense(texts, target.embedding_model, target.embedding_dim)
        sparse = index_writer.embed_sparse(texts, target.sparse_model)

    upsert_points(
        client,
        target.collection_name,
        [
            PointStruct(id=point.id, vector={"text-dense": d, "text-sparse": s}, payload=payload)
            for point, d, s, payload in zip(eligible, dense, sparse, payloads)
        ],
    )
    stats.written += len(eligible)
    REINDEX_POINTS_COPIED.labels(mode=mode).inc(len(eligible))


def backfill(
    client: QdrantClient,
    source: IndexSpec,
    target: IndexSpec,
    batch_size: int | None = None,
    doc_groups: dict[str, str] | None = None,
    progress=print,
) -> CopyStats:
    """Copies every point of `source` into `target`, stamping each with its
    document group. Safe to re-run (resumes: points already present are
    skipped)."""
    batch_size = batch_size or settings.reindex_batch_size
    doc_groups = doc_groups if doc_groups is not None else load_document_groups()
    copy_vectors = _same_models(source, target)
    progress(
        f"backfill {source.collection_name} -> {target.collection_name} "
        f"({'copying vectors, no embedding calls' if copy_vectors else 're-embedding stored chunk text'})"
    )
    stats = CopyStats()
    for page in scroll_points(
        client, source.collection_name, batch_size, with_payload=True, with_vectors=copy_vectors
    ):
        _copy_page(client, source, target, page, doc_groups, skip_existing=True, stats=stats, mode="backfill")
        progress(f"  {stats.summary()}")
    return stats


def copy_file(
    client: QdrantClient,
    source: IndexSpec,
    target: IndexSpec,
    filename: str,
    doc_groups: dict[str, str],
    batch_size: int | None = None,
) -> CopyStats:
    """Replaces one paper's points in `target` with a fresh copy from
    `source` (used by repair)."""
    batch_size = batch_size or settings.reindex_batch_size
    delete_points_for_file(client, target.collection_name, filename)
    stats = CopyStats()
    for page in scroll_points(
        client,
        source.collection_name,
        batch_size,
        with_payload=True,
        with_vectors=_same_models(source, target),
        scroll_filter=filename_filter(filename),
    ):
        _copy_page(client, source, target, page, doc_groups, skip_existing=False, stats=stats, mode="repair")
    return stats


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FileFingerprint:
    count: int
    digest: str
    groups: frozenset


def fingerprint_collection(client: QdrantClient, collection_name: str, batch_size: int = 512) -> dict[str, FileFingerprint]:
    """Per paper: how many points, a digest over (point id, chunk text), and
    the set of document-group labels on them. Two indexes hold the same
    content for a paper exactly when count and digest match."""
    rows: dict[str, list[str]] = {}
    groups: dict[str, set] = {}
    for page in scroll_points(
        client, collection_name, batch_size, with_payload=["filename", TENANT_FIELD, "child_text"], with_vectors=False
    ):
        for point in page:
            payload = point.payload or {}
            filename = payload.get("filename")
            if filename is None:
                continue
            text_hash = hashlib.sha1((payload.get("child_text") or "").encode("utf-8")).hexdigest()[:16]
            rows.setdefault(filename, []).append(f"{point.id}:{text_hash}")
            groups.setdefault(filename, set()).add(payload.get(TENANT_FIELD))
    return {
        filename: FileFingerprint(
            count=len(entries),
            digest=hashlib.sha1("|".join(sorted(entries)).encode("utf-8")).hexdigest(),
            groups=frozenset(groups[filename]),
        )
        for filename, entries in rows.items()
    }


@dataclass
class AuditReport:
    source_points: int = 0
    target_points: int = 0
    missing: list[str] = field(default_factory=list)  # in source, absent from target
    extra: list[str] = field(default_factory=list)  # in target only (e.g. deleted since the scan)
    mismatched: list[str] = field(default_factory=list)  # present in both, content differs
    bad_labels: list[str] = field(default_factory=list)  # content equal, wrong/missing group label
    unknown_to_database: list[str] = field(default_factory=list)  # source orphans, informational

    @property
    def clean(self) -> bool:
        return not (self.missing or self.extra or self.mismatched or self.bad_labels)

    def summary(self) -> str:
        return (
            f"source_points={self.source_points} target_points={self.target_points} "
            f"missing={len(self.missing)} extra={len(self.extra)} mismatched={len(self.mismatched)} "
            f"bad_group_labels={len(self.bad_labels)} orphans_in_source={len(self.unknown_to_database)}"
        )


def compare_fingerprints(
    source: dict[str, FileFingerprint], target: dict[str, FileFingerprint], doc_groups: dict[str, str]
) -> AuditReport:
    report = AuditReport(
        source_points=sum(f.count for f in source.values()), target_points=sum(f.count for f in target.values())
    )
    known = {name for name in source if name in doc_groups}
    report.unknown_to_database = sorted(set(source) - known)
    report.missing = sorted(known - set(target))
    report.extra = sorted(set(target) - known)
    for filename in sorted(known & set(target)):
        s, t = source[filename], target[filename]
        if (s.count, s.digest) != (t.count, t.digest):
            report.mismatched.append(filename)
        elif t.groups != frozenset({doc_groups[filename]}):
            report.bad_labels.append(filename)
    return report


def audit(client: QdrantClient, source: IndexSpec, target: IndexSpec, batch_size: int = 512) -> AuditReport:
    return compare_fingerprints(
        fingerprint_collection(client, source.collection_name, batch_size),
        fingerprint_collection(client, target.collection_name, batch_size),
        load_document_groups(),
    )


def repair(client: QdrantClient, source: IndexSpec, target: IndexSpec, report: AuditReport, batch_size: int | None = None) -> None:
    doc_groups = load_document_groups()
    for filename in report.extra:
        delete_points_for_file(client, target.collection_name, filename)
    for filename in [*report.missing, *report.mismatched]:
        copy_file(client, source, target, filename, doc_groups, batch_size)
    for filename in report.bad_labels:
        if filename in doc_groups:
            set_group_for_file(client, target.collection_name, filename, doc_groups[filename])


def verify_candidate(
    client: QdrantClient,
    collection_name: str,
    *,
    repair_differences: bool = True,
    max_rounds: int = 3,
    batch_size: int | None = None,
    progress=print,
) -> AuditReport:
    """Compares `collection_name` against the live index and (optionally)
    repairs it, re-checking up to `max_rounds` times because ingestion may
    be changing both while this runs. A candidate that comes out clean is
    marked `ready`."""
    info = registry.get_version(collection_name)
    if info is None:
        raise ReindexError(f"'{collection_name}' is not a registered index version (see `status`)")
    live = registry.get_resolution(client, force=True).live
    if live.collection_name == collection_name:
        raise ReindexError(f"'{collection_name}' is the live index; verify a candidate or standby")
    target = info.spec

    report = AuditReport()
    for round_number in range(1, max_rounds + 1):
        report = audit(client, live, target)
        progress(f"verify round {round_number}: {report.summary()}")
        if report.clean or not repair_differences or round_number == max_rounds:
            break
        repair(client, live, target, report, batch_size)

    if report.clean and info.status in (registry.STATUS_BUILDING, registry.STATUS_READY):
        registry.record_verification(collection_name, report.target_points)
    return report


# ---------------------------------------------------------------------------
# Evaluation gate
# ---------------------------------------------------------------------------


def _default_evaluate_query(client, entry, use_rerank, top_k, collection):
    from eval.evaluate_retrieval import evaluate_query  # heavy imports (reranker); only needed here

    return evaluate_query(client, entry, use_rerank, top_k, collection=collection)


def evaluate_candidate(
    client: QdrantClient,
    collection_name: str,
    *,
    dataset_path: str | Path | None = None,
    top_k: int = 5,
    use_rerank: bool = False,
    tolerance: float | None = None,
    evaluate_fn=None,
) -> dict:
    """Runs the retrieval eval set against the live index and the candidate
    (each searched with ITS OWN embedding models) and records whether the
    candidate is at least as good, within `tolerance`, on precision, recall
    and MRR."""
    if registry.get_version(collection_name) is None:
        raise ReindexError(f"'{collection_name}' is not a registered index version")
    tolerance = settings.reindex_eval_tolerance if tolerance is None else tolerance
    evaluate_fn = evaluate_fn or _default_evaluate_query
    dataset = json.loads(Path(dataset_path or DEFAULT_EVAL_DATASET).read_text(encoding="utf-8"))
    if not dataset:
        raise ReindexError("The eval dataset is empty, so there is nothing to gate on (grow eval/eval_dataset.json)")

    live = registry.get_resolution(client, force=True).live.collection_name

    def averages(collection: str) -> dict:
        results = [evaluate_fn(client, entry, use_rerank, top_k, collection) for entry in dataset]
        return {m: sum(r[m] for r in results) / len(results) for m in _EVAL_METRICS}

    live_scores = averages(live)
    candidate_scores = averages(collection_name)
    passed = all(candidate_scores[m] >= live_scores[m] - tolerance for m in _EVAL_METRICS)
    summary = {
        "live_collection": live,
        "live": live_scores,
        "candidate": candidate_scores,
        "tolerance": tolerance,
        "queries": len(dataset),
        "top_k": top_k,
        "rerank": use_rerank,
    }
    registry.record_evaluation(collection_name, passed, summary)
    return {"passed": passed, **summary}


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def _dim_for(model: str, dim: int | None) -> int:
    if dim is not None:
        return dim
    if model in _NATIVE_EMBEDDING_DIMS:
        return _NATIVE_EMBEDDING_DIMS[model]
    raise ReindexError(f"Unknown native size for embedding model '{model}': pass --embedding-dim")


def build_candidate(
    client: QdrantClient,
    *,
    embedding_model: str | None = None,
    embedding_dim: int | None = None,
    sparse_model: str | None = None,
    source: str | None = None,
    notes: str | None = None,
    batch_size: int | None = None,
    settle_seconds: float | None = None,
    verify: bool = True,
    progress=print,
) -> tuple[registry.IndexVersionInfo, AuditReport | None]:
    """Creates a candidate index, starts dual-writing to it, backfills it and
    (by default) verifies it."""
    alias = settings.qdrant_collection
    in_flight = [
        v for v in registry.list_versions(alias) if v.status in (registry.STATUS_BUILDING, registry.STATUS_READY)
    ]
    if in_flight:
        raise ReindexError(
            f"'{in_flight[0].collection_name}' is already {in_flight[0].status}. "
            "switch to it, or `retire` it, before building another (one candidate at a time keeps "
            "every upload's write targets simple)."
        )

    live = registry.get_resolution(client, force=True).live
    source_spec = registry.resolve_index(client, source) if source else live
    model = embedding_model or settings.openai_embedding_model
    if embedding_model is None and embedding_dim is None:
        dim = settings.openai_embedding_dim  # an identical-models rebuild (e.g. to add group labels)
    else:
        dim = _dim_for(model, embedding_dim)
    spec = IndexSpec(
        collection_name=registry.next_collection_name(client, alias),
        embedding_model=model,
        embedding_dim=dim,
        sparse_model=sparse_model or settings.qdrant_sparse_model,
        payload_schema_version=GROUP_FILTER_SCHEMA_VERSION,
    )

    ensure_collection(client, spec.collection_name, spec)
    info = registry.register_version(
        spec, registry.STATUS_BUILDING, alias_name=alias, source_collection=source_spec.collection_name, notes=notes
    )
    registry.invalidate_resolution_cache()
    progress(f"registered {spec.collection_name} (building); live index is {live.collection_name}")

    # Let every worker/API process notice the candidate (they re-resolve at
    # most every index_resolution_ttl_s) before backfilling, so anything
    # ingested from now on reaches it. Whatever slips through is repaired by
    # verify.
    wait = settings.index_resolution_ttl_s + 1.0 if settle_seconds is None else settle_seconds
    if wait > 0:
        progress(f"waiting {wait:.0f}s for workers to start dual-writing")
        time.sleep(wait)

    try:
        backfill(client, source_spec, spec, batch_size, progress=progress)
    except Exception:
        registry.set_status(spec.collection_name, registry.STATUS_BUILDING, notes="backfill interrupted; run `resume`")
        raise
    report = verify_candidate(client, spec.collection_name, batch_size=batch_size, progress=progress) if verify else None
    return registry.get_version(spec.collection_name), report


def resume_candidate(client: QdrantClient, collection_name: str, batch_size: int | None = None, progress=print):
    """Continues an interrupted backfill (already-copied points are skipped)."""
    info = registry.get_version(collection_name)
    if info is None or info.status != registry.STATUS_BUILDING:
        raise ReindexError(f"'{collection_name}' is not a building candidate")
    source_spec = registry.resolve_index(client, info.source_collection) if info.source_collection else (
        registry.get_resolution(client, force=True).live
    )
    backfill(client, source_spec, info.spec, batch_size, progress=progress)
    return verify_candidate(client, collection_name, batch_size=batch_size, progress=progress)


def switch_to(
    client: QdrantClient,
    collection_name: str,
    *,
    skip_eval: bool = False,
    reverify: bool = True,
    confirm_legacy_delete: bool = False,
    allow_standby: bool = False,
    progress=print,
) -> registry.IndexVersionInfo:
    """Makes `collection_name` the live index with one atomic alias update."""
    alias = settings.qdrant_collection
    info = registry.get_version(collection_name)
    if info is None:
        raise ReindexError(f"'{collection_name}' is not a registered index version")
    if info.status == registry.STATUS_LIVE:
        raise ReindexError(f"'{collection_name}' is already live")
    allowed = (registry.STATUS_READY, registry.STATUS_STANDBY) if allow_standby else (registry.STATUS_READY,)
    if info.status not in allowed:
        raise ReindexError(
            f"'{collection_name}' is {info.status}; only a `ready` index can be switched to "
            "(run `verify` until it is clean)."
        )
    if info.status == registry.STATUS_READY and not skip_eval and info.eval_passed is not True:
        raise ReindexError(
            "The retrieval-eval gate has not passed for this index "
            f"(eval_passed={info.eval_passed}). Run `evaluate {collection_name}`, or pass --skip-eval "
            "to switch without it."
        )

    if reverify:
        progress("re-verifying immediately before the switch")
        report = verify_candidate(client, collection_name, repair_differences=True, progress=progress)
        if not report.clean:
            raise ReindexError(f"Index still differs from live after repair ({report.summary()}); not switching.")

    current = get_alias_target(client, alias)
    if current is None and collection_exists(client, alias):
        # The alias name is currently a plain collection (the layout before
        # index versions). Qdrant can't rename it, so it has to be deleted
        # for the alias to take its name - a gap of a few milliseconds during
        # which searches/writes for it fail. Do this with workers paused.
        if not confirm_legacy_delete:
            raise ReindexError(
                f"'{alias}' is a plain collection, not an alias. Switching replaces it: it is DELETED and the "
                "alias created in its place, a brief interruption during which searches and uploads fail. "
                "Pause the workers, then re-run with --confirm-delete-legacy."
            )
        try:
            snapshot = client.create_snapshot(collection_name=alias)
            progress(f"snapshot of legacy collection taken: {snapshot}")
        except Exception as exc:  # best effort: local/in-memory Qdrant has no snapshots
            logger.warning("legacy_snapshot_failed", extra={"error": repr(exc)})
            progress(f"WARNING: could not snapshot the legacy collection first ({exc!r})")
        delete_collection(client, alias)

    set_alias(client, alias, collection_name)
    live = registry.promote_to_live(collection_name)
    registry.invalidate_resolution_cache()
    clear_response_cache()
    progress(f"{alias} now points at {collection_name}")
    return live


def rollback(client: QdrantClient, to: str | None = None, *, reverify: bool = True, progress=print) -> registry.IndexVersionInfo:
    """Re-points the alias at the previous live index (a standby, still
    current because it kept receiving writes)."""
    standbys = registry.list_versions(statuses=(registry.STATUS_STANDBY,))
    if to is None:
        if not standbys:
            raise ReindexError("There is no standby index to roll back to")
        to = max(standbys, key=lambda v: v.went_live_at or v.created_at).collection_name
    return switch_to(client, to, skip_eval=True, reverify=reverify, allow_standby=True, progress=progress)


def retire(client: QdrantClient, collection_name: str, *, delete_data: bool = False, progress=print) -> registry.IndexVersionInfo:
    info = registry.get_version(collection_name)
    if info is None:
        raise ReindexError(f"'{collection_name}' is not a registered index version")
    alias = settings.qdrant_collection
    if info.status == registry.STATUS_LIVE or get_alias_target(client, alias) == collection_name:
        raise ReindexError(f"'{collection_name}' is live; switch or roll back first")
    retired = registry.set_status(collection_name, registry.STATUS_RETIRED)
    registry.invalidate_resolution_cache()
    progress(f"{collection_name} retired: it no longer receives writes")
    if delete_data:
        for name in (collection_name, f"{collection_name}_staging"):
            if collection_exists(client, name):
                delete_collection(client, name)
                progress(f"deleted collection {name}")
    return retired


def estimate(client: QdrantClient, source: str | None = None, price_per_million_tokens: float | None = None) -> dict:
    """Size of the job: points, rough token count (chars/4) and, given a
    price, the embedding cost of re-embedding everything."""
    spec = registry.resolve_index(client, source or settings.qdrant_collection)
    points = chars = 0
    for page in scroll_points(client, spec.collection_name, 512, with_payload=["child_text"], with_vectors=False):
        for point in page:
            points += 1
            chars += len((point.payload or {}).get("child_text") or "")
    tokens = chars // 4
    result = {"collection": spec.collection_name, "points": points, "approx_tokens": tokens}
    if price_per_million_tokens is not None:
        result["approx_cost_usd"] = round(tokens / 1_000_000 * price_per_million_tokens, 4)
    return result


def status_report(client: QdrantClient) -> dict:
    alias = settings.qdrant_collection
    alias_target = get_alias_target(client, alias)
    registered = registry.list_versions(alias)
    registered_names = {v.collection_name for v in registered}
    in_qdrant = {c.name for c in client.get_collections().collections}
    notes = []
    if alias_target is None and collection_exists(client, alias):
        notes.append(f"'{alias}' is a plain collection, not an alias (pre-versioning layout): see the runbook")
    live_rows = [v.collection_name for v in registered if v.status == registry.STATUS_LIVE]
    if alias_target and live_rows != [alias_target]:
        notes.append(f"registry says live={live_rows} but the alias points at {alias_target}: run `heal`")
    for name in sorted(in_qdrant - registered_names):
        if name.startswith(f"{alias}__v"):
            notes.append(f"collection {name} exists in Qdrant but is not registered")
    for v in registered:
        if v.status != registry.STATUS_RETIRED and v.collection_name not in in_qdrant:
            notes.append(f"{v.collection_name} is {v.status} in the registry but missing from Qdrant")
    return {"alias": alias, "alias_target": alias_target, "versions": registered, "notes": notes}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_status(report: dict) -> None:
    print(f"alias {report['alias']} -> {report['alias_target'] or '(none)'}")
    for v in report["versions"]:
        print(
            f"  {v.collection_name:<32} {v.status:<9} {v.embedding_model} d={v.embedding_dim} "
            f"sparse={v.sparse_model} schema={v.payload_schema_version} points={v.point_count} eval={v.eval_passed}"
        )
    for note in report["notes"]:
        print(f"  ! {note}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.reindex", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="show the alias, every index version, and anything inconsistent")
    sub.add_parser("heal", help="make the registry agree with where the alias actually points")

    p = sub.add_parser("estimate", help="size (and optional cost) of re-embedding the live index")
    p.add_argument("--price-per-million-tokens", type=float)

    p = sub.add_parser("build", help="create a candidate index, dual-write to it, backfill and verify it")
    p.add_argument("--embedding-model")
    p.add_argument("--embedding-dim", type=int)
    p.add_argument("--sparse-model")
    p.add_argument("--source", help="collection to copy from (default: the live index)")
    p.add_argument("--note")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--settle-seconds", type=float)
    p.add_argument("--no-verify", action="store_true")

    p = sub.add_parser("resume", help="continue an interrupted backfill, then verify")
    p.add_argument("collection")
    p.add_argument("--batch-size", type=int)

    p = sub.add_parser("verify", help="compare a candidate/standby with the live index, repairing differences")
    p.add_argument("collection")
    p.add_argument("--no-repair", action="store_true")

    p = sub.add_parser("evaluate", help="run the retrieval eval set against live and the candidate")
    p.add_argument("collection")
    p.add_argument("--dataset")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--rerank", action="store_true")

    p = sub.add_parser("switch", help="make a ready candidate the live index")
    p.add_argument("collection")
    p.add_argument("--skip-eval", action="store_true", help="switch even though the eval gate hasn't passed")
    p.add_argument("--no-reverify", action="store_true")
    p.add_argument("--confirm-delete-legacy", action="store_true")

    p = sub.add_parser("rollback", help="re-point the alias at the previous live index")
    p.add_argument("--to")
    p.add_argument("--no-reverify", action="store_true")

    p = sub.add_parser("retire", help="stop writing to an index (and optionally delete it)")
    p.add_argument("collection")
    p.add_argument("--delete-collection", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    client = get_qdrant_client()
    try:
        if args.command == "status":
            _print_status(status_report(client))
        elif args.command == "heal":
            print(f"alias target: {registry.heal_registry(client)}")
        elif args.command == "estimate":
            print(json.dumps(estimate(client, price_per_million_tokens=args.price_per_million_tokens), indent=2))
        elif args.command == "build":
            info, report = build_candidate(
                client,
                embedding_model=args.embedding_model,
                embedding_dim=args.embedding_dim,
                sparse_model=args.sparse_model,
                source=args.source,
                notes=args.note,
                batch_size=args.batch_size,
                settle_seconds=args.settle_seconds,
                verify=not args.no_verify,
            )
            print(f"{info.collection_name}: {info.status}")
            if report is not None and not report.clean:
                print(f"NOT clean: {report.summary()}")
                return 1
        elif args.command == "resume":
            report = resume_candidate(client, args.collection, args.batch_size)
            print("clean" if report.clean else f"NOT clean: {report.summary()}")
            return 0 if report.clean else 1
        elif args.command == "verify":
            report = verify_candidate(client, args.collection, repair_differences=not args.no_repair)
            print("clean" if report.clean else f"NOT clean: {report.summary()}")
            return 0 if report.clean else 1
        elif args.command == "evaluate":
            result = evaluate_candidate(
                client, args.collection, dataset_path=args.dataset, top_k=args.top_k, use_rerank=args.rerank
            )
            print(json.dumps(result, indent=2))
            return 0 if result["passed"] else 1
        elif args.command == "switch":
            switch_to(
                client,
                args.collection,
                skip_eval=args.skip_eval,
                reverify=not args.no_reverify,
                confirm_legacy_delete=args.confirm_delete_legacy,
            )
        elif args.command == "rollback":
            rollback(client, args.to, reverify=not args.no_reverify)
        elif args.command == "retire":
            retire(client, args.collection, delete_data=args.delete_collection)
    except ReindexError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
