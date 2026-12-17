"""Vector index versions: which physical Qdrant collection is live, which
models built it, and which other collections must also receive writes.

Why this exists
---------------
A change to the embedding model, vector size, chunking or index settings
means every vector must be rebuilt. Doing that in place means downtime or a
half-empty index. Instead:

* The application only ever names an ALIAS (settings.qdrant_collection,
  default "research_papers"). Qdrant points the alias at a physical,
  versioned collection ("research_papers__v2").
* A new version is built next to the live one (app.reindex), checked, and
  then made live by re-pointing the alias in one atomic request. Rolling
  back is the same request in reverse.
* Each physical collection has an immutable row in `index_versions`
  recording the embedding model, dimension and sparse model its vectors
  were built with.

The consistency rule (the whole point of this module)
-----------------------------------------------------
A query must be embedded with the SAME models that built the collection it
searches, or every search silently returns nonsense. So the query path never
asks "what is the configured model?" - it asks Qdrant which physical
collection the alias points at and takes the models from THAT collection's
row. Collection and models are therefore one unit, even while the alias is
being switched, even if the Postgres `status` column lags behind (that
column is repaired by `heal_registry`, but nothing on the query path depends
on it). A replica that hasn't noticed a switch yet keeps querying the OLD
collection with the OLD model - consistent, merely not yet new.

Write targets
-------------
While a candidate is being built, uploads and deletions must reach it too,
or it would be stale on arrival. Writes therefore go to the live collection
plus every registered index in status building / ready / standby (a standby
is the previous live index, kept current so rolling back doesn't lose
documents ingested since the switch). Live-collection failures propagate;
failures against the others are counted and repaired by `reindex verify`.
"""

import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from qdrant_client import QdrantClient
from sqlalchemy import select, text

from app.cache import clear_response_cache
from app.config import settings
from app.db import get_session
from app.logging_config import get_logger
from app.metrics import INDEX_RESOLUTION_ERRORS, INDEX_SERVING_CHANGES
from app.models import IndexVersion
from app.qdrant_store import (
    GROUP_FILTER_SCHEMA_VERSION,
    LEGACY_SCHEMA_VERSION,
    IndexSpec,
    collection_exists,
    default_index_spec,
    delete_collection,
    ensure_collection,
    get_alias_target,
    get_qdrant_client,
    set_alias,
)

logger = get_logger(__name__)

STATUS_BUILDING = "building"
STATUS_READY = "ready"
STATUS_LIVE = "live"
STATUS_STANDBY = "standby"
STATUS_RETIRED = "retired"
STATUS_FAILED = "failed"

# Statuses that still receive writes (see module docstring).
ACTIVE_WRITE_STATUSES = (STATUS_BUILDING, STATUS_READY, STATUS_LIVE, STATUS_STANDBY)

# Arbitrary fixed key for the advisory lock serializing first-start
# bootstrap across replicas (same pattern as app.dedup).
_BOOTSTRAP_LOCK_KEY = 7_203_118_451_900_231


class IndexUnavailable(RuntimeError):
    """Neither the alias nor a collection of that name exists."""


@dataclass(frozen=True)
class IndexVersionInfo:
    id: str
    alias_name: str
    collection_name: str
    status: str
    embedding_model: str
    embedding_dim: int
    sparse_model: str
    payload_schema_version: int
    source_collection: str | None
    point_count: int | None
    eval_passed: bool | None
    eval_summary: dict | None
    notes: str | None
    created_at: datetime | None
    built_at: datetime | None
    went_live_at: datetime | None
    retired_at: datetime | None

    @property
    def spec(self) -> IndexSpec:
        return _spec_from(self)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _spec_from(row) -> IndexSpec:
    return IndexSpec(
        collection_name=row.collection_name,
        embedding_model=row.embedding_model,
        embedding_dim=row.embedding_dim,
        sparse_model=row.sparse_model,
        payload_schema_version=row.payload_schema_version,
    )


def _info(row: IndexVersion) -> IndexVersionInfo:
    return IndexVersionInfo(
        id=row.id,
        alias_name=row.alias_name,
        collection_name=row.collection_name,
        status=row.status,
        embedding_model=row.embedding_model,
        embedding_dim=row.embedding_dim,
        sparse_model=row.sparse_model,
        payload_schema_version=row.payload_schema_version,
        source_collection=row.source_collection,
        point_count=row.point_count,
        eval_passed=row.eval_passed,
        eval_summary=row.eval_summary,
        notes=row.notes,
        created_at=row.created_at,
        built_at=row.built_at,
        went_live_at=row.went_live_at,
        retired_at=row.retired_at,
    )


# ---------------------------------------------------------------------------
# Registry reads / writes
# ---------------------------------------------------------------------------


def get_version(collection_name: str) -> IndexVersionInfo | None:
    with get_session() as session:
        row = session.execute(
            select(IndexVersion).where(IndexVersion.collection_name == collection_name)
        ).scalar_one_or_none()
        return _info(row) if row is not None else None


def list_versions(alias_name: str | None = None, statuses: tuple[str, ...] | None = None) -> list[IndexVersionInfo]:
    alias = alias_name or settings.qdrant_collection
    with get_session() as session:
        stmt = select(IndexVersion).where(IndexVersion.alias_name == alias).order_by(IndexVersion.created_at)
        if statuses:
            stmt = stmt.where(IndexVersion.status.in_(statuses))
        return [_info(row) for row in session.execute(stmt).scalars()]


def register_version(
    spec: IndexSpec,
    status: str = STATUS_BUILDING,
    *,
    alias_name: str | None = None,
    source_collection: str | None = None,
    notes: str | None = None,
) -> IndexVersionInfo:
    with get_session() as session:
        row = IndexVersion(
            alias_name=alias_name or settings.qdrant_collection,
            collection_name=spec.collection_name,
            status=status,
            embedding_model=spec.embedding_model,
            embedding_dim=spec.embedding_dim,
            sparse_model=spec.sparse_model,
            payload_schema_version=spec.payload_schema_version,
            source_collection=source_collection,
            notes=notes,
        )
        if status == STATUS_LIVE:
            row.went_live_at = _utcnow()
        session.add(row)
        session.flush()
        return _info(row)


def set_status(collection_name: str, status: str, *, notes: str | None = None) -> IndexVersionInfo:
    with get_session() as session:
        row = _require(session, collection_name)
        row.status = status
        if status == STATUS_RETIRED:
            row.retired_at = _utcnow()
        if notes is not None:
            row.notes = notes
        session.flush()
        return _info(row)


def record_verification(collection_name: str, point_count: int) -> IndexVersionInfo:
    """A candidate that passed verification becomes `ready` (from building)."""
    with get_session() as session:
        row = _require(session, collection_name)
        if row.status == STATUS_BUILDING:
            row.status = STATUS_READY
        row.point_count = point_count
        row.built_at = _utcnow()
        session.flush()
        return _info(row)


def record_evaluation(collection_name: str, passed: bool, summary: dict) -> IndexVersionInfo:
    with get_session() as session:
        row = _require(session, collection_name)
        row.eval_passed = passed
        row.eval_summary = summary
        session.flush()
        return _info(row)


def promote_to_live(collection_name: str) -> IndexVersionInfo:
    """Marks `collection_name` live and the previous live version standby, in
    one transaction (the partial unique index allows only one live row per
    alias, hence the explicit flush between the two updates)."""
    with get_session() as session:
        target = _require(session, collection_name)
        _promote_in_session(session, target)
        return _info(target)


def _promote_in_session(session, target: IndexVersion) -> None:
    others = session.execute(
        select(IndexVersion).where(
            IndexVersion.alias_name == target.alias_name,
            IndexVersion.status == STATUS_LIVE,
            IndexVersion.collection_name != target.collection_name,
        )
    ).scalars().all()
    for other in others:
        other.status = STATUS_STANDBY
    session.flush()
    target.status = STATUS_LIVE
    target.retired_at = None
    if target.went_live_at is None or others:
        target.went_live_at = _utcnow()
    session.flush()


def _require(session, collection_name: str) -> IndexVersion:
    row = session.execute(
        select(IndexVersion).where(IndexVersion.collection_name == collection_name)
    ).scalar_one_or_none()
    if row is None:
        raise LookupError(f"No index version registered for collection '{collection_name}'")
    return row


def next_collection_name(client: QdrantClient, alias_name: str | None = None) -> str:
    """research_papers -> research_papers__v<N+1>, N being the highest version
    number seen in the registry or among Qdrant's collections."""
    alias = alias_name or settings.qdrant_collection
    pattern = re.compile(rf"^{re.escape(alias)}__v(\d+)$")
    names = {c.name for c in client.get_collections().collections}
    with get_session() as session:
        names.update(session.execute(select(IndexVersion.collection_name)).scalars())
    highest = 0
    for name in names:
        match = pattern.match(name)
        if match:
            highest = max(highest, int(match.group(1)))
    return f"{alias}__v{highest + 1}"


def heal_registry(client: QdrantClient | None = None) -> str | None:
    """Makes the registry's `status` column agree with Qdrant's alias, which
    is the authority on what is live. Covers a crash between the alias switch
    and the table update, and a collection someone aliased by hand. Returns
    the live physical collection name (None if the alias doesn't exist)."""
    client = client or get_qdrant_client()
    alias = settings.qdrant_collection
    physical = get_alias_target(client, alias)
    if physical is None:
        return None
    with get_session() as session:
        _heal_in_session(session, alias, physical)
    invalidate_resolution_cache()
    return physical


def _heal_in_session(session, alias: str, physical: str) -> None:
    row = session.execute(select(IndexVersion).where(IndexVersion.collection_name == physical)).scalar_one_or_none()
    if row is None:
        # Aliased by hand / predates the registry: record it as the legacy
        # layout (we cannot know its points carry document_group_id).
        spec = default_index_spec(physical, LEGACY_SCHEMA_VERSION)
        row = IndexVersion(
            alias_name=alias,
            collection_name=physical,
            status=STATUS_STANDBY,
            embedding_model=spec.embedding_model,
            embedding_dim=spec.embedding_dim,
            sparse_model=spec.sparse_model,
            payload_schema_version=spec.payload_schema_version,
            notes="auto-registered: collection was aliased without a registry row",
        )
        session.add(row)
        session.flush()
        logger.warning("index_version_auto_registered", extra={"collection": physical})
    if row.status != STATUS_LIVE or row.alias_name != alias:
        row.alias_name = alias
        _promote_in_session(session, row)
        logger.warning("index_registry_healed", extra={"collection": physical})


# ---------------------------------------------------------------------------
# Resolution (query + write path)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexResolution:
    live: IndexSpec
    # live first, then every other index that must receive writes.
    targets: tuple[IndexSpec, ...]


_state_lock = threading.Lock()
_cached: IndexResolution | None = None
_cached_until: float = 0.0


def invalidate_resolution_cache() -> None:
    """Forces the next resolution to re-check Qdrant and the registry (the
    previous value is kept for change detection and as a fallback)."""
    global _cached_until
    with _state_lock:
        _cached_until = 0.0


def _resolve(client: QdrantClient) -> IndexResolution:
    alias = settings.qdrant_collection
    physical = get_alias_target(client, alias)
    if physical is None:
        if not collection_exists(client, alias):
            raise IndexUnavailable(f"Neither an alias nor a collection named '{alias}' exists in Qdrant")
        physical = alias  # legacy: a plain collection of that name, no alias yet

    with get_session() as session:
        active = session.execute(
            select(IndexVersion)
            .where(IndexVersion.alias_name == alias, IndexVersion.status.in_(ACTIVE_WRITE_STATUSES))
            .order_by(IndexVersion.created_at)
        ).scalars().all()
        own = session.execute(
            select(IndexVersion).where(IndexVersion.collection_name == physical)
        ).scalar_one_or_none()
        by_name = {row.collection_name: _spec_from(row) for row in active}
        live = _spec_from(own) if own is not None else default_index_spec(physical)

    extras = tuple(spec for name, spec in by_name.items() if name != physical)
    return IndexResolution(live=live, targets=(live, *extras))


def get_resolution(client: QdrantClient | None = None, force: bool = False) -> IndexResolution:
    global _cached, _cached_until
    now = time.monotonic()
    with _state_lock:
        if not force and _cached is not None and now < _cached_until:
            return _cached
        previous = _cached
    try:
        fresh = _resolve(client or get_qdrant_client())
    except Exception:
        INDEX_RESOLUTION_ERRORS.inc()
        if previous is not None and not force:
            logger.warning("index_resolution_failed_using_previous", exc_info=True)
            with _state_lock:
                _cached_until = now + min(settings.index_resolution_ttl_s, 1.0)
            return previous
        raise
    with _state_lock:
        _cached = fresh
        _cached_until = now + settings.index_resolution_ttl_s
    if previous is not None and previous.live.collection_name != fresh.live.collection_name:
        INDEX_SERVING_CHANGES.inc()
        logger.warning(
            "serving_index_changed",
            extra={"previous": previous.live.collection_name, "current": fresh.live.collection_name},
        )
        clear_response_cache()
    return fresh


def get_serving_index(client: QdrantClient | None = None) -> IndexSpec:
    return get_resolution(client).live


def resolve_index(client: QdrantClient, collection_name: str) -> IndexSpec:
    """The spec to use for a logical collection name. The alias resolves to
    whatever is live; any other name is treated as a specific physical
    collection (used to evaluate a candidate before it goes live) and takes
    its models from its own registry row."""
    if collection_name == settings.qdrant_collection:
        return get_serving_index(client)
    info = get_version(collection_name)
    return info.spec if info is not None else default_index_spec(collection_name)


def get_write_targets(client: QdrantClient, collection_name: str) -> tuple[IndexSpec, ...]:
    """Every physical collection a write for `collection_name` must reach.
    The first is the one whose failure must fail the write."""
    if collection_name == settings.qdrant_collection:
        return get_resolution(client).targets
    return (resolve_index(client, collection_name),)


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------


def bootstrap_serving_index(client: QdrantClient | None = None) -> IndexSpec:
    """Run at API and worker startup in place of ensure_collection:

    * alias exists            -> make sure the registry agrees with it.
    * nothing exists          -> create <alias>__v1 (tenant-indexed layout),
                                 point the alias at it, register it live.
    * a plain collection named
      like the alias (the layout before index versions):
        - empty              -> replaced by the above (nothing to lose).
        - has data           -> left serving AS IS (filename-list filtering,
                                 configured models) so an upgrade breaks
                                 nothing. `python -m app.reindex build` then
                                 `switch` migrates it - see the runbook.

    Serialized across replicas with a Postgres advisory lock, so ten
    containers starting at once create exactly one collection.
    """
    client = client or get_qdrant_client()
    alias = settings.qdrant_collection
    with get_session() as session:
        session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _BOOTSTRAP_LOCK_KEY})

        physical = get_alias_target(client, alias)
        if physical is None and collection_exists(client, alias):
            existing_points = client.count(collection_name=alias, exact=True).count
            if existing_points == 0:
                delete_collection(client, alias)
                logger.info("empty_legacy_collection_replaced", extra={"collection": alias})
            else:
                logger.warning(
                    "legacy_unaliased_collection_in_use",
                    extra={"collection": alias, "points": existing_points},
                )
                invalidate_resolution_cache()
                return default_index_spec(alias)

        if physical is None:
            live_row = session.execute(
                select(IndexVersion).where(IndexVersion.alias_name == alias, IndexVersion.status == STATUS_LIVE)
            ).scalar_one_or_none()
            if live_row is not None:
                # Registry remembers a live index whose collection is gone
                # (e.g. Qdrant's storage was wiped): recreate that same one.
                spec = _spec_from(live_row)
            else:
                spec = IndexSpec(
                    collection_name=next_collection_name(client, alias),
                    embedding_model=settings.openai_embedding_model,
                    embedding_dim=settings.openai_embedding_dim,
                    sparse_model=settings.qdrant_sparse_model,
                    payload_schema_version=GROUP_FILTER_SCHEMA_VERSION,
                )
            ensure_collection(client, spec.collection_name, spec)
            set_alias(client, alias, spec.collection_name)
            physical = spec.collection_name
            if live_row is None:
                # Registered here, with its real (tenant-indexed) layout, so
                # the heal step below doesn't mistake it for a legacy one.
                session.add(
                    IndexVersion(
                        alias_name=alias,
                        collection_name=spec.collection_name,
                        status=STATUS_LIVE,
                        embedding_model=spec.embedding_model,
                        embedding_dim=spec.embedding_dim,
                        sparse_model=spec.sparse_model,
                        payload_schema_version=spec.payload_schema_version,
                        went_live_at=_utcnow(),
                    )
                )
                session.flush()
            logger.info("serving_index_created", extra={"alias": alias, "collection": physical})

        _heal_in_session(session, alias, physical)

    invalidate_resolution_cache()
    return get_serving_index(client)
