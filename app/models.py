"""SQLAlchemy ORM models backing app/db.py's PostgreSQL-backed persistence
layer - the first real database this project has had (everything before
this lived in Qdrant, DuckDB, JSON-lines files, or process-local in-memory
caches).

Phase 1 of the UI-module build defined User; Phase 2 added Document/
DocumentEvent; Phase 3 adds QuerySession/QueryMessage/CallCost. Phase 4
(ACCESS_CONTROL_DESIGN.md) adds User Groups, Document Groups, and the
grant/membership tables joining them - see that document for the full
rationale behind every field below.

Every String column below carries an explicit length - Postgres doesn't
require one (unlike some other databases), but bounding it documents a
realistic real-world limit instead of leaving it open-ended; anything that
can hold arbitrarily long free text (descriptions, messages, answer
content) uses Text (-> Postgres TEXT) instead of a bounded VARCHAR.

Two audit-field tiers are used, applied uniformly (ACCESS_CONTROL_DESIGN.md
sec.9):
- "Full" (editable entities - UserGroup, DocumentGroup): created_by,
  created_at, updated_by, updated_at, is_deactivated, deactivated_by,
  deactivated_at.
- "Grant" (pure join/membership tables - GroupMembership,
  DocumentGroupUserGroupAssociation): created_by, created_at,
  is_deactivated, deactivated_by, deactivated_at.

Neither tier is enforced by a DB-level uniqueness/CHECK constraint for "only
one active row per key" - consistent with this file's existing philosophy
(no relationship(), no enforced FKs - see app/db.py) of leaving invariants
like that to application code (see app/user_groups.py, app/document_groups.py)
rather than the schema.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# UUIDs (_uuid_str) are always exactly 36 characters; every id/FK column
# below uses this length rather than repeating the literal.
_ID_LEN = 36


class Base(DeclarativeBase):
    pass


def _uuid_str() -> str:
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(_ID_LEN), primary_key=True, default=_uuid_str)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(100), nullable=False)
    # "user" | "admin" - checked by app.auth.require_admin.
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="user")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    # Who onboarded this account - nullable because the very first admin
    # (scripts/create_admin.py) and any account that predates this column
    # have no such actor.
    created_by: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("users.id"), nullable=True)


class UserGroup(Base):
    """A group of Users sharing query/upload access to Document Groups
    (ACCESS_CONTROL_DESIGN.md secs.1-2). Every user belongs to at least one
    of these; there is no field distinguishing how a group came to exist
    (onboarding-created vs. later self-service creation) - only who
    currently owns it (owner_id), read directly with no separate "role" on
    membership rows to keep in sync with it."""

    __tablename__ = "user_groups"

    id: Mapped[str] = mapped_column(String(_ID_LEN), primary_key=True, default=_uuid_str)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    owner_id: Mapped[str] = mapped_column(String(_ID_LEN), ForeignKey("users.id"), nullable=False, index=True)
    created_by: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_by: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("users.id"), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)
    is_deactivated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    deactivated_by: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("users.id"), nullable=True)
    deactivated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class GroupMembership(Base):
    """Joins a User to a UserGroup. Unique on (user_id, user_group_id) for
    the active row - enforced in app.user_groups, not a DB constraint (see
    this module's docstring): a partial/conditional "unique among active
    rows only" index adds real complexity for comparatively little benefit
    here, and this codebase's convention is app-level invariant checks
    instead."""

    __tablename__ = "group_memberships"

    id: Mapped[str] = mapped_column(String(_ID_LEN), primary_key=True, default=_uuid_str)
    # No FK to users.id: a member can be a service (X-API-KEY) principal,
    # whose synthetic "service:<hash>" id has no users row
    # (ACCESS_CONTROL_DESIGN.md sec.5).
    user_id: Mapped[str] = mapped_column(String(_ID_LEN), nullable=False, index=True)
    user_group_id: Mapped[str] = mapped_column(String(_ID_LEN), ForeignKey("user_groups.id"), nullable=False, index=True)
    created_by: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    is_deactivated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    deactivated_by: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("users.id"), nullable=True)
    deactivated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class OnboardingRequest(Base):
    """A group owner's request to bring a genuinely new person onto the
    system (ACCESS_CONTROL_DESIGN.md sec.3) - the one action in the group-
    growth flow that needs Admin approval, since account creation is the
    step with real blast radius. Approval is atomic: it creates the User
    and its GroupMembership in the same action, so there is no intermediate
    "approved but not yet a member" state and thus no extra status value
    for it."""

    __tablename__ = "onboarding_requests"

    id: Mapped[str] = mapped_column(String(_ID_LEN), primary_key=True, default=_uuid_str)
    requested_by: Mapped[str] = mapped_column(String(_ID_LEN), ForeignKey("users.id"), nullable=False, index=True)
    target_email: Mapped[str] = mapped_column(String(255), nullable=False)
    target_user_group_id: Mapped[str] = mapped_column(String(_ID_LEN), ForeignKey("user_groups.id"), nullable=False)
    # PENDING | APPROVED | REJECTED
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="PENDING", index=True)
    reviewed_by: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("users.id"), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    decision_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class DocumentGroup(Base):
    """A collection of Documents (ACCESS_CONTROL_DESIGN.md sec.4) - the unit
    User Groups are granted access to. Created and owned by whoever creates
    it (any real authenticated user, not just Admin) - owner_id mirrors
    UserGroup.owner_id for that case: set automatically at creation, read
    directly with no separate "role" field, and it's what gates edit/
    deactivate/associate-management (Admin retains its unconditional
    override on top). Unlike UserGroup, owner_id is nullable: the one
    system-created group (get_or_create_default_document_group's "Default"
    bucket for direct-S3-drop ingestion and pre-cutover backfill) has no
    single human owner and stays admin-managed-only, the same as every
    Document Group was before this - and it's created at app startup,
    possibly before any Admin account even exists yet to fall back to.
    content_version is a monotonic counter bumped atomically whenever a
    document finishes processing into, or is deleted from, this group; it
    exists purely so a cache key computed against this group's old contents
    becomes unreachable the instant its contents change (app.cache has no
    delete/evict-by-key method - see ACCESS_CONTROL_DESIGN.md sec.5)."""

    __tablename__ = "document_groups"

    id: Mapped[str] = mapped_column(String(_ID_LEN), primary_key=True, default=_uuid_str)
    name: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    owner_id: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("users.id"), nullable=True, index=True)
    content_version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_by: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_by: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("users.id"), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)
    is_deactivated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    deactivated_by: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("users.id"), nullable=True)
    deactivated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class DocumentGroupUserGroupAssociation(Base):
    """Grants a UserGroup query/upload access to a DocumentGroup. Unique on
    (document_group_id, user_group_id) for the active row - see
    GroupMembership's docstring for why that's an app-level, not DB-level,
    invariant here."""

    __tablename__ = "document_group_user_group_associations"

    id: Mapped[str] = mapped_column(String(_ID_LEN), primary_key=True, default=_uuid_str)
    document_group_id: Mapped[str] = mapped_column(String(_ID_LEN), ForeignKey("document_groups.id"), nullable=False, index=True)
    user_group_id: Mapped[str] = mapped_column(String(_ID_LEN), ForeignKey("user_groups.id"), nullable=False, index=True)
    created_by: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    is_deactivated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    deactivated_by: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("users.id"), nullable=True)
    deactivated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Document(Base):
    """One row per ingested-or-in-flight PDF, keyed by its S3 object_key -
    the same key worker.py already threads through every pipeline function
    as `filename`. owner_user_id is nullable because a PDF can land in S3
    without going through POST /documents (dropped in directly, or
    uploaded before this table existed) - see app.doc_status's fallback
    creation path. It is informational/audit only as of
    ACCESS_CONTROL_DESIGN.md - access control runs entirely off
    document_group_id now.

    document_group_id is required (every document belongs to exactly one
    Document Group) and declared nullable=False - safe for a fresh
    database with no pre-existing rows to backfill; an environment
    migrating from an older schema uses scripts/migrate_access_control.py
    to backfill existing rows before this constraint would ever reject one
    (see that script's docstring for why it adds the column nullable first
    on a table that already has data, then backfills)."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(_ID_LEN), primary_key=True, default=_uuid_str)
    object_key: Mapped[str] = mapped_column(String(1024), unique=True, index=True, nullable=False)
    original_filename: Mapped[str] = mapped_column(String(500), nullable=False)
    # No FK to users.id: POST /documents records whichever principal uploaded
    # it, and service/anonymous principals have no users row.
    owner_user_id: Mapped[str | None] = mapped_column(String(_ID_LEN), nullable=True)
    document_group_id: Mapped[str] = mapped_column(String(_ID_LEN), ForeignKey("document_groups.id"), nullable=False, index=True)
    # uploaded -> parsing -> chunking -> embedding -> indexing -> done, or
    # failed/duplicate/deleted - see app.doc_status for the exact set.
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="uploaded")
    status_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Set when app.dedup's near-duplicate detector matches this document
    # against a newer upload in the same Document Group (worker.py treats
    # that as a new version of the same paper, e.g. a revised arXiv
    # preprint) - see worker.py's _handle_duplicate. Points at the
    # # document.id (not object_key) of the newer version; status becomes
    # STATUS_SUPERSEDED at the same time. Never set back to None.
    superseded_by_document_id: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("documents.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class DocumentEvent(Base):
    """Append-only per-document stage log - what GET /documents/{id}/events/
    stream tails to drive the UI's live processing-stage view. Never
    updated or deleted except as part of a full document deletion (see
    ACCESS_CONTROL_DESIGN.md sec.4 - there's no ON DELETE CASCADE, so
    app.doc_status.delete_document_row deletes these explicitly first),
    so a client can safely resume from `after_id` without missing or
    double-seeing an event."""

    __tablename__ = "document_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(String(_ID_LEN), ForeignKey("documents.id"), nullable=False, index=True)
    stage: Mapped[str] = mapped_column(String(50), nullable=False)
    message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class QuerySession(Base):
    """One row per query-box conversation ("multiple query session
    options"). owner_user_id is non-nullable - unlike Document, a session
    can only ever be created through POST /sessions by an authenticated
    caller, so there's no direct-S3-upload-style path that creates one
    without an owner."""

    __tablename__ = "query_sessions"

    id: Mapped[str] = mapped_column(String(_ID_LEN), primary_key=True, default=_uuid_str)
    # No FK to users.id: any principal (including service/anonymous ones,
    # which have no users row) can own a chat session.
    owner_user_id: Mapped[str] = mapped_column(String(_ID_LEN), nullable=False, index=True)
    title: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class QueryMessage(Base):
    """One row per turn (user question or assistant answer) within a
    QuerySession. trace_id is nullable only because a row could in
    principle be inserted before a trace_id is known - in practice
    app.query_sessions.add_message is always called with one already.

    user_group_id/document_group_id record what the caller stated for THIS
    turn, not the session as a whole - ACCESS_CONTROL_DESIGN.md sec.5 lets a
    session move between groups turn to turn. Both are nullable: rows
    written before this column existed (or by tests that don't exercise
    the access-control chain) have neither."""

    __tablename__ = "query_messages"

    id: Mapped[str] = mapped_column(String(_ID_LEN), primary_key=True, default=_uuid_str)
    session_id: Mapped[str] = mapped_column(String(_ID_LEN), ForeignKey("query_sessions.id"), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(20), nullable=False)  # "user" | "assistant"
    content: Mapped[str] = mapped_column(Text, nullable=False)
    trace_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    user_group_id: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("user_groups.id"), nullable=True)
    document_group_id: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("document_groups.id"), nullable=True)
    # Citations/faithfulness/reasoning were previously only ever returned in
    # the immediate post /sessions/{id}/messages response and discarded -
    # GET /sessions/{id} (a page reload) re-fetched persisted messages that
    # never carried them. Populated for "assistant" rows only (see
    # app.routers.sessions.post_session_message); always null for "user" rows.
    citations: Mapped[list | None] = mapped_column(JSON, nullable=True)
    faithfulness: Mapped[str | None] = mapped_column(String(20), nullable=True)
    reasoning: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class CallCost(Base):
    """One row per OpenAI call, written by app.cost_tracking.record_cost -
    the single choke point every call site (app/openai_client.py) already
    goes through, so this table gets populated with no other file needing
    to change. session_id is nullable: a call made outside any query
    session (a plain /search, /ask, /ask/agentic call, or worker.py
    ingestion) still gets a trace_id-attributed row, just with no session
    to roll it up under."""

    __tablename__ = "call_costs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    session_id: Mapped[str | None] = mapped_column(String(_ID_LEN), ForeignKey("query_sessions.id"), nullable=True, index=True)
    call_type: Mapped[str] = mapped_column(String(50), nullable=False)
    model: Mapped[str] = mapped_column(String(100), nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
