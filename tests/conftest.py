import os

import pytest

# app.auth no longer invents a random signing key at import time, so tests that
# issue/verify tokens need a real one. setdefault: a developer's own secret (or
# JWT_SECRET_KEY_FILE) is never overridden. Must run before app.config is imported.
if not os.environ.get("JWT_SECRET_KEY") and not os.environ.get("JWT_SECRET_KEY_FILE"):
    os.environ["JWT_SECRET_KEY"] = "test-only-jwt-secret-" + "x" * 32

def reset_app_db() -> None:
    """Brings the shared PostgreSQL-backed app DB (app/db.py) to a clean
    slate before a test runs. Postgres has no per-test throwaway-file-
    database analog to the old per-test tmp_path pattern this replaces -
    every test now shares the one schema configured via settings.app_db_url
    and must not assume isolation from a test running in another
    process/worker. init_db() covers a schema that doesn't exist yet at all
    (a table missing from scripts/postgres_schema.sql, or a fresh
    environment); the delete loop
    covers the common case of wiping rows left by the previous test.
    Deletes child tables before parents - the reverse of
    Base.metadata.sorted_tables's dependency order - so FK constraints
    never block a delete."""
    from app.config import settings
    from app.db import _get_engine, init_db
    from app.models import Base

    init_db()
    engine = _get_engine(settings.app_db_url)
    with engine.begin() as connection:
        for table in reversed(Base.metadata.sorted_tables):
            connection.execute(table.delete())


@pytest.fixture(scope="session")
def sql_sandbox_role():
    """Makes sure the privilege-less text-to-SQL role (app.tables) exists and
    the test DB user can SET ROLE to it - creating it if this user has
    CREATEROLE, otherwise skipping the tests that execute generated SQL with
    instructions instead of failing them."""
    from app.config import settings
    from app.db import _get_engine, init_db
    from app.tables import sandbox_role_ready, sandbox_role_setup_statements

    init_db()
    engine = _get_engine(settings.app_db_url)
    role = settings.table_sql_sandbox_role
    with engine.connect() as connection:
        if sandbox_role_ready(connection, role):
            return role
        app_role = connection.exec_driver_sql("SELECT current_user").scalar()
    try:
        with engine.begin() as connection:
            for statement in sandbox_role_setup_statements(role, app_role):
                connection.exec_driver_sql(statement)
    except Exception as exc:
        pytest.skip(
            f"text-to-SQL sandbox role '{role}' is missing and '{app_role}' can't create it "
            f"({exc.__class__.__name__}) - run scripts/postgres_paper_stores.sql once as a superuser"
        )
    return role


@pytest.fixture(autouse=True)
def _reset_rate_limit_window():
    """app.rate_limit's _window_store is a module-level global with a
    60-second TTL, shared across every test in the process - and its
    settings.api_rate_limit_per_minute (default 60, see app/config.py) is
    never actually patched by the various per-file `_disable_auth_gates`
    helpers (those only patch api.settings, a different name binding).
    Reusing the same principal id (e.g. "user-a", "admin-1") across enough
    tests can otherwise trip a real 429 well before any individual test's
    own logic is at fault. Clearing the window after every test keeps each
    test's rate-limit budget independent of how many other tests ran
    before it in the same process."""
    yield
    from app.rate_limit import _window_store

    with _window_store.lock:
        _window_store.store.clear()


# ---------------------------------------------------------------------------
# Auto-create referenced users for tests.
#
# app.models / scripts/postgres_schema.sql put real foreign keys from
# owner_id / owner_user_id / created_by / ... to users.id. Many tests use
# literal principal ids ("user-1", "admin-1", ...) without inserting a User
# row first, which those FKs (correctly) reject. Rather than hand-seed users
# in every test, this listener inserts a minimal User row for any id an
# about-to-flush object references through a users.id FK, in the same
# transaction, just before the flush runs.
#
# Deliberately NOT done for "service:*" or "anonymous" ids: in production no
# User row exists for those principals either, so a test that exercises them
# should keep surfacing the FK problem rather than have it papered over here.
# ---------------------------------------------------------------------------
_NON_USER_PRINCIPAL_PREFIXES = ("service:", "anonymous")


def _user_fk_columns(mapper):
    cols = []
    for column in mapper.columns:
        for fk in column.foreign_keys:
            if fk.target_fullname == "users.id":
                cols.append(column)
    return cols


def _ensure_referenced_users(session, flush_context, instances):
    from sqlalchemy import inspect, select
    from sqlalchemy.dialects.postgresql import insert

    from app.models import User

    wanted: set[str] = set()
    for obj in list(session.new) + list(session.dirty):
        mapper = inspect(obj).mapper
        for column in _user_fk_columns(mapper):
            attr = mapper.get_property_by_column(column).key
            value = getattr(obj, attr, None)
            if isinstance(value, str) and value and not value.startswith(_NON_USER_PRINCIPAL_PREFIXES):
                wanted.add(value)
    # Users being inserted in this same flush satisfy their own references.
    wanted -= {u.id for u in session.new if isinstance(u, User) and u.id}
    if not wanted:
        return
    connection = session.connection()
    existing = set(connection.execute(select(User.id).where(User.id.in_(wanted))).scalars())
    for user_id in sorted(wanted - existing):
        connection.execute(
            insert(User.__table__)
            .values(id=user_id, email=f"{user_id}@tests.example.com", password_hash="!", role="user", is_active=True)
            .on_conflict_do_nothing()
        )


def _insert_missing_users(connection, wanted: set[str]) -> None:
    from sqlalchemy import select
    from sqlalchemy.dialects.postgresql import insert

    from app.models import User

    wanted = {w for w in wanted if isinstance(w, str) and w and not w.startswith(_NON_USER_PRINCIPAL_PREFIXES)}
    if not wanted:
        return
    existing = set(connection.execute(select(User.id).where(User.id.in_(wanted))).scalars())
    for user_id in sorted(wanted - existing):
        connection.execute(
            insert(User.__table__)
            .values(id=user_id, email=f"{user_id}@tests.example.com", password_hash="!", role="user", is_active=True)
            .on_conflict_do_nothing()
        )


def _ensure_users_for_bulk_update(orm_execute_state):
    """Bulk session.query(...).update({...}) skips before_flush, so check
    its SET values for users.id FK columns here instead."""
    if not orm_execute_state.is_update:
        return
    values = getattr(orm_execute_state.statement, "_values", None) or {}
    wanted = set()
    for column, bind in values.items():
        col = getattr(column, "expression", column)
        fks = getattr(col, "foreign_keys", ())
        if any(fk.target_fullname == "users.id" for fk in fks):
            wanted.add(getattr(bind, "value", None))
    if wanted:
        _insert_missing_users(orm_execute_state.session.connection(), wanted)


@pytest.fixture(autouse=True)
def _auto_create_referenced_users():
    from sqlalchemy import event
    from sqlalchemy.orm import Session

    event.listen(Session, "before_flush", _ensure_referenced_users)
    event.listen(Session, "do_orm_execute", _ensure_users_for_bulk_update)
    yield
    event.remove(Session, "before_flush", _ensure_referenced_users)
    event.remove(Session, "do_orm_execute", _ensure_users_for_bulk_update)


# Shared vector-index fixtures (in-memory Qdrant + real Postgres registry).
from tests.vector_helpers import vector_env  # noqa: E402,F401
