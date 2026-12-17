"""PostgreSQL engine/session setup for the persistence layer added in
app/models.py (users, documents, query sessions, per-call cost).

Engine creation is deferred to first use (keyed by settings.app_db_url,
read fresh on each get_session() call) rather than built once at import
time - so tests can monkeypatch this module's `settings` binding without
needing to reload the module.

Schema creation for a brand-new environment is a one-off manual step (see
scripts/postgres_schema.sql, run directly against the Postgres instance
before this app ever connects) - init_db()'s create_all() below is only a
no-op safety net for any table that's still missing (SQLAlchemy's
create_all issues "CREATE TABLE" only for tables absent from the target
schema).
"""

from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings

_engines: dict[str, Engine] = {}


def _get_engine(db_url: str) -> Engine:
    engine = _engines.get(db_url)
    if engine is None:
        # Explicit pool sizing: with the endpoints running on a large thread
        # pool (settings.api_threadpool_size), SQLAlchemy's default of 5 + 10
        # would make threads queue for a connection (or time out) long before
        # Postgres is busy. Per PROCESS - the fleet total is this x (API + worker
        # replicas), which must stay below Postgres's max_connections.
        # pool_pre_ping drops a connection the server closed while idle instead
        # of failing the request that happens to draw it.
        engine = create_engine(
            db_url,
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            pool_timeout=settings.db_pool_timeout_s,
            pool_recycle=settings.db_pool_recycle_s,
            pool_pre_ping=True,
        )
        _engines[db_url] = engine
    return engine


def init_db() -> None:
    from app import models  # noqa: F401 (import registers models on Base.metadata)

    models.Base.metadata.create_all(bind=_get_engine(settings.app_db_url))


# (table, column) pairs added by migration scripts rather than create_all().
_REQUIRED_MIGRATED_COLUMNS = (("documents", "size_bytes"), ("call_costs", "user_id"))


def verify_security_schema() -> None:
    """Startup check that scripts/migrate_security_hardening.py has been run.
    create_all() never adds a column to an existing table, so a database from
    before this release would otherwise start fine and then fail on the first
    upload and silently lose per-user spend. Fail at boot with the fix instead."""
    from sqlalchemy import inspect

    inspector = inspect(_get_engine(settings.app_db_url))
    missing = []
    for table, column in _REQUIRED_MIGRATED_COLUMNS:
        if column not in {c["name"] for c in inspector.get_columns(table)}:
            missing.append(f"{table}.{column}")
    if missing:
        raise RuntimeError(
            f"Database schema is out of date (missing {', '.join(missing)}). "
            "Run once: python scripts/migrate_security_hardening.py"
        )


@contextmanager
def get_session():
    session: Session = sessionmaker(bind=_get_engine(settings.app_db_url), autoflush=False, autocommit=False)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
