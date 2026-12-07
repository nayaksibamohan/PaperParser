"""PostgreSQL engine/session setup for the persistence layer added in
app/models.py (users, documents, query sessions, per-call cost).

Engine creation is deferred to first use (keyed by settings.app_db_url,
read fresh on each get_session() call) rather than built once at import
time - matching app.tables's per-call `duckdb.connect(settings.duckdb_path)`
pattern - so tests can monkeypatch this module's `settings` binding without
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
        engine = create_engine(db_url)
        _engines[db_url] = engine
    return engine


def init_db() -> None:
    from app import models  # noqa: F401 (import registers models on Base.metadata)

    models.Base.metadata.create_all(bind=_get_engine(settings.app_db_url))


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
