"""One-off cutover adding the columns for two independently-shipped gaps:

1. query_messages.citations / .faithfulness / .reasoning - previously only
   ever returned in the immediate POST /sessions/{id}/messages response and
   discarded; GET /sessions/{id} (a page reload) re-fetched persisted
   messages that never carried them.
2. documents.superseded_by_document_id - lets worker.py's near-duplicate
   detector (app.dedup) retire an older version of a paper when a revised
   upload lands in the same Document Group, instead of both coexisting in
   the index forever.

Run once per environment, after deploying the code that defines these new
model columns:

    python scripts/migrate_message_citations_and_versioning.py

Safe to run more than once - see scripts/migrate_access_control.py's
docstring for why this same ALTER-TABLE-if-missing approach is used instead
of a migration framework (there is no Alembic in this project - app/db.py's
Base.metadata.create_all() only ever creates whole new tables, never adds a
column to one that already exists).
"""

import sys

sys.path.insert(0, ".")

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from sqlalchemy import text  # noqa: E402

from app.config import settings  # noqa: E402
from app.db import _get_engine, init_db  # noqa: E402

# SQL types matching app/models.py: citations is JSON (Postgres native
# # JSON type), reasoning is free text (-> TEXT), faithfulness is a short
# # verdict string, and superseded_by_document_id is a UUID-string FK (see
# # app/models.py's _ID_LEN).
_NEW_COLUMNS = [
    ("query_messages", "citations", "JSON"),
    ("query_messages", "faithfulness", "VARCHAR(20)"),
    ("query_messages", "reasoning", "TEXT"),
    ("documents", "superseded_by_document_id", "VARCHAR(36)"),
]


def _add_missing_columns() -> None:
    engine = _get_engine(settings.app_db_url)
    with engine.begin() as connection:
        for table, column, sql_type in _NEW_COLUMNS:
            # Postgres's data dictionary stores unquoted identifiers lower-cased.
            existing = {
                row[0]
                for row in connection.execute(
                    text("SELECT column_name FROM information_schema.columns WHERE table_name = :table"),
                    {"table": table.lower()},
                ).fetchall()
            }
            if column.lower() in existing:
                continue
            connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}"))
            print(f"Added column {table}.{column}")


def main() -> None:
    init_db()
    _add_missing_columns()
    print("Migration complete.")


if __name__ == "__main__":
    main()
