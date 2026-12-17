"""One-off cutover for the security-hardening release (Phase 7):

1. refresh_tokens (new table)   - rotating refresh-token sessions.
2. documents.size_bytes         - what the per-user storage quota adds up.
3. call_costs.user_id (+ index) - what the per-user LLM spend budget sums.

Run once per environment, BEFORE deploying the code that defines them:

    python scripts/migrate_security_hardening.py

Safe to run more than once (every step is "if missing"). Same approach, and the
same reason, as scripts/migrate_access_control.py: there is no Alembic here, and
Base.metadata.create_all() only ever creates whole new tables - it never adds a
column to one that already exists, which is why items 2 and 3 need ALTERs.

Existing rows keep NULL in both new columns: old documents count as 0 bytes
toward the quota, and old call_costs rows belong to no user's budget. (Spend
accrues per user from the moment the new code runs.)
"""

import sys

sys.path.insert(0, ".")

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from sqlalchemy import text  # noqa: E402

from app.config import settings  # noqa: E402
from app.db import _get_engine, init_db  # noqa: E402

_NEW_COLUMNS = [
    ("documents", "size_bytes", "BIGINT"),
    ("call_costs", "user_id", "VARCHAR(36)"),
]
_NEW_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_call_costs_user_created ON call_costs (user_id, created_at)",
]


def _add_missing_columns() -> None:
    engine = _get_engine(settings.app_db_url)
    with engine.begin() as connection:
        for table, column, sql_type in _NEW_COLUMNS:
            existing = {
                row[0]
                for row in connection.execute(
                    text("SELECT column_name FROM information_schema.columns WHERE table_name = :table"),
                    {"table": table},
                ).fetchall()
            }
            if column in existing:
                continue
            connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}"))
            print(f"Added column {table}.{column}")
        for statement in _NEW_INDEXES:
            connection.execute(text(statement))


def main() -> None:
    init_db()  # creates refresh_tokens (and any other missing table)
    _add_missing_columns()
    print("Migration complete.")


if __name__ == "__main__":
    main()
