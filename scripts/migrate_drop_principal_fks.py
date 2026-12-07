"""One-off cutover: drops the three foreign keys to users.id that service
(X-API-KEY) and anonymous principals can't satisfy, because their synthetic
ids ("service:<hash>", "anonymous") have no users row
(ACCESS_CONTROL_DESIGN.md sec.5):

- group_memberships.user_id   (an admin adds a service principal to a group)
- documents.owner_user_id     (a service/anonymous caller uploads a PDF)
- query_sessions.owner_user_id (a service/anonymous caller starts a chat)

With those FKs in place, each of those actions failed with an IntegrityError.
Every other users.id FK stays: they're only ever written by real,
JWT-authenticated users (group management rejects service/anonymous callers).

Run once per environment, after deploying the code that no longer declares
these FKs in app/models.py:

    python scripts/migrate_drop_principal_fks.py

Safe to run more than once (DROP CONSTRAINT IF EXISTS). New databases built
from scripts/postgres_schema.sql already lack these constraints.
"""

import sys

sys.path.insert(0, ".")

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from sqlalchemy import text  # noqa: E402

from app.config import settings  # noqa: E402
from app.db import _get_engine  # noqa: E402

_CONSTRAINTS_TO_DROP = [
    ("group_memberships", "fk_group_memberships_user"),
    ("documents", "fk_documents_owner"),
    ("query_sessions", "fk_query_sessions_owner"),
]


def main() -> None:
    engine = _get_engine(settings.app_db_url)
    with engine.begin() as connection:
        for table, constraint in _CONSTRAINTS_TO_DROP:
            connection.execute(text(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {constraint}"))
            print(f"Dropped {table}.{constraint} (if it existed)")
    print("Migration complete.")


if __name__ == "__main__":
    main()
