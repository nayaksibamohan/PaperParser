"""One-off cutover for ACCESS_CONTROL.md sec.4: creates the new
group/grant tables, backfills the new columns this adds to existing tables,
and grants every pre-existing User Group access to a newly created default
Document Group - preserving today's de facto universal reachability for
existing content instead of locking everyone out on day one.

Run once per environment, after deploying the code that defines the new
models but before traffic relies on the access-control chain:

    python scripts/migrate_access_control.py

Safe to run more than once: every step checks before it writes, so a
second run is a no-op (see e.g. get_or_create_default_document_group, and
the "already has this column"/"already has an active membership" guards
below).

There is no Alembic in this project (see app/db.py) - schema changes are
normally just new tables picked up by Base.metadata.create_all(). This
script additionally handles the one thing create_all can't: adding a
column to a table that already exists. Postgres's ALTER TABLE ADD COLUMN
can't retroactively add a NOT NULL constraint to a table with existing rows
without supplying a default for them all at once, so the columns are added
nullable here and then backfilled - every code path that writes these
columns going forward always supplies a real value (see app/models.py's
docstrings for User.created_by, Document.document_group_id,
QueryMessage.user_group_id/document_group_id), so this is a one-time gap,
not an ongoing one.
"""

import sys

sys.path.insert(0, ".")

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from sqlalchemy import text  # noqa: E402

from app.db import _get_engine, get_session, init_db  # noqa: E402
from app.config import settings  # noqa: E402
from app.document_groups import get_or_create_default_document_group, grant_association  # noqa: E402
from app.models import GroupMembership, User, UserGroup  # noqa: E402
from app.user_groups import create_user_group  # noqa: E402

# (table, column, SQL type) for every column this cutover adds to a table
# that already existed before ACCESS_CONTROL_DESIGN.md. All four are
# UUID-string id/FK columns (see app/models.py's _ID_LEN), hence VARCHAR(36).
_NEW_COLUMNS = [
    ("users", "created_by", "VARCHAR(36)"),
    ("documents", "document_group_id", "VARCHAR(36)"),
    ("query_messages", "user_group_id", "VARCHAR(36)"),
    ("query_messages", "document_group_id", "VARCHAR(36)"),
    ("document_groups", "owner_id", "VARCHAR(36)"),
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


def _backfill_documents_into_default_group(default_group_id: str) -> int:
    engine = _get_engine(settings.app_db_url)
    with engine.begin() as connection:
        result = connection.execute(
            text("UPDATE documents SET document_group_id = :group_id WHERE document_group_id IS NULL"),
            {"group_id": default_group_id},
        )
        return result.rowcount


def _backfill_document_group_owners() -> int:
    """Every Document Group created before this cutover was Admin-created
    (Document Groups were Admin-managed only until now, see
    app.models.DocumentGroup's docstring) - carrying its creator forward as
    owner_id is a no-op for authorization purposes (admins already bypass
    every ownership check unconditionally) but keeps the new column
    populated instead of leaving pre-existing rows looking ownerless. The
    one genuinely ownerless group (get_or_create_default_document_group's
    "Default" bucket, created_by=None) is left as owner_id=None on purpose
    - it stays admin-managed-only, exactly as before this migration."""
    engine = _get_engine(settings.app_db_url)
    with engine.begin() as connection:
        result = connection.execute(
            text("UPDATE document_groups SET owner_id = created_by WHERE owner_id IS NULL AND created_by IS NOT NULL")
        )
        return result.rowcount


def _ensure_every_user_has_a_group() -> list[UserGroup]:
    """Every pre-existing User predates the group concept entirely - give
    each one with no active membership anywhere a personal group of their
    own, exactly like Admin onboarding a user with no named group does
    (ACCESS_CONTROL_DESIGN.md sec.3)."""
    created: list[UserGroup] = []
    with get_session() as session:
        user_ids_without_membership = [
            row[0]
            for row in session.query(User.id)
            .outerjoin(GroupMembership, (GroupMembership.user_id == User.id) & (GroupMembership.is_deactivated.is_(False)))
            .filter(GroupMembership.id.is_(None))
            .all()
        ]
        
        users = [session.query(User).filter(User.id == uid).one() for uid in user_ids_without_membership]
        for user in users:
            session.expunge(user)
            
    for user in users:
        group = create_user_group(f"{user.email}'s group", None, owner_id=user.id, created_by=None)
        created.append(group)
        print(f"Created personal group '{group.name}' ({group.id}) for pre-existing user {user.email}")
    return created


def _grant_every_user_group_access_to_default(default_group_id: str) -> int:
    with get_session() as session:
        all_group_ids = [row[0] for row in session.query(UserGroup.id).all()]
        granted = 0
        for user_group_id in all_group_ids:
            grant_association(default_group_id, user_group_id, created_by=None)
            granted += 1
        return granted


def main() -> None:
    init_db()
    _add_missing_columns()
    
    default_group = get_or_create_default_document_group()
    print(f"Default Document Group: '{default_group.name}' ({default_group.id})")
    
    owners_backfilled = _backfill_document_group_owners()
    print(f"Backfilled owner_id for {owners_backfilled} pre-existing Document Group(s)")
    
    backfilled = _backfill_documents_into_default_group(default_group.id)
    print(f"Backfilled {backfilled} pre-existing document(s) into the default Document Group")
    
    _ensure_every_user_has_a_group()
    
    granted = _grant_every_user_group_access_to_default(default_group.id)
    print(f"Ensured {granted} User Group(s) have an active association to the default Document Group")
    
    print("Migration complete.")


if __name__ == "__main__":
    main()
