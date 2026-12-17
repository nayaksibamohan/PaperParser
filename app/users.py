"""User account CRUD, on top of app/db.py + app/models.py.

Deliberately separate from app/auth.py: auth.py owns password hashing / JWT
issuance (no DB access of its own), this module owns the User rows those
operations read and write. Account creation is admin-provisioned-only (no
public self-registration route) - see scripts/create_admin.py for bootstrapping
the first admin.
"""

from functools import lru_cache

from app import refresh_tokens
from app.auth import hash_password, verify_password
from app.db import get_session
from app.models import User


@lru_cache(maxsize=1)
def _dummy_password_hash() -> str:
    """A real bcrypt hash of nothing in particular, computed on first use. When
    the email is unknown (or the account disabled) we still run one bcrypt
    verification against it, so "no such user" does not answer measurably faster
    than "wrong password" and cannot be used to discover which emails exist."""
    return hash_password("not-a-real-password")


def get_user_by_email(email: str) -> User | None:
    with get_session() as session:
        user = session.query(User).filter(User.email == email).one_or_none()
        if user is not None:
            session.expunge(user)
        return user


def get_user_by_id(user_id: str) -> User | None:
    with get_session() as session:
        user = session.query(User).filter(User.id == user_id).one_or_none()
        if user is not None:
            session.expunge(user)
        return user


def create_user(email: str, password: str, role: str = "user", created_by: str | None = None) -> User:
    with get_session() as session:
        user = User(email=email, password_hash=hash_password(password), role=role, created_by=created_by)
        session.add(user)
        session.flush()
        session.expunge(user)
        return user


def list_users() -> list[User]:
    """Unfiltered - for the admin user-management view. There is no
    scoped equivalent of this (unlike list_documents/list_sessions),
    since only an admin ever needs to see anyone's account but their own.
    """
    with get_session() as session:
        users = session.query(User).order_by(User.created_at.desc()).all()
        for user in users:
            session.expunge(user)
        return users


def update_user(user_id: str, is_active: bool | None = None, role: str | None = None) -> User | None:
    with get_session() as session:
        user = session.query(User).filter(User.id == user_id).one_or_none()
        if user is None:
            return None
        deactivated = is_active is False and user.is_active
        role_changed = role is not None and role != user.role
        if is_active is not None:
            user.is_active = is_active
        if role is not None:
            user.role = role
        session.flush()
        session.expunge(user)
    # After the change has committed. Existing sessions are ended - a disabled
    # account must not keep working for up to a refresh-token lifetime, and a
    # demoted admin's tokens still say "admin" until they expire.
    if deactivated:
        refresh_tokens.revoke_all_for_user(user_id, "user_deactivated")
    elif role_changed:
        refresh_tokens.revoke_all_for_user(user_id, "role_changed")
    return user


def authenticate_user(email: str, password: str) -> User | None:
    """Returns the User if email/password match an active account, else None
    - deliberately a single return type covering "no such user", "wrong
    password", and "account disabled" so callers can't accidentally leak
    which case occurred (e.g. via a different error message).
    """
    user = get_user_by_email(email)
    if user is None or not user.is_active:
        verify_password(password, _dummy_password_hash())  # equalise timing; result unused
        return None
    if not verify_password(password, user.password_hash):
        return None
    return user
