from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.auth import Principal, create_access_token, get_current_principal, hash_password, require_admin, verify_password


def test_hash_password_and_verify_round_trip():
    hashed = hash_password("correct-horse-battery-staple")
    assert verify_password("correct-horse-battery-staple", hashed)


def test_verify_password_rejects_wrong_password():
    hashed = hash_password("correct-horse-battery-staple")
    assert not verify_password("wrong-password", hashed)


def test_create_access_token_round_trips_through_get_current_principal():
    user = SimpleNamespace(id="user-1", email="user1@example.com", role="admin")
    token = create_access_token(user)

    principal = get_current_principal(authorization=f"Bearer {token}", x_api_key=None)

    assert principal.id == "user-1"
    assert principal.email == "user1@example.com"
    assert principal.role == "admin"


def test_require_admin_allows_admin_principal():
    admin = Principal(id="1", email="a@example.com", role="admin")
    assert require_admin(admin) is admin


def test_require_admin_rejects_non_admin_principal():
    user = Principal(id="1", email="a@example.com", role="user")
    with pytest.raises(HTTPException) as exc_info:
        require_admin(user)
    assert exc_info.value.status_code == 403
