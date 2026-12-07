import app.db as db_module
from app.models import User
from app.users import authenticate_user, create_user, get_user_by_email, get_user_by_id
from tests.conftest import reset_app_db


def test_create_user_and_get_by_email_round_trip():
    reset_app_db()
    created = create_user("alice@example.com", "s3cret-pw", role="admin")

    fetched = get_user_by_email("alice@example.com")

    assert fetched is not None
    assert fetched.id == created.id
    assert fetched.role == "admin"


def test_get_user_by_email_returns_none_when_unknown():
    reset_app_db()
    assert get_user_by_email("nobody@example.com") is None


def test_authenticate_user_accepts_correct_password():
    reset_app_db()
    create_user("bob@example.com", "correct-pw")

    user = authenticate_user("bob@example.com", "correct-pw")

    assert user is not None
    assert user.email == "bob@example.com"


def test_authenticate_user_rejects_wrong_password():
    reset_app_db()
    create_user("carol@example.com", "correct-pw")

    assert authenticate_user("carol@example.com", "wrong-pw") is None


def test_authenticate_user_rejects_unknown_email():
    reset_app_db()
    assert authenticate_user("nobody@example.com", "whatever") is None


def test_authenticate_user_rejects_disabled_account():
    reset_app_db()
    user = create_user("dave@example.com", "correct-pw")
    with db_module.get_session() as session:
        db_user = session.query(User).filter(User.id == user.id).one()
        db_user.is_active = False

    assert authenticate_user("dave@example.com", "correct-pw") is None


def test_get_user_by_id_round_trip():
    reset_app_db()
    created = create_user("erin@example.com", "pw")

    fetched = get_user_by_id(created.id)

    assert fetched is not None
    assert fetched.email == "erin@example.com"
