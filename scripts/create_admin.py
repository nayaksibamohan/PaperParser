"""One-off CLI to bootstrap the first admin user.

Account creation is admin-provisioned-only (no public self-registration
route - see app/users.py's module docstring), which means something has to
create the *first* admin by hand. Run once per environment:

    python scripts/create_admin.py admin@example.com

Prompts for a password (not passed as an argv, so it doesn't end up in
shell history / process listings).
"""

import getpass
import sys

sys.path.insert(0, ".")

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from app.db import init_db  # noqa: E402
from app.users import create_user, get_user_by_email  # noqa: E402


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python scripts/create_admin.py <email>")
        sys.exit(1)

    email = sys.argv[1]
    init_db()

    if get_user_by_email(email) is not None:
        print(f"A user with email {email} already exists.")
        sys.exit(1)

    password = getpass.getpass("Password: ")
    confirm = getpass.getpass("Confirm password: ")
    if password != confirm:
        print("Passwords did not match.")
        sys.exit(1)

    create_user(email, password, role="admin")
    print(f"Created admin user {email}.")


if __name__ == "__main__":
    main()
