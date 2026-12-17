# Copyright (c) 2026 arth-patel
# Licensed under the MIT License. See the LICENSE file in the project root.
# This notice must be kept in all copies of this file.
"""Reset a forgotten password from this computer (for managers).

Employees get their password reset by a manager inside the app (Dashboard ->
Employees -> Reset password). A manager who forgets their own password runs:

    python reset_password.py manager@example.com

It sets a temporary password, prints it once, and the user must choose a new
password at their next login.
"""
import secrets
import sys

from auth import hash_password
from database import SessionLocal, init_db
from models import User


def run(email: str) -> int:
    init_db()
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == email.strip().lower()).first()
        if not user:
            print(f"No account found for {email}.")
            return 1
        temp = secrets.token_urlsafe(9)
        user.password_hash = hash_password(temp)
        user.must_change_password = True
        db.commit()
        print(f"Temporary password for {user.name} ({user.user_code}): {temp}")
        print("They must choose a new password at their next login.")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python reset_password.py <email>")
        sys.exit(2)
    sys.exit(run(sys.argv[1]))
