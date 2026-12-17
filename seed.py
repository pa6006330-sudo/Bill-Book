# Copyright (c) 2026 arth-patel
# Licensed under the MIT License. See the LICENSE file in the project root.
# This notice must be kept in all copies of this file.
"""Create a few demo accounts so you can log in immediately.

Run once:  python seed.py
"""
from auth import hash_password, next_user_code
from database import SessionLocal, init_db
from models import User

DEMO_USERS = [
    ("Amit (Manager)", "manager@billbook.local", "manager123", "manager"),
    ("Riya Sharma", "riya@billbook.local", "employee123", "employee"),
    ("Karan Patel", "karan@billbook.local", "employee123", "employee"),
]


def run() -> None:
    init_db()
    db = SessionLocal()
    created = 0
    for name, email, pw, role in DEMO_USERS:
        if db.query(User).filter(User.email == email).first():
            continue
        db.add(
            User(
                user_code=next_user_code(db, role),
                name=name,
                email=email,
                password_hash=hash_password(pw),
                role=role,
            )
        )
        db.commit()
        created += 1
    db.close()
    print(f"Seed complete. {created} new account(s) created.")
    print("\nLogin with:")
    for name, email, pw, role in DEMO_USERS:
        print(f"  [{role:8}] {email}  /  {pw}")


if __name__ == "__main__":
    run()
