# Copyright (c) 2026 arth-patel
# Licensed under the MIT License. See the LICENSE file in the project root.
# This notice must be kept in all copies of this file.
"""Authentication, session handling, role guards and ID generation."""
from __future__ import annotations

from fastapi import Depends, HTTPException, Request, status
from passlib.context import CryptContext
from sqlalchemy.orm import Session

from database import get_db
from models import Bill, User

# pbkdf2_sha256 is pure-Python (stdlib hashlib) — no native bcrypt build needed,
# so it works cleanly on the latest Python without version-mismatch issues.
pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")


# --- password helpers --------------------------------------------------------
def hash_password(raw: str) -> str:
    return pwd_context.hash(raw)


def verify_password(raw: str, hashed: str) -> bool:
    try:
        return pwd_context.verify(raw, hashed)
    except Exception:  # noqa: BLE001
        return False


# --- public id generators ----------------------------------------------------
def next_user_code(db: Session, role: str) -> str:
    """Generate the user-facing id: MGR-0001 for managers, EMP-0001 otherwise.

    This is separate from the internal database primary key (`User.id`), so each
    user always carries two ids exactly as required.
    """
    prefix = "MGR" if role == "manager" else "EMP"
    nxt = _max_code_number(db.query(User.user_code), prefix) + 1
    return f"{prefix}-{nxt:04d}"


def next_bill_code(db: Session) -> str:
    nxt = _max_code_number(db.query(Bill.bill_code), "BILL") + 1
    return f"BILL-{nxt:05d}"


def _max_code_number(query, prefix: str) -> int:
    """Highest numeric suffix among existing codes like PREFIX-0007.

    Using the max (not the row count) means deleting a row never makes us
    re-generate an existing code — which would violate the unique constraint.
    """
    biggest = 0
    for (code,) in query.all():
        if code and code.startswith(prefix + "-"):
            try:
                biggest = max(biggest, int(code.split("-", 1)[1]))
            except (ValueError, IndexError):
                pass
    return biggest


# --- session-based current user ---------------------------------------------
def get_current_user(request: Request, db: Session = Depends(get_db)) -> User | None:
    user_id = request.session.get("user_id")
    if not user_id:
        return None
    user = db.query(User).filter(User.id == user_id).first()
    # A deactivated account is logged out on its very next request.
    if user and not user.is_active:
        request.session.clear()
        return None
    return user


def require_login(request: Request, db: Session = Depends(get_db)) -> User:
    user = get_current_user(request, db)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not logged in",
            headers={"Location": "/login"},
        )
    return user


def require_manager(request: Request, db: Session = Depends(get_db)) -> User:
    user = require_login(request, db)
    if user.role != "manager":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Managers only")
    return user
