# Copyright (c) 2026 arth-patel
# Licensed under the MIT License. See the LICENSE file in the project root.
# This notice must be kept in all copies of this file.
"""SQLAlchemy engine / session setup (PostgreSQL) + app settings."""
import json
import secrets
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from config import DATABASE_URL

# check_same_thread is a SQLite-only arg; Postgres (psycopg) doesn't need it.
_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, pool_pre_ping=True, connect_args=_connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """FastAPI dependency that yields a DB session and always closes it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Manager sign-up secret. On a brand-new database a RANDOM code is generated
# and printed once in the console; after that the value lives in the database
# and can only be changed there (e.g. in pgAdmin) — the app never writes to it.
MANAGER_SECRET_KEY = "manager_secret_code"

# Employee sign-up secret. Also seeded with a random code, but afterwards it is
# managed by the manager from inside the app (Profile page).
EMPLOYEE_SECRET_KEY = "employee_secret_code"

# The codes older versions of this app shipped with. They are public (they
# were written in the source code), so the app warns while one is still in use.
_OLD_PUBLIC_SECRETS = {
    MANAGER_SECRET_KEY: "BILLBOOK-MANAGER-2026",
    EMPLOYEE_SECRET_KEY: "BILLBOOK-TEAM-2026",
}


def _new_secret(prefix: str) -> str:
    return f"{prefix}-{secrets.token_hex(4).upper()}"


def init_db():
    """Create all tables, then add any newly-introduced columns. Idempotent."""
    import models  # noqa: F401  (ensures models are registered on Base)
    from sqlalchemy import inspect, text

    Base.metadata.create_all(bind=engine)

    # Lightweight auto-migration: add columns that exist on the model but not
    # yet in the database (so old tables pick up new fields without a reset).
    insp = inspect(engine)
    existing = {c["name"] for c in insp.get_columns("bills")}
    wanted = {"order_id": "VARCHAR(120)", "approved_amount": "DOUBLE PRECISION",
              "scanned_amount": "DOUBLE PRECISION"}
    with engine.begin() as conn:
        for col, ddl in wanted.items():
            if col not in existing:
                conn.execute(text(f"ALTER TABLE bills ADD COLUMN {col} {ddl}"))

    # Same for users: existing accounts become active by default.
    user_cols = {c["name"] for c in insp.get_columns("users")}
    user_wanted = {
        "is_active": "BOOLEAN NOT NULL DEFAULT TRUE",
        "reactivation_requested_at": "TIMESTAMP",
        "reactivation_note": "TEXT",
        "reactivation_decline_reason": "TEXT",
        "must_change_password": "BOOLEAN NOT NULL DEFAULT FALSE",
        "password_reset_requested_at": "TIMESTAMP",
    }
    with engine.begin() as conn:
        for col, ddl in user_wanted.items():
            if col not in user_cols:
                conn.execute(text(f"ALTER TABLE users ADD COLUMN {col} {ddl}"))

    # Seed secret-code rows once, if they aren't there yet. The manager secret
    # is never UPDATEd from code (only direct DB access can change it); the
    # employee secret is seeded here but afterwards managed by the manager.
    seeds = {MANAGER_SECRET_KEY: "MGR", EMPLOYEE_SECRET_KEY: "TEAM"}
    with engine.begin() as conn:
        for key, prefix in seeds.items():
            row = conn.execute(
                text("SELECT value FROM settings WHERE key = :k"), {"k": key}
            ).first()
            if row is None:
                code = _new_secret(prefix)
                conn.execute(
                    text("INSERT INTO settings (key, value) VALUES (:k, :v)"),
                    {"k": key, "v": code},
                )
                print(f"[billbook] New sign-up code created for '{key}': {code}")
            elif row[0] == _OLD_PUBLIC_SECRETS[key]:
                print(f"[billbook] WARNING: '{key}' is still the old default code, "
                      f"which is publicly known. Change it "
                      + ("on the manager's Profile page."
                         if key == EMPLOYEE_SECRET_KEY else
                         "in pgAdmin: UPDATE settings SET value = 'NEW-CODE' "
                         "WHERE key = 'manager_secret_code';"))


def get_setting(key: str) -> str | None:
    """Read a settings value from the database."""
    from sqlalchemy import text

    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT value FROM settings WHERE key = :k"), {"k": key}
        ).first()
    return row[0] if row else None


def set_setting(key: str, value: str) -> None:
    """Insert or update a settings value (used by the manager to set the
    employee sign-up code). The manager secret is never written this way."""
    from sqlalchemy import text

    with engine.begin() as conn:
        updated = conn.execute(
            text("UPDATE settings SET value = :v WHERE key = :k"),
            {"k": key, "v": value},
        ).rowcount
        if not updated:
            conn.execute(
                text("INSERT INTO settings (key, value) VALUES (:k, :v)"),
                {"k": key, "v": value},
            )


def get_manager_secret() -> str | None:
    """Read the current manager sign-up secret from the database (read-only)."""
    return get_setting(MANAGER_SECRET_KEY)


def get_employee_secret() -> str | None:
    """Read the current employee sign-up secret from the database."""
    return get_setting(EMPLOYEE_SECRET_KEY)


# Monthly spend limit per expense category (per employee, in INR), set by the
# manager on the Profile page. Stored as one JSON object: {"food": 5000.0, ...}
CATEGORY_LIMITS_KEY = "category_limits"


def get_category_limits() -> dict[str, float]:
    try:
        data = json.loads(get_setting(CATEGORY_LIMITS_KEY) or "{}")
        return {str(k): float(v) for k, v in data.items() if float(v) > 0}
    except (ValueError, TypeError, AttributeError):
        return {}


def set_category_limits(limits: dict[str, float]) -> None:
    set_setting(CATEGORY_LIMITS_KEY, json.dumps(limits))


# The list of bill types, managed by the manager on the "Bill types" page.
# Stored as one JSON list of {"name": shown/saved name, "base": built-in type it
# came from, or null, "icon": the picture the manager chose, or null}. "base" survives a rename, so the scan still recognises
# e.g. a food bill after "food" is renamed to "meals".
BILL_TYPES_KEY = "bill_types"
EXTRA_BILL_TYPES_KEY = "extra_bill_types"      # older format: just the added names


def get_bill_type_rows() -> list[dict]:
    from config import EXPENSE_CATEGORIES

    try:
        data = json.loads(get_setting(BILL_TYPES_KEY) or "null")
        rows = [{"name": str(r["name"]), "base": r.get("base") or None,
                 "icon": r.get("icon") or None}
                for r in data if isinstance(r, dict) and str(r.get("name", "")).strip()]
        if rows:
            return rows
    except (ValueError, TypeError, KeyError):
        pass
    # never saved yet: the built-in types, plus any added in the older format
    rows = [{"name": c, "base": c} for c in EXPENSE_CATEGORIES]
    try:
        extra = json.loads(get_setting(EXTRA_BILL_TYPES_KEY) or "[]")
    except (ValueError, TypeError):
        extra = []
    for name in extra:
        if isinstance(name, str) and name.strip() and name not in EXPENSE_CATEGORIES:
            rows.insert(len(rows) - 1, {"name": name, "base": None})
    return rows


def set_bill_type_rows(rows: list[dict]) -> None:
    if not rows:
        raise ValueError("the list of bill types cannot be empty")
    set_setting(BILL_TYPES_KEY, json.dumps(rows))
