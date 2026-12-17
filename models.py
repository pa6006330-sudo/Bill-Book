# Copyright (c) 2026 arth-patel
# Licensed under the MIT License. See the LICENSE file in the project root.
# This notice must be kept in all copies of this file.
"""Database tables.

Two key design points you asked for:

1. Every user has TWO ids:
   - `id`         -> the internal database primary key (an integer, never shown)
   - `user_code`  -> the public, human-facing unique id (e.g. "EMP-0007")

2. A bill can never be stored twice, even by two different employees:
   - `file_hash`   -> SHA-256 of the uploaded file bytes (blocks re-uploading
                      the exact same file)
   - `fingerprint` -> hash of (vendor + amount + date + invoice no) so the SAME
                      bill scanned/photographed differently is still rejected
   Both columns are UNIQUE, so the database itself enforces "one bill, once".
"""
import datetime as dt

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    false,
    true,
)
from sqlalchemy.orm import relationship

from database import Base


def _utcnow() -> dt.datetime:
    """Current UTC time as a naive datetime (datetime.utcnow is deprecated)."""
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)          # DB id
    user_code = Column(String(20), unique=True, nullable=False, index=True)  # user-facing id

    name = Column(String(120), nullable=False)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(20), nullable=False, default="employee")  # "manager" | "employee"
    # Managers can deactivate an employee: an inactive account cannot log in,
    # but its bills and history are kept.
    is_active = Column(Boolean, nullable=False, default=True, server_default=true())
    # A deactivated employee can ask the manager to switch them back on.
    reactivation_requested_at = Column(DateTime)   # set while a request is waiting
    reactivation_note = Column(Text)               # the employee's message
    reactivation_decline_reason = Column(Text)     # manager's reason for declining
    # Set when a manager resets this user's password: they are sent to the
    # Profile page to choose their own password before doing anything else.
    must_change_password = Column(Boolean, nullable=False, default=False,
                                  server_default=false())
    # Set when the employee uses "Forgot password?" on the login page. A manager
    # can reset the password ONLY while such a request is waiting.
    password_reset_requested_at = Column(DateTime)

    created_at = Column(DateTime, default=_utcnow)

    bills = relationship("Bill", back_populates="uploader", foreign_keys="Bill.uploader_id")


class Bill(Base):
    __tablename__ = "bills"

    id = Column(Integer, primary_key=True, index=True)
    bill_code = Column(String(20), unique=True, nullable=False, index=True)  # public bill id

    # --- ownership ---
    uploader_id = Column(Integer, ForeignKey("users.id"), nullable=False)

    # --- the raw file ---
    file_name = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    file_hash = Column(String(64), unique=True, nullable=False, index=True)

    # --- de-duplication fingerprint (cross-employee) ---
    fingerprint = Column(String(64), unique=True, nullable=False, index=True)

    # --- extracted by the local AI model ---
    vendor = Column(String(255))
    bill_date = Column(String(40))           # kept as text; bills use many formats
    amount = Column(Float, default=0.0)       # the order price (top priority)
    scanned_amount = Column(Float)            # what the scan read, before the employee confirmed/corrected it
    approved_amount = Column(Float)           # amount the manager approves (may differ)
    currency = Column(String(10), default="INR")
    category = Column(String(40), default="other")  # bill type: food/flight/hotel/...
    order_id = Column(String(120))           # Order ID / order no. (top priority)
    invoice_number = Column(String(120))
    raw_text = Column(Text)                  # full text the model read

    # --- the description box (your top-priority approval inputs) ---
    description = Column(Text)
    food_share_count = Column(Integer)       # "how many users for food sharing"
    food_reason = Column(Text)               # "why users buy food"

    # --- approval workflow ---
    status = Column(String(20), default="pending")  # pending | approved | rejected
    decided_by = Column(Integer, ForeignKey("users.id"))
    decided_at = Column(DateTime)
    decision_note = Column(Text)

    created_at = Column(DateTime, default=_utcnow, index=True)

    uploader = relationship("User", back_populates="bills", foreign_keys=[uploader_id])
    decider = relationship("User", foreign_keys=[decided_by])


class Notification(Base):
    """A short in-app message for one user (e.g. 'BILL-00012 was approved').
    Shown on their dashboard until they mark it as read."""
    __tablename__ = "notifications"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    message = Column(Text, nullable=False)
    created_at = Column(DateTime, default=_utcnow)
    read_at = Column(DateTime)


class Setting(Base):
    """App-level settings stored in the database, as key/value rows.

    Used for the manager sign-up secret code. The app only READS this value —
    it never offers a way to change it. So the code can only be set/rotated by
    someone with direct database access (e.g. in pgAdmin):

        UPDATE settings SET value = 'YOUR-NEW-CODE' WHERE key = 'manager_secret_code';
    """
    __tablename__ = "settings"

    key = Column(String(64), primary_key=True)
    value = Column(Text, nullable=False)
