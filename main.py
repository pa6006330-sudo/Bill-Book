# Copyright (c) 2026 arth-patel
# Licensed under the MIT License. See the LICENSE file in the project root.
# This notice must be kept in all copies of this file.
"""Billbook — FastAPI backend + server-rendered pages.

Run:  uvicorn main:app --reload
Then open http://127.0.0.1:8000
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re
import secrets
import time
import shutil
import uuid
from collections import OrderedDict, defaultdict
from urllib.parse import urlencode, urlsplit

from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy.exc import IntegrityError
from PIL import Image
from sqlalchemy import func, or_
from sqlalchemy.orm import Session, defer, joinedload, object_session
from starlette.middleware.sessions import SessionMiddleware

import ai_extractor
import config
from auth import (
    get_current_user,
    hash_password,
    next_bill_code,
    next_user_code,
    verify_password,
)
from database import (
    EMPLOYEE_SECRET_KEY,
    get_category_limits,
    get_bill_type_rows,
    get_db,
    get_employee_secret,
    get_manager_secret,
    init_db,
    set_category_limits,
    set_bill_type_rows,
    set_setting,
)
from models import Bill, Notification, User

app = FastAPI(title="Billbook")


@app.middleware("http")
async def block_cross_site_posts(request: Request, call_next):
    """CSRF protection: a form POST is only accepted when it comes from one of
    this app's own pages. Browsers always say where a POST came from (Origin,
    or Referer); if that is some other website, the request is refused, so
    another site can never approve/delete bills using a logged-in session."""
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        source = request.headers.get("origin") or request.headers.get("referer")
        if source and urlsplit(source).netloc != request.headers.get("host", ""):
            return PlainTextResponse("Cross-site request blocked.", status_code=403)
    return await call_next(request)


app.add_middleware(SessionMiddleware, secret_key=config.SECRET_KEY, same_site="lax")
app.mount("/static", StaticFiles(directory="static"), name="static")
# NOTE: uploaded bills are NOT mounted as public static files — they are served
# by the login-protected /uploads/{file_name} route further down.
templates = Jinja2Templates(directory="templates")


def bill_types() -> list[str]:
    """Every bill type that can be chosen (managers edit the list on the Bill
    types page; it is never empty)."""
    return [r["name"] for r in get_bill_type_rows()]


def bill_type_for(base: str) -> str | None:
    """Today's name of a built-in type ("food" may have been renamed to
    "meals"), or None if the manager deleted it."""
    return next((r["name"] for r in get_bill_type_rows() if r["base"] == base), None)


def default_bill_type() -> str:
    """Where a bill goes when its type is unknown: "other", or the last type
    in the list if "other" was deleted."""
    return bill_type_for("other") or bill_types()[-1]


def _scanned_bill_type(scanned: str | None, text: str) -> str:
    """Turn the type the scan worked out (always a built-in one) into a type
    from the manager's list."""
    scanned = scanned or "other"
    if scanned != "other" and bill_type_for(scanned):
        return bill_type_for(scanned)
    # not placed, or that type was deleted: a type whose name is written on
    # the bill or in the description
    low = text.lower()
    for row in get_bill_type_rows():
        if row["base"] != "other" and re.search(
                r"(?<![a-z])" + re.escape(row["name"]) + r"(?![a-z])", low):
            return row["name"]
    return default_bill_type()


templates.env.globals["bill_types"] = bill_types
# Added to the CSS/JS links (style.css?v=...) so the browser fetches the new
# file whenever it changes instead of showing an old cached copy.
# Worked out again on every page (not once at start-up), so a changed CSS/JS
# file is picked up straight away, without restarting the app.
class _StaticVersion:
    def __str__(self) -> str:
        return str(int(max(
            (p.stat().st_mtime for p in (config.BASE_DIR / "static").glob("*") if p.is_file()),
            default=0)))


templates.env.globals["STATIC_V"] = _StaticVersion()


def short_number(value) -> str:
    """Short form for the dashboard cards: 950 -> 950, 1000 -> 1k, 1001 -> 1k+,
    103501.28 -> 103.5k+, 2500000 -> 2.5M. The "+" means "a little more than"."""
    try:
        n = float(value or 0)
    except (TypeError, ValueError):
        return str(value)
    if abs(n) < 1000:
        return f"{n:.2f}".rstrip("0").rstrip(".")
    for size, unit in ((1_000_000_000, "B"), (1_000_000, "M"), (1000, "k")):
        if abs(n) >= size:
            shown = int(abs(n) / size * 10) / 10            # cut, never round up
            text = f"{shown:.1f}".rstrip("0").rstrip(".")
            more = "+" if shown * size < abs(n) else ""
            return f"{'-' if n < 0 else ''}{text}{unit}{more}"
    return str(value)


templates.env.filters["short"] = short_number


def utcnow() -> dt.datetime:
    """Current UTC time as a naive datetime (what the DB columns store)."""
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


def to_inr(amount: float, currency: str | None) -> float:
    """Convert an amount in the bill's currency to INR using the fixed local
    rate table (no third-party API). Unknown currencies are treated as INR."""
    rate = config.CURRENCY_RATES_TO_INR.get((currency or "INR").upper(), 1.0)
    return round((amount or 0.0) * rate, 2)


def currency_symbol(currency: str | None) -> str:
    return config.CURRENCY_SYMBOLS.get((currency or "INR").upper(), "₹")


def effective_amount(b: "Bill") -> float:
    """The spend that counts, IN INR: the manager-approved value if set,
    otherwise the bill's total price — converted from the bill's currency."""
    raw = b.approved_amount if b.approved_amount is not None else (b.amount or 0.0)
    return to_inr(raw, b.currency)


# expose currency helpers to templates so the bill list can show both the
# original amount (e.g. €277.29) and its INR equivalent.
templates.env.globals["to_inr"] = to_inr
templates.env.globals["currency_symbol"] = currency_symbol
templates.env.globals["BASE_SYMBOL"] = config.CURRENCY_SYMBOLS[config.BASE_CURRENCY]


# Create tables on import — idempotent, and works no matter how the app is
# launched (uvicorn, gunicorn, or the test client).
init_db()


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _redirect(url: str) -> RedirectResponse:
    return RedirectResponse(url=url, status_code=303)


def render(request: Request, name: str, ctx: dict | None = None) -> HTMLResponse:
    """Render a template using the current Starlette signature
    (request first), so it works across Starlette versions."""
    return templates.TemplateResponse(request, name, ctx or {})


def flash(request: Request, text: str, kind: str = "success") -> None:
    """Leave a one-time message for the next page the user sees."""
    request.session["flash"] = {"kind": kind, "text": text}


def pop_flash(request: Request) -> dict | None:
    return request.session.pop("flash", None)


# ---------------------------------------------------------------------------
# notifications (in-app messages shown on the dashboard)
# ---------------------------------------------------------------------------
def notify(db: Session, user_id: int, message: str) -> None:
    """Queue a message for a user. Saved by the caller's next db.commit()."""
    db.add(Notification(user_id=user_id, message=message[:500]))


def notify_managers(db: Session, message: str, except_id: int | None = None) -> None:
    managers = db.query(User.id).filter(User.role == "manager", User.is_active.is_(True)).all()
    for (mid,) in managers:
        if mid != except_id:
            notify(db, mid, message)


def unread_notifications(user: "User") -> list:
    """The user's unread messages, newest first (used by the templates)."""
    db = object_session(user)
    if db is None:
        return []
    return (db.query(Notification)
            .filter(Notification.user_id == user.id, Notification.read_at.is_(None))
            .order_by(Notification.created_at.desc(), Notification.id.desc())
            .limit(30).all())


def recent_notifications(user: "User") -> list:
    """ALL of the user's messages for the bell dropdown — read and unread —
    newest first (the latest 50)."""
    db = object_session(user)
    if db is None:
        return []
    return (db.query(Notification)
            .filter(Notification.user_id == user.id)
            .order_by(Notification.created_at.desc(), Notification.id.desc())
            .limit(50).all())


templates.env.globals["unread_notifications"] = unread_notifications
templates.env.globals["recent_notifications"] = recent_notifications


# ---------------------------------------------------------------------------
# root + auth
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def root(request: Request, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return _redirect("/login")
    return _redirect("/dashboard")


@app.get("/signup", response_class=HTMLResponse)
def signup_form(request: Request, db: Session = Depends(get_db)):
    return render(request, "signup.html",
                  {"user": get_current_user(request, db), "error": None})


@app.post("/signup")
def signup(
    request: Request,
    name: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    role: str = Form("employee"),
    manager_code: str = Form(""),
    employee_code: str = Form(""),
    db: Session = Depends(get_db),
):
    email = email.strip().lower()
    if role not in ("employee", "manager"):
        role = "employee"

    # Every sign-up requires a secret code for its role.
    #  - manager code lives in the DB and is changed only via direct DB access
    #  - employee code is managed by the manager from inside the app
    if role == "manager":
        secret = get_manager_secret()
        if not secret or manager_code.strip() != secret:
            return render(request, "signup.html",
                          {"user": None,
                           "error": "Invalid manager secret code. Ask your administrator for it.",
                           "name": name, "email": email, "role": role})
    else:
        secret = get_employee_secret()
        if not secret or employee_code.strip() != secret:
            return render(request, "signup.html",
                          {"user": None,
                           "error": "Invalid employee secret code. Ask your manager for it.",
                           "name": name, "email": email, "role": role})

    if len(password) < config.MIN_PASSWORD_LENGTH:
        return render(request, "signup.html",
                      {"user": None,
                       "error": f"Password must be at least {config.MIN_PASSWORD_LENGTH} characters.",
                       "name": name, "email": email, "role": role})

    if db.query(User).filter(User.email == email).first():
        return render(request, "signup.html",
                      {"user": None, "error": "That email is already registered.",
                       "name": name, "email": email, "role": role})
    user = User(
        user_code=next_user_code(db, role),
        name=name.strip(),
        email=email,
        password_hash=hash_password(password),
        role=role,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    request.session["user_id"] = user.id
    return _redirect("/dashboard")


# --- login throttle (in memory; resets when the app restarts) ---------------
_login_failures: dict[tuple[str, str], list[float]] = defaultdict(list)


def _login_key(request: Request, email: str) -> tuple[str, str]:
    return (email, request.client.host if request.client else "?")


def _login_locked(key: tuple[str, str]) -> bool:
    cutoff = time.time() - config.LOGIN_LOCK_MINUTES * 60
    recent = [t for t in _login_failures.get(key, []) if t > cutoff]
    if recent:
        _login_failures[key] = recent
    else:
        _login_failures.pop(key, None)
    return len(recent) >= config.LOGIN_MAX_FAILURES


@app.get("/login", response_class=HTMLResponse)
def login_form(request: Request, db: Session = Depends(get_db)):
    return render(request, "login.html",
                  {"user": get_current_user(request, db), "error": None})


@app.post("/login")
def login(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    email = email.strip().lower()
    key = _login_key(request, email)
    if _login_locked(key):
        return render(request, "login.html",
                      {"user": None,
                       "error": f"Too many wrong passwords. Please wait "
                                f"{config.LOGIN_LOCK_MINUTES} minutes and try again."})
    user = db.query(User).filter(User.email == email).first()
    if not user or not verify_password(password, user.password_hash):
        _login_failures[key].append(time.time())
        return render(request, "login.html",
                      {"user": None, "error": "Invalid email or password."})
    _login_failures.pop(key, None)
    if not user.is_active:
        # Not logged in — but remember who they are (password was correct) so
        # they can send the manager a reactivation request from this page.
        request.session.clear()
        request.session["inactive_user_id"] = user.id
        return render(request, "login.html", _inactive_ctx(user))
    if user.password_reset_requested_at is not None and not user.must_change_password:
        # they remembered the password after all — the request is no longer needed
        user.password_reset_requested_at = None
        db.commit()
    request.session.clear()
    request.session["user_id"] = user.id
    # after a password reset, the first stop is choosing a new password
    return _redirect("/profile" if user.must_change_password else "/dashboard")


_FORGOT_SENT = ("If that email belongs to an active employee account, your manager has "
                "been asked to reset the password. They will give you a temporary "
                "password — log in with it and choose a new one.")


@app.get("/forgot-password", response_class=HTMLResponse)
def forgot_form(request: Request):
    return render(request, "forgot.html", {"user": None, "message": None})


@app.post("/forgot-password")
def forgot_password(request: Request, email: str = Form(...), db: Session = Depends(get_db)):
    """An employee who forgot their password asks the manager to reset it.
    The reply is the same whether or not the email exists, so this page can't
    be used to find out who has an account."""
    target = db.query(User).filter(User.email == email.strip().lower()).first()
    if (target and target.role == "employee" and target.is_active
            and target.password_reset_requested_at is None):   # ask only once
        target.password_reset_requested_at = utcnow()
        notify_managers(db, f"{target.name} ({target.user_code}) forgot their password "
                            f"and asks for a reset — see the Employees page.")
        db.commit()
    return render(request, "forgot.html", {"user": None, "message": _FORGOT_SENT})


def _inactive_ctx(user: "User", **extra) -> dict:
    ctx = {
        "user": None,
        "error": "Your account has been deactivated.",
        "inactive": True,
        "request_pending": user.reactivation_requested_at is not None,
        "request_note": user.reactivation_note or "",
        # why the manager declined the last request (shown until a new one is sent)
        "decline_reason": user.reactivation_decline_reason,
    }
    ctx.update(extra)
    return ctx


@app.post("/reactivation-request")
def reactivation_request(
    request: Request,
    note: str = Form(""),
    db: Session = Depends(get_db),
):
    """A deactivated employee asks the manager to activate the account again.
    Only reachable right after a correct-password login on an inactive account."""
    uid = request.session.get("inactive_user_id")
    target = db.query(User).filter(User.id == uid).first() if uid else None
    if not target or target.is_active:
        request.session.pop("inactive_user_id", None)
        return _redirect("/login")
    target.reactivation_requested_at = utcnow()
    target.reactivation_note = note.strip()[:500] or None
    target.reactivation_decline_reason = None   # a fresh request replaces the old answer
    db.commit()
    return render(request, "login.html", _inactive_ctx(
        target, error=None,
        message="Your request has been sent to the manager. "
                "You can log in again once it is approved."))


@app.post("/logout")
def logout(request: Request):
    request.session.clear()
    return _redirect("/login")


@app.get("/logout")
def logout_link(request: Request):
    """Old bookmark/link: logging out needs the Logout button (a POST), so a
    link on another site can't log people out. Just go back to the app."""
    return _redirect("/")


# ---------------------------------------------------------------------------
# profile
# ---------------------------------------------------------------------------
def _profile_ctx(request: Request, user: "User", **extra) -> dict:
    """Build the profile-page context, adding the manager-only employee
    sign-up code (and any pending message) when the user is a manager."""
    ctx = {"user": user, "field_errors": {}, "min_password": config.MIN_PASSWORD_LENGTH}
    if user.role == "manager":
        ctx["employee_secret"] = get_employee_secret()
        ctx["emp_code_msg"] = request.session.pop("emp_code_msg", None)
        ctx["limits"] = get_category_limits()
        ctx["limits_msg"] = request.session.pop("limits_msg", None)
    ctx.update(extra)
    return ctx


@app.get("/profile", response_class=HTMLResponse)
def profile(request: Request, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return _redirect("/login")
    return render(request, "profile.html", _profile_ctx(request, user))


@app.post("/profile")
def update_profile(
    request: Request,
    name: str = Form(...),
    current_password: str = Form(""),
    password: str = Form(""),
    confirm_password: str = Form(""),
    db: Session = Depends(get_db),
):
    user = get_current_user(request, db)
    if not user:
        return _redirect("/login")

    user.name = name.strip()  # name can always be updated

    # password change is optional; if requested it must be verified
    if password.strip() or confirm_password.strip() or current_password.strip():
        if not verify_password(current_password, user.password_hash):
            db.commit()
            return render(request, "profile.html",
                          _profile_ctx(request, user, field_errors={
                              "current_password": "Current password is incorrect."
                              if current_password else "Enter your current password."}))
        if len(password) < config.MIN_PASSWORD_LENGTH:
            db.commit()
            return render(request, "profile.html",
                          _profile_ctx(request, user, field_errors={
                              "password": f"New password must be at least "
                                          f"{config.MIN_PASSWORD_LENGTH} characters."}))
        if password != confirm_password:
            db.commit()
            return render(request, "profile.html",
                          _profile_ctx(request, user, field_errors={
                              "confirm_password": "This does not match the new password."}))
        user.password_hash = hash_password(password)
        user.must_change_password = False
        db.commit()
        return render(request, "profile.html",
                      _profile_ctx(request, user, message="Password changed successfully."))

    db.commit()
    return render(request, "profile.html",
                  _profile_ctx(request, user, message="Profile updated."))


# ---------------------------------------------------------------------------
# the simple upload page (+ file, description, submit) — from your screenshot
# ---------------------------------------------------------------------------
@app.get("/upload", response_class=HTMLResponse)
def upload_form(request: Request, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return _redirect("/login")
    if user.must_change_password:
        return _redirect("/profile")
    note = pop_flash(request) or {}
    return render(request, "upload.html",
                  {"user": user,
                   "message": note.get("text") if note.get("kind") == "success" else None,
                   "error": note.get("text") if note.get("kind") == "error" else None})


# --- uploads waiting for the employee to confirm the scanned details ---------
# The scan result is kept in a small JSON file next to the uploaded file until
# the employee presses "Save bill" (or cancels). Nothing reaches the database
# before that, so a wrong scan can be corrected first.
PENDING_DIR = config.UPLOAD_DIR / "_pending"
PENDING_DIR.mkdir(exist_ok=True)
PENDING_MAX_AGE_HOURS = 24
_TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")


def _save_pending(token: str, data: dict) -> None:
    (PENDING_DIR / f"{token}.json").write_text(json.dumps(data), encoding="utf-8")


def _load_pending(token: str, user: "User") -> dict | None:
    """The waiting upload for this token — only for the user who uploaded it."""
    if not _TOKEN_RE.match(token or ""):
        return None
    path = PENDING_DIR / f"{token}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if data.get("user_id") == user.id else None


def _drop_pending(token: str, data: dict, keep_file: bool = False) -> None:
    (PENDING_DIR / f"{token}.json").unlink(missing_ok=True)
    if not keep_file:
        (config.UPLOAD_DIR / data["safe_name"]).unlink(missing_ok=True)


def _cleanup_pending() -> None:
    """Remove uploads that were scanned but never confirmed (older than a day)."""
    cutoff = time.time() - PENDING_MAX_AGE_HOURS * 3600
    for path in PENDING_DIR.glob("*.json"):
        try:
            if path.stat().st_mtime > cutoff:
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            name = str(data.get("safe_name", ""))
            if _TOKEN_RE.match(name.rsplit(".", 1)[0]):
                (config.UPLOAD_DIR / name).unlink(missing_ok=True)
            path.unlink(missing_ok=True)
        except (OSError, ValueError):
            continue


def _looks_like(raw: bytes, ext: str) -> bool:
    """True if the uploaded bytes really are a PDF / an image."""
    if ext == ".pdf":
        return b"%PDF-" in raw[:1024]
    try:
        Image.open(io.BytesIO(raw)).verify()
        return True
    except Exception:  # noqa: BLE001
        return False


@app.get("/uploads/{file_name}")
def bill_file(file_name: str, request: Request, db: Session = Depends(get_db)):
    """Serve an uploaded bill — only to a logged-in manager or the employee
    who uploaded it. (Uploads are not public files.)"""
    user = get_current_user(request, db)
    if not user:
        return _redirect("/login")
    bill = db.query(Bill).filter(Bill.file_path == file_name).first()
    if not bill or (user.role != "manager" and bill.uploader_id != user.id):
        return PlainTextResponse("Not found.", status_code=404)
    path = config.UPLOAD_DIR / bill.file_path
    if not path.is_file():
        return PlainTextResponse("Not found.", status_code=404)
    return FileResponse(path, headers={"X-Content-Type-Options": "nosniff",
                                       "Cache-Control": "private, no-store"})


@app.post("/upload", response_class=HTMLResponse)
async def upload_bill(
    request: Request,
    file: UploadFile = File(...),
    description: str = Form(""),
    db: Session = Depends(get_db),
):
    user = get_current_user(request, db)
    if not user:
        return _redirect("/login")

    if user.must_change_password:
        return _redirect("/profile")
    _cleanup_pending()

    def fail(msg: str):
        return render(request, "upload.html",
                      {"user": user, "message": None, "error": msg})

    description = description.strip()
    if not description:      # shown right under the description box
        return render(request, "upload.html",
                      {"user": user, "message": None, "error": None,
                       "desc_error": "Please describe this bill."})

    # --- validate file ---
    filename = file.filename or ""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in config.ALLOWED_EXTENSIONS:
        return fail(f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(config.ALLOWED_EXTENSIONS))}")

    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    too_large = f"File too large (limit {config.MAX_UPLOAD_MB} MB)."
    if file.size is not None and file.size > limit:   # refuse before reading it
        return fail(too_large)
    raw = await file.read(limit + 1)
    if len(raw) > limit:
        return fail(too_large)
    if not raw:
        return fail("The file is empty.")
    # the contents must really be what the extension says (not just a renamed file)
    if not _looks_like(raw, ext):
        return fail("This file is not a valid " + ("PDF." if ext == ".pdf" else "image."))

    # --- DEDUP #1: exact same file bytes ---
    fhash = ai_extractor.file_hash(raw)
    existing = db.query(Bill).filter(Bill.file_hash == fhash).first()
    if existing:
        return fail(
            f"This exact file was already uploaded as {existing.bill_code} "
            f"by {existing.uploader.name}. A bill can only be submitted once."
        )

    # --- save the file ---
    safe_name = f"{uuid.uuid4().hex}{ext}"
    dest = config.UPLOAD_DIR / safe_name
    with open(dest, "wb") as fh:
        fh.write(raw)

    # --- run the local AI model ---
    # (in a worker thread, so a slow scan doesn't freeze the app for everyone)
    try:
        result = await run_in_threadpool(ai_extractor.extract_bill, str(dest), description, filename)
    except Exception:  # noqa: BLE001
        dest.unlink(missing_ok=True)
        return fail("This file could not be read. Please upload a clear photo or PDF of the bill.")

    # --- DEDUP #2: same bill content, even across different employees ---
    has_content = any([result.order_id, result.amount, result.vendor, result.bill_date])
    fingerprint = ai_extractor.bill_fingerprint(result) if has_content else fhash
    dup = db.query(Bill).filter(Bill.fingerprint == fingerprint).first()
    if dup:
        dest.unlink(missing_ok=True)
        return fail(
            f"This bill is already recorded as {dup.bill_code} (uploaded by "
            f"{dup.uploader.name}). The same bill cannot be submitted twice."
        )

    category = _scanned_bill_type(result.category, f"{description}\n{result.raw_text or ''}")

    # Nothing is saved to the database yet: the employee first checks the
    # scanned details on the review page and corrects anything the scan got wrong.
    token = safe_name.rsplit(".", 1)[0]
    _save_pending(token, {
        "user_id": user.id,
        "safe_name": safe_name,
        "file_name": filename[:255],
        "file_hash": fhash,
        "fingerprint": fingerprint,
        "description": description,
        "scan": {
            "order_id": result.order_id or "",
            "amount": result.amount or 0.0,
            "currency": result.currency or config.BASE_CURRENCY,
            "category": category,
            "vendor": result.vendor or "",
            "bill_date": (normalize_date(result.bill_date) if result.bill_date else None) or "",
            "food_share_count": result.food_share_count,
            "food_reason": result.food_reason,
            "raw_text": result.raw_text,
            "engine": result.engine,
            "rupee_icon": result.rupee_icon,
        },
    })
    return _redirect(f"/upload/review/{token}")


def _review_ctx(user: "User", token: str, data: dict,
                form: dict | None = None, error: str | None = None,
                field_errors: dict | None = None) -> dict:
    scan = data["scan"]
    values = form or {
        "order_id": scan["order_id"],
        "amount": f"{scan['amount']:.2f}" if scan["amount"] else "",
        "currency": scan["currency"],
        "category": scan["category"],
        "vendor": scan["vendor"],
        "bill_date": scan["bill_date"] or dt.date.today().strftime(DATE_DISPLAY_FORMAT),
        # a bill is always for at least one person
        "food_share_count": str(max(1, scan["food_share_count"] or 1)),
    }
    return {
        "user": user, "token": token, "scan": scan, "v": values, "error": error,
        "field_errors": field_errors or {},
        "file_name": data["file_name"],
        "is_image": not data["safe_name"].lower().endswith(".pdf"),
        "description": data["description"],
        "currencies": list(config.CURRENCY_RATES_TO_INR),
    }


@app.get("/upload/review/{token}", response_class=HTMLResponse)
def review_form(token: str, request: Request, db: Session = Depends(get_db)):
    """Step 2 of an upload: show what the scan read so it can be corrected."""
    user = get_current_user(request, db)
    if not user:
        return _redirect("/login")
    data = _load_pending(token, user)
    if not data:
        flash(request, "That upload is no longer waiting. Please upload the bill again.", "error")
        return _redirect("/upload")
    return render(request, "upload_review.html", _review_ctx(user, token, data))


@app.get("/upload/review/{token}/file")
def review_file(token: str, request: Request, db: Session = Depends(get_db)):
    """The not-yet-saved bill file, for the preview on the review page."""
    user = get_current_user(request, db)
    data = _load_pending(token, user) if user else None
    path = config.UPLOAD_DIR / data["safe_name"] if data else None
    if not path or not path.is_file():
        return PlainTextResponse("Not found.", status_code=404)
    return FileResponse(path, headers={"X-Content-Type-Options": "nosniff",
                                       "Cache-Control": "private, no-store"})


@app.post("/upload/review/{token}")
def review_save(
    token: str,
    request: Request,
    action: str = Form("save"),
    order_id: str = Form(""),
    amount: str = Form(""),
    currency: str = Form(""),
    category: str = Form(""),
    vendor: str = Form(""),
    bill_date: str = Form(""),
    food_share_count: str = Form(""),
    db: Session = Depends(get_db),
):
    """Save the confirmed bill (or cancel the upload)."""
    user = get_current_user(request, db)
    if not user:
        return _redirect("/login")
    data = _load_pending(token, user)
    if not data:
        flash(request, "That upload is no longer waiting. Please upload the bill again.", "error")
        return _redirect("/upload")

    if action == "cancel":
        _drop_pending(token, data)
        flash(request, "Upload cancelled — nothing was saved.")
        return _redirect("/upload")

    form = {
        "order_id": order_id.strip()[:120], "amount": amount.strip(),
        "currency": currency.strip().upper(), "category": category.strip(),
        "vendor": vendor.strip()[:255], "bill_date": bill_date.strip(),
        "food_share_count": food_share_count.strip(),
    }

    def again(msg: str):
        return render(request, "upload_review.html",
                      _review_ctx(user, token, data, form=form, error=msg))

    if form["category"] not in bill_types():
        form["category"] = default_bill_type()

    # Every problem is shown right under its own box (the page checks the same
    # things before sending; this is the check that cannot be skipped).
    errs: dict[str, str] = {}
    if not form["order_id"]:
        errs["order_id"] = "Please enter the order / booking ID."

    price = 0.0
    amt = form["amount"]
    if not amt:
        errs["amount"] = "Please enter the total price."
    elif len(amt) > 12 or not re.fullmatch(r"[0-9]+\.?[0-9]*|\.[0-9]+", amt):
        errs["amount"] = "Total price must be a number only, like 650 or 650.50."
    else:
        price = float(amt)
        if price <= 0:
            errs["amount"] = "Total price must be more than 0."

    date_value = None
    if not form["bill_date"]:
        errs["bill_date"] = "Please enter the bill date."
    else:
        date_value = normalize_date(form["bill_date"])
        if not date_value:
            errs["bill_date"] = "Enter the bill date like 18-Jun-2026."

    if not form["vendor"]:
        errs["vendor"] = "Please enter the vendor."

    # left empty = the bill was for one person
    fsc = form["food_share_count"] = form["food_share_count"] or "1"
    if len(fsc) > 4 or not re.fullmatch(r"[0-9]+", fsc):
        errs["food_share_count"] = "The number of people must be a number only (up to 9999)."
    elif int(fsc) < 1:
        errs["food_share_count"] = "A bill is for at least 1 person."

    if errs:
        return render(request, "upload_review.html",
                      _review_ctx(user, token, data, form=form, field_errors=errs))
    if form["currency"] not in config.CURRENCY_RATES_TO_INR:
        return again("Please choose the bill's currency.")

    # the same bill may have been saved by someone else while this one waited
    dup = db.query(Bill).filter(or_(Bill.file_hash == data["file_hash"],
                                    Bill.fingerprint == data["fingerprint"])).first()
    if dup:
        _drop_pending(token, data)
        flash(request, f"This bill is already recorded as {dup.bill_code} (uploaded by "
                       f"{dup.uploader.name}). The same bill cannot be submitted twice.", "error")
        return _redirect("/upload")

    scan = data["scan"]
    bill = Bill(
        bill_code=next_bill_code(db),
        uploader_id=user.id,
        file_name=data["file_name"],
        file_path=data["safe_name"],
        file_hash=data["file_hash"],
        fingerprint=data["fingerprint"],
        vendor=form["vendor"] or None,
        bill_date=date_value,
        amount=price,
        scanned_amount=scan["amount"] or 0.0,
        currency=form["currency"],
        category=form["category"],
        order_id=form["order_id"] or None,
        invoice_number=form["order_id"] or None,
        raw_text=scan["raw_text"],
        description=data["description"],
        food_share_count=int(fsc),
        food_reason=scan["food_reason"],
        status="pending",
    )
    db.add(bill)
    try:
        db.flush()
        notify_managers(db, f"New bill {bill.bill_code} from {user.name} "
                            f"({user.user_code}) is waiting for review.", except_id=user.id)
        db.commit()
    except IntegrityError:
        # Two saves landed at the same moment (same bill, or the same new bill
        # code). Undo cleanly; the upload is still waiting, so they can retry.
        db.rollback()
        return again("Another bill was being saved at the same moment. Please press Save again.")

    _drop_pending(token, data, keep_file=True)
    flash(request, f"Saved as {bill.bill_code} — {currency_symbol(bill.currency)}{bill.amount:.2f}, "
                   f"{bill.category}, dated {bill.bill_date}. Status: pending approval.")
    return _redirect("/upload")


# ---------------------------------------------------------------------------
# dashboards
# ---------------------------------------------------------------------------
def _load_bills(db: Session, user: "User") -> list[Bill]:
    """Every bill this user may see (manager: all, employee: own), newest
    first — one query incl. uploader + decider, without the big OCR text."""
    query = db.query(Bill).options(joinedload(Bill.uploader), joinedload(Bill.decider),
                                   defer(Bill.raw_text))
    if user.role != "manager":
        query = query.filter(Bill.uploader_id == user.id)
    return query.order_by(Bill.created_at.desc()).all()


# --- search & filters (shared by the dashboards and the CSV export) ----------
_FILTER_KEYS = ("q", "status", "category", "employee", "date_from", "date_to")


def _read_filters(request: Request) -> dict:
    return {k: request.query_params.get(k, "").strip() for k in _FILTER_KEYS}


def _iso_date(s: str) -> dt.date | None:
    try:
        return dt.date.fromisoformat(s)
    except ValueError:
        return None


def _apply_filters(bills: list[Bill], f: dict) -> list[Bill]:
    q = f["q"].lower()
    d_from, d_to = _iso_date(f["date_from"]), _iso_date(f["date_to"])
    out = []
    for b in bills:
        if f["status"] and b.status != f["status"]:
            continue
        if f["category"] and (b.category or "other") != f["category"]:
            continue
        if f["employee"] and b.uploader.user_code != f["employee"]:
            continue
        if q:
            hay = " ".join(x for x in (b.bill_code, b.order_id, b.vendor, b.description,
                                       b.uploader.name, b.uploader.user_code) if x).lower()
            if q not in hay:
                continue
        if d_from or d_to:
            d = _bill_datetime(b).date()
            if (d_from and d < d_from) or (d_to and d > d_to):
                continue
        out.append(b)
    return out


def _paginate(total: int, page_param: str, filters: dict) -> dict:
    """Work out which slice of the bills table to show and the page links.
    The links keep the current search/filters."""
    per_page = config.BILLS_PER_PAGE
    pages = max(1, -(-total // per_page))            # ceil
    try:
        page = int(page_param)
    except (TypeError, ValueError):
        page = 1
    page = min(max(page, 1), pages)
    # page numbers to show: first, last and the ones around the current page;
    # None marks a gap ("…")
    wanted = sorted({1, pages, page - 1, page, page + 1} & set(range(1, pages + 1)))
    numbers: list[int | None] = []
    for n in wanted:
        if numbers and numbers[-1] is not None and n - numbers[-1] > 1:
            numbers.append(None)
        numbers.append(n)
    query = urlencode({k: v for k, v in filters.items() if v})
    return {
        "page": page, "pages": pages, "numbers": numbers,
        "start": (page - 1) * per_page, "end": min(page * per_page, total),
        "total": total,
        "base": "/dashboard?" + (query + "&" if query else ""),   # + "page=N#bills"
    }


def _limit_warnings(bills: list[Bill], limits: dict[str, float]) -> dict[int, str]:
    """For each PENDING bill: a warning if approving it would push that
    employee's approved spend in that category, in that month, over the limit."""
    if not limits:
        return {}

    def key(b: Bill):
        return (b.uploader_id, b.category or "other", _bill_datetime(b).strftime("%Y-%m"))

    spent: dict[tuple, float] = defaultdict(float)
    for b in bills:
        if b.status == "approved":
            spent[key(b)] += effective_amount(b)
    sym = config.CURRENCY_SYMBOLS[config.BASE_CURRENCY]
    out = {}
    for b in bills:
        limit = limits.get(b.category or "other")
        if b.status != "pending" or not limit:
            continue
        total = spent[key(b)] + effective_amount(b)
        if total > limit:
            out[b.id] = (f"Approving this takes {b.uploader.name}'s {b.category or 'other'} spend "
                         f"for {_bill_datetime(b).strftime('%b %Y')} to {sym}{total:,.2f} — "
                         f"over the {sym}{limit:,.2f} monthly limit.")
    return out


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return _redirect("/login")
    if user.must_change_password:
        return _redirect("/profile")

    all_bills = _load_bills(db, user)
    filters = _read_filters(request)
    matching = _apply_filters(all_bills, filters)
    pager = _paginate(len(matching), request.query_params.get("page", "1"), filters)
    ctx = {
        "user": user,
        # the table shows one page (config.BILLS_PER_PAGE bills) at a time
        "bills": matching[pager["start"]:pager["end"]],
        "pager": pager,
        "match_count": len(matching),
        "total_count": len(all_bills),
        "kpis": _kpis(all_bills),          # the cards always describe ALL bills
        "filters": filters,
        "filtered": any(filters.values()),
        "flash": pop_flash(request),
    }

    if user.role == "manager":
        employees = (db.query(User).filter(User.role == "employee")
                     .order_by(User.user_code).all())
        # employees waiting on a reactivation or password-reset request go to
        # the top of the list
        employees.sort(key=lambda e: e.reactivation_requested_at is None
                       and e.password_reset_requested_at is None)
        ctx.update({
            "employees": employees,
            "resets_waiting": sum(1 for e in employees if e.password_reset_requested_at),
            "requests_waiting": sum(1 for e in employees if e.reactivation_requested_at),
            "limit_warnings": _limit_warnings(all_bills, get_category_limits()),
            # the only manager may decide their own bills (nobody else can)
            "sole_manager": not _other_manager_exists(db, user),
        })
        return render(request, "dashboard_manager.html", ctx)
    return render(request, "dashboard_employee.html", ctx)


def _csv_safe(value) -> str:
    """Text for a CSV cell. A leading = + - @ would be run as a formula by
    Excel, so such text is prefixed with an apostrophe."""
    s = "" if value is None else str(value)
    return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s


_EXPORT_COLUMNS = ["Bill", "Employee ID", "Employee", "Order ID", "Bill type", "Bill date",
                   "Vendor", "Currency", "Bill amount", "Approved amount",
                   "Counted amount (INR)", "Status", "Decided by", "Decision note",
                   "Shared by (people)", "Description", "Uploaded on"]


def _export_rows(bills: list[Bill]) -> list[list[str]]:
    """The export as plain rows — used by both the preview page and the CSV
    file, so what you see in the preview is exactly what the file contains."""
    return [[
        b.bill_code, b.uploader.user_code, b.uploader.name or "",
        b.order_id or "", b.category or "other", b.bill_date or "",
        b.vendor or "", b.currency or "INR", f"{b.amount or 0:.2f}",
        "" if b.approved_amount is None else f"{b.approved_amount:.2f}",
        f"{effective_amount(b):.2f}", b.status,
        b.decider.name if b.decider else "", b.decision_note or "",
        str(b.food_share_count or 1),
        b.description or "",
        b.created_at.strftime("%Y-%m-%d") if b.created_at else "",
    ] for b in bills]


@app.get("/bills/export", response_class=HTMLResponse)
def export_preview(request: Request, db: Session = Depends(get_db)):
    """The Export CSV page (its own page, opened from the top menu): choose
    filters, see exactly what the CSV file will contain, then download it."""
    user = get_current_user(request, db)
    if not user:
        return _redirect("/login")
    if user.must_change_password:
        return _redirect("/profile")
    filters = _read_filters(request)
    bills = _apply_filters(_load_bills(db, user), filters)
    employees = []
    if user.role == "manager":   # for the "Any employee" filter
        employees = (db.query(User).filter(User.role == "employee")
                     .order_by(User.user_code).all())
    return render(request, "export_preview.html", {
        "user": user,
        "filters": filters,
        "filtered": any(filters.values()),
        "employees": employees,
        "columns": _EXPORT_COLUMNS,
        "rows": _export_rows(bills),
        "total_inr": round(sum(effective_amount(b) for b in bills if b.status != "rejected"), 2),
        "query": request.url.query,
    })


@app.get("/bills/export.csv")
def export_bills(request: Request, db: Session = Depends(get_db)):
    """Step 2: download the previewed bills as a CSV file (opens in Excel).
    Employees get only their own bills."""
    user = get_current_user(request, db)
    if not user:
        return _redirect("/login")
    bills = _apply_filters(_load_bills(db, user), _read_filters(request))

    buf = io.StringIO()
    out = csv.writer(buf)
    out.writerow(_EXPORT_COLUMNS)
    for row in _export_rows(bills):
        out.writerow([_csv_safe(cell) for cell in row])
    name = f"billbook-bills-{dt.date.today().isoformat()}.csv"
    # the BOM makes Excel read the rupee/euro signs and non-English text correctly
    return Response("\ufeff" + buf.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"',
                             "Cache-Control": "no-store"})


@app.post("/notifications/read")
def notifications_read(request: Request, next: str = Form("/dashboard"),
                       db: Session = Depends(get_db)):
    """Mark all of the user's messages as read, then go back to the page the
    bell was opened on."""
    user = get_current_user(request, db)
    if not user:
        return _redirect("/login")
    (db.query(Notification)
     .filter(Notification.user_id == user.id, Notification.read_at.is_(None))
     .update({"read_at": utcnow()}, synchronize_session=False))
    db.commit()
    # only ever go back to a page of this app (never to another website)
    safe = next.startswith("/") and not next.startswith("//") and "\\" not in next
    return _redirect(next if safe else "/dashboard")


@app.post("/settings/limits")
async def update_limits(request: Request, db: Session = Depends(get_db)):
    """Manager sets the monthly spend limit per category (empty = no limit)."""
    user = get_current_user(request, db)
    if not user or user.role != "manager":
        return _redirect("/login")
    form = await request.form()
    limits = {}
    for cat in bill_types():
        value = ai_extractor._to_float(str(form.get(f"limit_{cat}", "")))
        if value > 0:
            limits[cat] = value
    set_category_limits(limits)
    request.session["limits_msg"] = "Spend limits updated."
    return _redirect("/profile")


# --- bill types: the manager's own list (add / rename / delete) --------------
def _bill_type_name_error(new: str, current: str | None = None) -> str | None:
    """Why this (already tidied) name cannot be used, or None if it is fine."""
    if not new:
        return "Please enter a name for the bill type."
    if not re.fullmatch(r"[a-z][a-z0-9 &/-]*", new):
        return "Use letters, numbers and spaces only, starting with a letter."
    if not 2 <= len(new) <= 30:
        return "The name must be 2 to 30 characters long."
    if new != current and new in bill_types():
        return f"“{new.capitalize()}” is already a bill type."
    return None


def _tidy_type_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip()).lower()


# The pictures a manager can choose for a bill type.
BILL_TYPE_ICONS = [
    "🧾", "🏷️", "🍽️", "🍕", "☕", "🛒", "📦", "🎁", "⛽", "🚗", "🚕", "🚌", "🚆", "✈️",
    "🚲", "🅿️", "🏨", "🏠", "🏢", "🔧", "🛠️", "💡", "💧", "📱", "💻", "🖨️", "🌐", "📞",
    "✉️", "🚚", "📚", "🖊️", "🎓", "💊", "🏥", "👕", "🧹", "🎟️", "🎉", "💼", "💳", "🏦",
]
_DEFAULT_TYPE_ICON = {"petrol": "⛽", "food": "🍽️", "hotel": "🏨", "flight": "✈️",
                      "bus": "🚌", "product": "📦", "other": "🧾"}


def _type_icon(row: dict) -> str:
    """The picture shown for a bill type: the chosen one, or a default."""
    icon = row.get("icon")
    return icon if icon in BILL_TYPE_ICONS else _DEFAULT_TYPE_ICON.get(row.get("base"), "🏷️")


def bill_type_icons() -> dict[str, str]:
    """name -> picture, for the bill type dropdowns."""
    return {r["name"]: _type_icon(r) for r in get_bill_type_rows()}


templates.env.globals["bill_type_icons"] = bill_type_icons


def _bill_types_ctx(db: Session, user: "User", **extra) -> dict:
    used = dict(db.query(Bill.category, func.count(Bill.id)).group_by(Bill.category).all())
    rows = [{"name": r["name"], "icon": _type_icon(r), "count": used.get(r["name"], 0)}
            for r in get_bill_type_rows()]
    return {"user": user, "rows": rows,
            "in_use": sum(1 for r in rows if r["count"]),
            "bills_total": sum(r["count"] for r in rows),
            "icons": BILL_TYPE_ICONS, "new_icon": "🏷️",
            "error": None, "typed": "", "edit_name": None, "edit_error": None,
            "edit_typed": "", "edit_icon": None, **extra}


def _bill_types_manager(request: Request, db: Session) -> "User | None":
    user = get_current_user(request, db)
    return user if user and user.role == "manager" else None


@app.get("/bill-types", response_class=HTMLResponse)
def bill_types_page(request: Request, db: Session = Depends(get_db)):
    """Manager's page for the list of bill types."""
    user = _bill_types_manager(request, db)
    if not user:
        return _redirect("/login")
    if user.must_change_password:
        return _redirect("/profile")
    return render(request, "bill_types.html",
                  _bill_types_ctx(db, user, flash=pop_flash(request)))


@app.post("/bill-types", response_class=HTMLResponse)
def bill_types_add(request: Request, name: str = Form(""), icon: str = Form(""),
                   db: Session = Depends(get_db)):
    user = _bill_types_manager(request, db)
    if not user:
        return _redirect("/login")
    new = _tidy_type_name(name)
    error = _bill_type_name_error(new)
    if error:
        return render(request, "bill_types.html",
                      _bill_types_ctx(db, user, error=error, typed=name.strip(),
                                      new_icon=icon if icon in BILL_TYPE_ICONS else "🏷️"))
    rows = get_bill_type_rows()
    # new types go in front of "other", which reads best at the end of a list
    at = next((i for i, r in enumerate(rows) if r["base"] == "other"), len(rows))
    rows.insert(at, {"name": new, "base": None,
                     "icon": icon if icon in BILL_TYPE_ICONS else None})
    set_bill_type_rows(rows)
    flash(request, f"Bill type “{new.capitalize()}” added. It can now be chosen on bills.")
    return _redirect("/bill-types")


@app.post("/bill-types/rename", response_class=HTMLResponse)
def bill_types_rename(request: Request, name: str = Form(""), new_name: str = Form(""),
                      icon: str = Form(""), db: Session = Depends(get_db)):
    """Change a bill type's name and / or picture; the bills filed under it
    and its spend limit follow a new name."""
    user = _bill_types_manager(request, db)
    if not user:
        return _redirect("/login")
    rows = get_bill_type_rows()
    row = next((r for r in rows if r["name"] == name), None)
    if not row:
        return _redirect("/bill-types")
    new = _tidy_type_name(new_name)
    error = _bill_type_name_error(new, current=name)
    if error:
        return render(request, "bill_types.html",
                      _bill_types_ctx(db, user, edit_name=name, edit_error=error,
                                      edit_typed=new_name.strip(),
                                      edit_icon=icon if icon in BILL_TYPE_ICONS else None))
    if icon in BILL_TYPE_ICONS and icon != _type_icon(row):
        row["icon"] = icon
        set_bill_type_rows(rows)
        if new == name:
            flash(request, f"Icon for “{name.capitalize()}” changed.")
    if new != name:
        row["name"] = new
        set_bill_type_rows(rows)
        db.query(Bill).filter(Bill.category == name).update(
            {Bill.category: new}, synchronize_session=False)
        db.commit()
        limits = get_category_limits()
        if name in limits:
            limits[new] = limits.pop(name)
            set_category_limits(limits)
        flash(request, f"Bill type “{name.capitalize()}” renamed to “{new.capitalize()}”.")
    return _redirect("/bill-types")


@app.post("/bill-types/remove")
def bill_types_remove(request: Request, name: str = Form(""), db: Session = Depends(get_db)):
    user = _bill_types_manager(request, db)
    if not user:
        return _redirect("/login")
    rows = get_bill_type_rows()
    if not any(r["name"] == name for r in rows):
        return _redirect("/bill-types")
    if len(rows) <= 1:
        flash(request, "This is the only bill type left. Add another one before "
                       "deleting it — the list cannot be empty.", "error")
        return _redirect("/bill-types")
    count = db.query(Bill).filter(Bill.category == name).count()
    if count:
        flash(request, f"“{name.capitalize()}” is used by {count} bill{'' if count == 1 else 's'}, "
                       f"so it cannot be deleted. Rename it, or change those bills to "
                       f"another type first.", "error")
        return _redirect("/bill-types")
    set_bill_type_rows([r for r in rows if r["name"] != name])
    limits = get_category_limits()
    if limits.pop(name, None) is not None:
        set_category_limits(limits)
    flash(request, f"Bill type “{name.capitalize()}” deleted.")
    return _redirect("/bill-types")


@app.post("/employees/{user_id}/reset-password")
def reset_employee_password(
    user_id: int,
    request: Request,
    action: str = Form("reset"),
    db: Session = Depends(get_db),
):
    """Manager answers an employee's "Forgot password?" request.

    A reset is only possible while such a request is waiting — a manager cannot
    change an employee's password on their own. "reset" creates a temporary
    password (shown to the manager once; the employee must change it at next
    login); "dismiss" clears the request without touching the password."""
    user = get_current_user(request, db)
    if not user or user.role != "manager":
        return _redirect("/login")
    target = db.query(User).filter(User.id == user_id).first()
    if not target or target.role != "employee":
        return _redirect("/employees")
    if target.password_reset_requested_at is None:
        flash(request, f"{target.name} has not asked for a password reset. A password can "
                       f"only be reset after the employee uses “Forgot password?” "
                       f"on the login page.", "error")
        return _redirect("/employees")
    target.password_reset_requested_at = None
    if action == "dismiss":
        db.commit()
        flash(request, f"Password reset request from {target.name} dismissed — "
                       f"their password was not changed.")
        return _redirect("/employees")
    temp = secrets.token_urlsafe(9)
    target.password_hash = hash_password(temp)
    target.must_change_password = True
    db.commit()
    flash(request, f"Temporary password for {target.name} ({target.user_code}): {temp} "
                   f"— give it to them now; it is shown only this once. "
                   f"They must choose a new password when they log in.")
    return _redirect("/employees")


@app.post("/settings/employee-code")
def update_employee_code(
    request: Request,
    employee_code: str = Form(...),
    db: Session = Depends(get_db),
):
    """Manager sets the secret code new employees must enter to sign up."""
    user = get_current_user(request, db)
    if not user or user.role != "manager":
        return _redirect("/login")
    code = employee_code.strip()
    if len(code) < 4:
        request.session["emp_code_msg"] = "Employee code must be at least 4 characters."
    else:
        set_setting(EMPLOYEE_SECRET_KEY, code)
        request.session["emp_code_msg"] = "Employee sign-up code updated."
    return _redirect("/profile")


@app.get("/employees", response_class=HTMLResponse)
def employees_page(request: Request, db: Session = Depends(get_db)):
    """Manager's page for managing employee accounts (activate / deactivate,
    reactivation requests, password resets). The dashboard only shows how many
    employees there are and their names."""
    user = get_current_user(request, db)
    if not user or user.role != "manager":
        return _redirect("/login")
    if user.must_change_password:
        return _redirect("/profile")
    employees = (db.query(User).filter(User.role == "employee")
                 .order_by(User.user_code).all())
    # employees waiting on a request go to the top of the list
    employees.sort(key=lambda e: e.reactivation_requested_at is None
                   and e.password_reset_requested_at is None)
    return render(request, "employees.html", {
        "user": user,
        "employees": employees,
        "active_count": sum(1 for e in employees if e.is_active),
        "flash": pop_flash(request),
    })


@app.post("/employees/{user_id}/status")
def set_employee_status(
    user_id: int,
    request: Request,
    action: str = Form(...),
    reason: str = Form(""),
    db: Session = Depends(get_db),
):
    """Manager activates / deactivates an employee account. A deactivated
    employee cannot log in (and is logged out), but their bills are kept.
    Declining a reactivation request requires a reason, shown to the employee."""
    user = get_current_user(request, db)
    if not user or user.role != "manager":
        return _redirect("/login")
    target = db.query(User).filter(User.id == user_id).first()
    # only employee accounts can be switched — never a manager (or yourself)
    # "decline" keeps the account inactive and just clears the waiting request.
    if target and target.role == "employee" and action in ("activate", "deactivate", "decline"):
        if action == "decline":
            why = reason.strip()[:500]
            # a decline needs a waiting request and a reason — otherwise ignore
            if not why or target.reactivation_requested_at is None:
                return _redirect("/employees")
            target.reactivation_decline_reason = why
        else:
            target.is_active = action == "activate"
            target.reactivation_decline_reason = None
        target.reactivation_requested_at = None
        target.reactivation_note = None
        db.commit()
    return _redirect("/employees")


def _kpis(bills: list[Bill]) -> dict:
    approved = [b for b in bills if b.status == "approved"]
    pending = [b for b in bills if b.status == "pending"]
    rejected = [b for b in bills if b.status == "rejected"]
    return {
        "total_bills": len(bills),
        "approved": len(approved),
        "pending": len(pending),
        "rejected": len(rejected),
        # approved spend uses the manager-approved value
        "approved_amount": round(sum(effective_amount(b) for b in approved), 2),
        "total_amount": round(sum(effective_amount(b) for b in bills if b.status != "rejected"), 2),
    }


# ---------------------------------------------------------------------------
# approve / reject (manager only)
# ---------------------------------------------------------------------------
@app.post("/bills/{bill_id}/decide")
def decide_bill(
    bill_id: int,
    request: Request,
    decision: str = Form(...),
    note: str = Form(""),
    db: Session = Depends(get_db),
):
    user = get_current_user(request, db)
    if not user or user.role != "manager":
        return _redirect("/login")
    bill = db.query(Bill).filter(Bill.id == bill_id).first()
    if bill and bill.uploader_id == user.id and _other_manager_exists(db, user):
        # nobody signs off their own expenses — unless they are the only
        # manager, when there is nobody else who could decide it
        flash(request, f"{bill.bill_code} is your own bill — another manager must "
                       f"approve or reject it.", "error")
        return _redirect("/dashboard")
    if bill and decision in ("approved", "rejected"):
        bill.status = decision
        bill.decided_by = user.id
        bill.decided_at = utcnow()
        bill.decision_note = note.strip() or None
        # default the approved value to the bill total if the manager didn't set one
        if decision == "approved" and bill.approved_amount is None:
            bill.approved_amount = bill.amount or 0.0
        if decision == "approved":
            notify(db, bill.uploader_id,
                   f"{bill.bill_code} was approved by {user.name} for "
                   f"{currency_symbol(bill.currency)}{bill.approved_amount:.2f}.")
        else:
            notify(db, bill.uploader_id,
                   f"{bill.bill_code} was rejected by {user.name}"
                   + (f": {bill.decision_note}" if bill.decision_note else ".")
                   + " You can correct it and it will be reviewed again.")
        db.commit()
    return _redirect("/dashboard")


def _to_amount(s: str):
    s = re.sub(r"[^0-9.]", "", s or "")
    if not s or s == ".":
        return None
    try:
        return float(s)
    except ValueError:
        return None


@app.post("/bills/{bill_id}/edit")
def edit_bill(
    bill_id: int,
    request: Request,
    vendor: str = Form(""),
    food_share_count: str = Form(""),
    bill_date: str = Form(""),
    order_id: str = Form(""),
    amount: str = Form(""),
    approved_amount: str = Form(""),
    category: str = Form(""),
    db: Session = Depends(get_db),
):
    """Edit a bill. Employees may edit only Vendor / Shared-by / Date on their
    own non-approved bills. Managers may edit ALL fields on any bill, including
    the approved value (which can differ from the bill's total price)."""
    user = get_current_user(request, db)
    if not user:
        return _redirect("/login")
    bill = db.query(Bill).filter(Bill.id == bill_id).first()
    if not bill:
        return _redirect("/dashboard")
    if user.role != "manager" and bill.uploader_id != user.id:
        return _redirect("/dashboard")
    if user.role != "manager" and bill.status == "approved":
        return _redirect("/dashboard")

    # fields everyone (with access) can edit
    bill.vendor = vendor.strip() or None
    fsc = food_share_count.strip()
    # never empty or 0: a bill is always for at least one person
    bill.food_share_count = max(1, min(int(fsc), 9999)) if fsc.isdigit() else 1
    if bill_date.strip():
        bill.bill_date = normalize_date(bill_date) or bill_date.strip()

    # manager-only fields
    if user.role == "manager":
        bill.order_id = order_id.strip() or None
        bill.invoice_number = bill.order_id
        if category.strip() in bill_types():
            bill.category = category.strip()
        amt = _to_amount(amount)
        if amt is not None:
            bill.amount = amt
        # approved value: blank -> defaults to the (possibly new) total price
        appr = _to_amount(approved_amount)
        bill.approved_amount = appr if appr is not None else bill.amount

    # The uploader (employee OR manager) updating their own REJECTED bill
    # automatically re-applies it for approval.
    if bill.uploader_id == user.id and bill.status == "rejected":
        _send_back_for_review(db, bill, user)

    db.commit()
    return _redirect("/dashboard")


def _other_manager_exists(db: Session, user: "User") -> bool:
    """True if there is another ACTIVE manager besides this one. A manager's
    own bill must be decided by someone else whenever that is possible; a sole
    manager may decide their own (shown as "own bill" in the list)."""
    return db.query(User.id).filter(User.role == "manager", User.is_active.is_(True),
                                    User.id != user.id).first() is not None


def _send_back_for_review(db: Session, bill: Bill, by: "User") -> None:
    """Put a rejected bill back into the review queue and tell the managers
    who can decide it (never the uploader — nobody decides their own bill)."""
    bill.status = "pending"
    bill.decided_by = None
    bill.decided_at = None
    bill.decision_note = None
    managers = db.query(User.id).filter(User.role == "manager", User.is_active.is_(True)).all()
    for (mid,) in managers:
        if mid not in (by.id, bill.uploader_id):
            notify(db, mid, f"{bill.bill_code} was re-applied by {by.name} "
                            f"and is waiting for review again.")


@app.post("/bills/{bill_id}/reapply")
def reapply_bill(bill_id: int, request: Request, db: Session = Depends(get_db)):
    """After a rejection, the employee (owner) fixes the bill and re-applies for
    approval — it goes back to 'pending' and into the manager's review queue."""
    user = get_current_user(request, db)
    if not user:
        return _redirect("/login")
    bill = db.query(Bill).filter(Bill.id == bill_id).first()
    if not bill:
        return _redirect("/dashboard")
    can = user.role == "manager" or bill.uploader_id == user.id
    if can and bill.status == "rejected":
        _send_back_for_review(db, bill, user)
        db.commit()
        flash(request, f"{bill.bill_code} was sent back for review. "
                       + ("Another manager must approve or reject it."
                          if bill.uploader_id == user.id and user.role == "manager"
                          and _other_manager_exists(db, user)
                          else "It is waiting for approval again."))
    return _redirect("/dashboard")


@app.post("/bills/{bill_id}/delete")
def delete_bill(bill_id: int, request: Request, db: Session = Depends(get_db)):
    """Manager removes a bill entirely (record + its uploaded file)."""
    user = get_current_user(request, db)
    if not user or user.role != "manager":
        return _redirect("/login")
    bill = db.query(Bill).filter(Bill.id == bill_id).first()
    if bill:
        # remove the stored file too, so the slate is fully clean
        try:
            (config.UPLOAD_DIR / bill.file_path).unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass
        if bill.uploader_id != user.id:
            notify(db, bill.uploader_id, f"{bill.bill_code} was removed by {user.name}.")
        db.delete(bill)
        db.commit()
    return _redirect("/dashboard")


# ---------------------------------------------------------------------------
# chart data — weekly / monthly / yearly in one endpoint
# ---------------------------------------------------------------------------
@app.get("/api/summary")
def summary(request: Request, period: str = "monthly", db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    query = db.query(Bill).options(joinedload(Bill.uploader), defer(Bill.raw_text))
    if user.role != "manager":
        query = query.filter(Bill.uploader_id == user.id)
    bills = [b for b in query.all() if b.status != "rejected"]

    labels, totals, details = _bucket_by_period(bills, period)

    by_category: dict[str, float] = defaultdict(float)
    for b in bills:
        by_category[b.category or "other"] += effective_amount(b)

    payload = {
        "period": period,
        "labels": labels,
        "totals": totals,
        "details": details,  # per-bar list of bills (for hover tooltips)
        "by_category": {k: round(v, 2) for k, v in by_category.items()},
    }

    if user.role == "manager":
        # One row per person (keyed by user id, so two people with the same
        # name are never merged), biggest spender first.
        people: dict[int, dict] = {}
        for b in bills:
            row = people.setdefault(b.uploader_id, {
                "name": b.uploader.name, "code": b.uploader.user_code,
                "total": 0.0, "bills": []})
            row["total"] += effective_amount(b)
            row["bills"].append(_bill_brief(b))
        for row in people.values():
            row["total"] = round(row["total"], 2)
        payload["by_employee"] = sorted(people.values(), key=lambda r: -r["total"])

    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


def _bill_brief(b: Bill) -> dict:
    """Compact bill info shown in chart hover tooltips."""
    return {
        "code": b.bill_code,
        "order_id": b.order_id or "—",
        "amount": round(effective_amount(b), 2),
        "category": b.category or "other",
    }


# date formats bills commonly use (day-first, India-style, preferred)
_DATE_FORMATS = [
    "%d-%b-%Y", "%d-%B-%Y", "%d-%b-%y",   # canonical dd-mmm-yyyy (e.g. 18-Jun-2026)
    "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y",
    "%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d",
    "%d/%m/%y", "%d-%m-%y",
    "%d %b %Y", "%d %B %Y", "%d %b %y",
]

# The one format we store & display everywhere.
DATE_DISPLAY_FORMAT = "%d-%b-%Y"  # -> 18-Jun-2026


def _parse_date_str(s: str | None) -> dt.datetime | None:
    s = (s or "").strip()
    for fmt in _DATE_FORMATS:
        try:
            return dt.datetime.strptime(s, fmt)
        except (ValueError, TypeError):
            continue
    return None


def normalize_date(s: str | None) -> str | None:
    """Convert any recognised date string to canonical dd-mmm-yyyy."""
    d = _parse_date_str(s)
    return d.strftime(DATE_DISPLAY_FORMAT) if d else None


def _bill_datetime(bill: Bill) -> dt.datetime:
    """The date to chart a bill against: the date stored on the bill if it
    parses, otherwise the upload/submission time."""
    return _parse_date_str(bill.bill_date) or bill.created_at or utcnow()


def _bucket_by_period(bills: list[Bill], period: str):
    """Group bill amounts into weekly / monthly / yearly buckets (chronological),
    using each bill's date (with submission date as fallback).

    The bucket KEY groups bills; the LABEL is what shows on the chart. For the
    weekly view we group by week but label the bar with the bill's actual date
    (e.g. "11 Jun"), not the Monday week-start, which is less confusing.
    """
    def group_key(d: dt.datetime) -> str:
        if period == "weekly":
            monday = d - dt.timedelta(days=d.weekday())
            return monday.strftime("%Y-%m-%d")     # sortable, unique per week
        if period == "yearly":
            return str(d.year)
        return d.strftime("%Y-%m")                  # sortable, unique per month

    def label_for(d: dt.datetime) -> str:
        if period == "weekly":
            return d.strftime("%d %b")              # the actual bill date
        if period == "yearly":
            return str(d.year)
        return d.strftime("%b %Y")                  # e.g. "Jun 2026"

    buckets: "OrderedDict[str, float]" = OrderedDict()
    details: "OrderedDict[str, list]" = OrderedDict()
    labels: "OrderedDict[str, str]" = OrderedDict()

    for b in sorted(bills, key=_bill_datetime):
        d = _bill_datetime(b)
        k = group_key(d)
        buckets[k] = buckets.get(k, 0.0) + effective_amount(b)
        details.setdefault(k, []).append(_bill_brief(b))
        labels.setdefault(k, label_for(d))         # earliest bill's date in the bucket

    return (
        list(labels.values()),
        [round(v, 2) for v in buckets.values()],
        list(details.values()),
    )
