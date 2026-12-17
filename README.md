# 📒 Billbook

A company **expense / bill management** app. Employees upload a photo or PDF of a
bill with a short description; a **local AI vision model** (no third-party API)
reads it, extracts the details, and stores them in a database. Managers review,
approve or reject bills and see spend charts (weekly / monthly / yearly) by
employee and category.

## What it does

- **Login / Sign up / Logout** with two roles: **manager** and **employee**.
- **Two IDs per user**: an internal database id (`#1`) and a public user code
  (`MGR-0001`, `EMP-0001`) — shown on the Profile page.
- **Simple upload bar** (like the screenshot): a `+` button to attach a
  photo/PDF, a description box, and a submit button. Nothing else.
- **Local AI model scans the bill** (photo or PDF) and pulls out, in priority order:
  **Order ID**, **order price**, and **bill type** (food / flight / hotel / bus /
  petrol / product / other), plus vendor and date.
  - Digital PDFs are read directly with **PyMuPDF**; photos and scanned PDFs are
    read with **RapidOCR**, an on-device OCR model (ONNX, no torch, no API).
  - Photos taken sideways are turned upright, a label and the amount on the
    same row are read together, and the **₹ icon** in front of amounts is
    recognised by its shape in the picture, so it is never read as an extra
    digit. When a picture is too blurry to check, the review page says so.
  - Everything runs **fully on your machine** — no API key, nothing leaves your computer.
  - If the OCR lib isn't installed yet, a built-in heuristic fallback keeps the
    app working end-to-end.
- **Description signals** parsed for the two top-priority approval inputs:
  *how many users the food is shared with* and *why* the food was bought.
- **No duplicate bills** — enforced two ways at the database level:
  1. exact same file (SHA-256 of the bytes), and
  2. same bill content (vendor + amount + date + invoice fingerprint).
  A bill therefore cannot be submitted twice, even by two different employees.
- **Check before saving** — after the scan, the employee sees the details
  that were read (order ID, price, currency, type, date, vendor) next to the
  bill and corrects anything wrong; only then is the bill saved. If the price
  entered differs from what the scan read, the manager sees "scan read …".
- **Search, filters and CSV export** on both dashboards (text, status, type,
  employee, date range). **Export CSV** is its own page in the top menu:
  choose filters, preview exactly what the file will contain, then download.
- **Monthly spend limits** per bill type (manager's Profile page). The manager
  is warned before approving a bill that takes an employee over the limit.
- **Updates** — employees are told when a bill is approved, rejected or
  removed; managers are told when a new bill is waiting. They appear under the
  bell icon at the top right of every page.
- **Password reset** — the employee clicks *Forgot password?* on the login
  page; only then can a manager reset that employee's password from the
  Employees list (a temporary password is shown once) or dismiss the request. A manager who forgets
  their own runs `python reset_password.py their@email`.
- **No self-approval** — a manager's own bill must be decided by another
  manager. Only when there is a single active manager may they decide their
  own bill; it is then marked "(own bill)".
- **Dashboards**
  - *Manager*: every bill to review, Approve/Reject buttons, how many
    employees there are (with their names), and charts — company spend over time, spend by employee, by category.
  - *Employee*: only their own spend, with approved / unapproved counts.
- **Charts** are drawn with a tiny built-in canvas renderer — no chart CDN, so
  it works offline too.

## Tech

- **Backend:** FastAPI (+ Jinja2 server-rendered pages)
- **Database:** PostgreSQL (your local `billstore`, created in pgAdmin) via SQLAlchemy + psycopg 3
- **AI:** RapidOCR (ONNX, no torch) for photos/scanned PDFs, PyMuPDF for digital PDFs — all local

## Setup

```bash
cd d:\python\Billbook
python -m venv .venv
.venv\Scripts\activate            # Windows PowerShell
pip install -r requirements.txt
```

> If RapidOCR isn't installed the app still runs using the heuristic fallback,
> but photos and scanned PDFs can't be read until it is.

### Database (PostgreSQL)

1. In **pgAdmin**, make sure the database **`billstore`** exists (you already created it).
2. Copy `.env.example` to `.env` and put your Postgres password in it:

   ```
   DB_USER=postgres
   DB_PASSWORD=your_real_postgres_password
   DB_NAME=billstore
   ```

   The app reads these automatically. The tables (`users`, `bills`) are created
   for you on first run — no SQL to write by hand.

Create demo accounts (optional):

```bash
python seed.py
```

## Run

```bash
uvicorn main:app --reload
```

Open <http://127.0.0.1:8000>.

Demo logins (after `python seed.py`):

| Role     | Email                  | Password    |
|----------|------------------------|-------------|
| manager  | manager@billbook.local | manager123  |
| employee | riya@billbook.local    | employee123 |
| employee | karan@billbook.local   | employee123 |

## Security

- **Login cookie key:** set `SECRET_KEY` in `.env`. If you don't, a random key
  is generated once and kept in the local file `.secret_key`.
- **Sign-up codes:** on a new database, random manager/employee codes are
  created and printed in the console on first start. The manager code can only
  be changed in the database; the employee code on the manager's Profile page.
- **Uploaded bills are private:** only a manager or the uploading employee can
  open a bill file.
- Passwords need 8+ characters; 5 wrong passwords lock that login for 15 minutes.
- Form posts coming from other websites are refused (CSRF protection).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a throw-away SQLite database and a temporary uploads folder, so
they never touch your real data.

## Project layout

```
config.py          settings, categories, model name, approval keywords
database.py        SQLAlchemy engine/session
models.py          User + Bill tables (dual IDs, dedup hashes)
ai_extractor.py    the local AI model layer + description parser + dedup
auth.py            password hashing, sessions, role guards, id generation
main.py            FastAPI app: routes, upload+AI+dedup, dashboards, chart API
templates/         login, signup, upload, upload_review, dashboards, profile
reset_password.py  reset a forgotten password from this computer
tests/             pytest tests (parsers, security rules, full bill workflow)
static/            style.css, charts.js (dependency-free charts)
```

## Notes / next steps

- Vendor/date/order-ID extraction is best-effort pattern matching on the OCR
  text (`ai_extractor.py`); `tests/test_extractor.py` pins the known cases.
- The food-sharing count/reason parser uses simple patterns in `config.py` —
  tune `FOOD_SHARE_COUNT_PATTERNS` and `CATEGORY_KEYWORDS` to your wording.
