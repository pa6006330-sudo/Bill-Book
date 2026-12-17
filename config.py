# Copyright (c) 2026 arth-patel
# Licensed under the MIT License. See the LICENSE file in the project root.
# This notice must be kept in all copies of this file.
"""Central configuration for the Billbook app.

Everything that you might want to tweak (paths, security limits,
expense categories, the approval-priority keywords) lives here so you don't
have to hunt through the codebase.
"""
import os
from pathlib import Path
from urllib.parse import quote_plus

# Load a local .env file if present (so you can keep your DB password out of
# the code). Optional — if python-dotenv isn't installed we just skip it.
try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # noqa: BLE001
    pass

# --- Paths -------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
# (UPLOAD_DIR can be pointed elsewhere with an environment variable; the tests
# use that to keep their files out of the real uploads folder.)
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR") or BASE_DIR / "uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# --- Database (PostgreSQL, e.g. created in pgAdmin) --------------------------
# Your local Postgres database is "billstore". Connection settings can be
# overridden with environment variables so you never hard-code a password.
#
#   set DB_PASSWORD=your_postgres_password   (Windows: setx, or set for session)
#
# Or override the whole thing at once with DATABASE_URL.
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "billstore")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")

# URL-encode user/password so special characters (@ : / etc.) in the password
# don't break the connection string.
_user = quote_plus(DB_USER)
_pw = quote_plus(DB_PASSWORD)
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"postgresql+psycopg://{_user}:{_pw}@{DB_HOST}:{DB_PORT}/{DB_NAME}",
)

# --- Security ----------------------------------------------------------------
# Signs the login session cookie. Anyone who knows this value can forge a
# login, so it is never written in the code: it comes from SECRET_KEY in .env,
# or — if that isn't set — from a random key generated once and kept in the
# local file ".secret_key" (ignored by git).
def _load_secret_key() -> str:
    key = os.getenv("SECRET_KEY", "").strip()
    if key:
        return key
    key_file = BASE_DIR / ".secret_key"
    if key_file.exists():
        key = key_file.read_text(encoding="utf-8").strip()
        if key:
            return key
    import secrets

    key = secrets.token_urlsafe(48)
    key_file.write_text(key, encoding="utf-8")
    return key


SECRET_KEY = _load_secret_key()

BILLS_PER_PAGE = 5    # rows per page in the dashboard bills table

MIN_PASSWORD_LENGTH = 8
# Login throttle: after this many wrong passwords for one email from one
# address, further attempts are refused until the window has passed.
LOGIN_MAX_FAILURES = 5
LOGIN_LOCK_MINUTES = 15

# --- Uploads -----------------------------------------------------------------
ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
MAX_UPLOAD_MB = 25

# --- Local OCR model (no third-party API) ------------------------------------
# Photos and scanned PDFs are read with RapidOCR (ONNX, runs fully on this
# machine); digital PDFs are read directly with PyMuPDF. See ai_extractor.py.
AI_ENABLED = True  # set False to always use the heuristic fallback extractor
MAX_OCR_PAGES = 5  # a scanned PDF is OCR'd up to this many pages

# --- Currency ----------------------------------------------------------------
# The app reports everything in INR. Bills scanned in another currency are
# converted using these FIXED local rates (no third-party API). Edit these to
# match the rate you want to use; INR is always 1.
BASE_CURRENCY = "INR"
CURRENCY_RATES_TO_INR = {
    "INR": 1.0,
    "USD": 83.0,
    "EUR": 90.0,
    "GBP": 105.0,
}
CURRENCY_SYMBOLS = {
    "INR": "₹",
    "USD": "$",
    "EUR": "€",
    "GBP": "£",
}

# --- Business rules ----------------------------------------------------------
# The expense categories your employees can spend against.
EXPENSE_CATEGORIES = [
    "petrol",
    "food",
    "hotel",
    "flight",
    "bus",
    "product",
    "other",
]

# Keywords used to auto-classify a bill into a category from its text.
CATEGORY_KEYWORDS = {
    "petrol": ["petrol", "fuel", "diesel", "gas station", "hp", "indian oil", "bharat petroleum"],
    "food": ["food", "restaurant", "cafe", "hotel restaurant", "meal", "dine", "swiggy", "zomato", "canteen"],
    "hotel": ["hotel", "stay", "room", "lodge", "accommodation", "check-in", "check out"],
    "flight": ["flight", "air", "airways", "airlines", "indigo", "spicejet", "boarding"],
    "bus": ["bus", "redbus", "volvo", "roadways", "travels"],
    "product": ["product", "purchase", "buy", "store", "mart", "electronics", "stationery"],
}

# How many people the food is shared with — pulled from the description box.
# Words that mean "people" (kept broad so it's easy to write naturally).
_PEOPLE_WORDS = (
    r"users?|people|peoples?|ppl|persons?|employees?|members?|staff|"
    r"colleagues?|co-?workers?|guests?|friends?|team\s*mates?|team\s*members?|"
    r"attendees?|participants?|heads?|pax|individuals?|workers?|customers?|"
    r"clients?|visitors?|interns?|trainees?|developers?|engineers?|testers?|"
    r"designers?|managers?|candidates?|students?|vendors?|partners?|guys|folks|"
    r"adults?|kids|children|family\s*members?|officers?|delegates?|drivers?|"
    r"juniors?|seniors?|freshers?|leads?|executives?|consultants?|directors?"
)
FOOD_SHARE_COUNT_PATTERNS = [
    rf"(\d+)\s*(?:{_PEOPLE_WORDS})",                       # "5 employees", "6 members"
    rf"(?:{_PEOPLE_WORDS})\s*(?:[:=\-]|are|is|were|was)?\s*(\d+)",  # "members: 5"
    r"(?:for|shared\s*by|shared\s*with|shared\s*among|sharing(?:\s*for)?|"
    r"served|serving|serve|feeds?|feeding|among|between)\s*(\d+)",  # "for 5", "shared by 5"
    r"(\d+)\s*of\s*us",                                    # "5 of us"
    r"(?:team|group)\s*of\s*(\d+)",                        # "team of 8"
]
