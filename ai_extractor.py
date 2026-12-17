# Copyright (c) 2026 arth-patel
# Licensed under the MIT License. See the LICENSE file in the project root.
# This notice must be kept in all copies of this file.
"""Your own local AI model layer — NO third-party API.

Pipeline
--------
1. Turn the uploaded bill into text:
   * Digital **PDF**  -> read the embedded text directly (PyMuPDF / fitz).
   * **Photo** or scanned PDF -> run **RapidOCR**, a local OCR model
     (onnxruntime, no torch, no API). Everything runs on your machine.
2. Mine that text for the fields you care about, in priority order:
   * **Order ID**  (order no / invoice no / receipt no / booking id / PNR …)
   * **Order price** (grand total / amount payable / total …)
   * **Bill type**  (food / flight / hotel / bus / petrol / product / other)
   * plus vendor, date, and the food-sharing signals from the description box.
3. Build a de-dup fingerprint so the same bill can't be stored twice.

Everything is wrapped here, so swapping in a different local model later only
touches this file.
"""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from typing import Optional

from PIL import Image, ImageOps

import config

# --- optional local engines (imported lazily / guarded) ---------------------
try:
    import fitz  # PyMuPDF — read & render PDFs

    _FITZ_OK = True
except Exception:  # noqa: BLE001
    _FITZ_OK = False

try:
    import numpy as np

    _NP_OK = True
except Exception:  # noqa: BLE001
    _NP_OK = False


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class ExtractionResult:
    order_id: Optional[str] = None
    id_source: str = "none"          # bill | description | none
    amount: float = 0.0
    price_source: str = "none"       # bill | description | none
    currency: str = "INR"
    category: str = "other"          # the bill type
    vendor: Optional[str] = None
    bill_date: Optional[str] = None
    invoice_number: Optional[str] = None
    raw_text: str = ""
    food_share_count: Optional[int] = None
    food_reason: Optional[str] = None
    engine: str = "heuristic"
    # True when the bill prints the ₹ icon before its amounts but the picture is
    # too unclear to check each one: an icon may have been read as an extra
    # first digit (₹528 -> 7528), so the person is asked to compare the price.
    # On a clear picture the icon is captured automatically and this stays False.
    rupee_icon: bool = False
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# OCR model (RapidOCR) — lazy singleton
# ---------------------------------------------------------------------------
class _OCR:
    _engine = None
    _tried = False

    @classmethod
    def get(cls):
        if cls._tried:
            return cls._engine
        cls._tried = True
        if not config.AI_ENABLED:
            return None
        try:
            from rapidocr_onnxruntime import RapidOCR

            cls._engine = RapidOCR()
        except Exception as exc:  # noqa: BLE001
            print(f"[ai_extractor] OCR model unavailable ({exc}); "
                  f"photos can't be read until RapidOCR is installed.")
            cls._engine = None
        return cls._engine

    @classmethod
    def _boxes(cls, image: Image.Image) -> list[dict]:
        """Run OCR and return each piece of text with its position."""
        out, _ = cls._engine(np.array(image.convert("RGB")))
        found = []
        for box, text, score in (out or []):
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            found.append({"x0": min(xs), "x1": max(xs), "y0": min(ys), "y1": max(ys),
                          "text": str(text), "score": float(score)})
        return found

    @staticmethod
    def _is_sideways(boxes: list[dict]) -> bool:
        """True when most text runs top-to-bottom, i.e. the photo was taken
        with the phone / paper turned on its side."""
        words = [b for b in boxes if len(b["text"]) >= 3]
        if len(words) < 3:
            return False
        tall = sum(1 for b in words if (b["y1"] - b["y0"]) > 1.5 * (b["x1"] - b["x0"]))
        return tall / len(words) > 0.6

    @staticmethod
    def _to_lines(boxes: list[dict]) -> list[str]:
        """Group the text into the rows a person would read: pieces at the same
        height become ONE line, left to right. This keeps a label and the
        amount at the far right of its row together ("Bill Total   528"), which
        is how app receipts (Swiggy, Zomato, …) and most invoices are laid out."""
        rows: list[list[dict]] = []
        for b in sorted(boxes, key=lambda b: (b["y0"] + b["y1"]) / 2):
            cy, h = (b["y0"] + b["y1"]) / 2, b["y1"] - b["y0"]
            if rows:
                row = rows[-1]
                row_cy = sum((c["y0"] + c["y1"]) / 2 for c in row) / len(row)
                row_h = sum(c["y1"] - c["y0"] for c in row) / len(row)
                if abs(cy - row_cy) <= 0.5 * max(row_h, h):
                    row.append(b)
                    continue
            rows.append([b])
        return [" ".join(c["text"] for c in sorted(row, key=lambda c: c["x0"])) for row in rows]

    @classmethod
    def read_image(cls, image: Image.Image) -> str:
        return cls.read_image_info(image)[0]

    @classmethod
    def read_image_info(cls, image: Image.Image) -> tuple[str, bool]:
        """Return (text, check_price). check_price is True when the bill prints
        rupee icons but the picture is too unclear to tell an icon from a digit,
        so the price should be compared with the bill by a person."""
        engine = cls.get()
        if engine is None or not _NP_OK:
            return "", False
        # phone photos carry their rotation as a tag — apply it first
        image = ImageOps.exif_transpose(image).convert("RGB")
        boxes = cls._boxes(image)
        if cls._is_sideways(boxes):
            # The picture is on its side. Turn it both ways and keep the one
            # the model reads best — reading an upright bill is far more accurate.
            def quality(found):
                return sum(b["score"] * len(b["text"]) for b in found)

            best = (quality(boxes), image, boxes)
            for angle in (90, 270):
                turned = image.rotate(angle, expand=True)
                found = cls._boxes(turned)
                if quality(found) > best[0]:
                    best = (quality(found), turned, found)
            _, image, boxes = best
        try:
            unclear = cls._capture_rupee_icons(image, boxes)
        except Exception as exc:  # noqa: BLE001  (never let this extra step break a scan)
            print(f"[ai_extractor] rupee-icon check skipped ({exc})")
            unclear = False
        text = fix_rupee_icon("\n".join(cls._to_lines(boxes)))
        # only worth a warning when this bill really has rupee icons
        return text, unclear and "₹" in text

    # ---- rupee icon (₹) capture ------------------------------------------
    # The OCR model has no ₹ character. It reads the icon as "R"/"#", skips it,
    # or — the dangerous case — reads it as an extra first digit (₹528 -> 7528).
    # So the icon is found in the PICTURE instead: every amount is cut into its
    # separate characters, and the first character is compared with ₹ icons
    # already identified on the same bill (same font, same size).
    _AMOUNT_BOX = re.compile(r"[R#₹₨]?\s?[0-9O][0-9O.,]*")
    _ICON_MATCH = 0.55        # shape similarity needed to call a character "the ₹ icon"

    @staticmethod
    def _otsu(gray) -> float:
        """Brightness that best separates ink from paper."""
        hist, _ = np.histogram(gray, bins=256, range=(0, 256))
        total, sum_all = gray.size, float((hist * np.arange(256)).sum())
        w_dark = sum_dark = best = 0.0
        threshold = 127
        for t in range(256):
            w_dark += hist[t]
            if w_dark == 0:
                continue
            w_light = total - w_dark
            if w_light == 0:
                break
            sum_dark += t * hist[t]
            between = w_dark * w_light * (sum_dark / w_dark - (sum_all - sum_dark) / w_light) ** 2
            if between > best:
                best, threshold = between, t
        return threshold

    @classmethod
    def _characters(cls, gray, b: dict):
        """Cut one text box into its full-height characters (dots, commas and
        dashes are ignored). Returns None when the characters run into each
        other — a blurry picture — and cannot be separated reliably."""
        pad = 2
        area = gray[max(0, int(b["y0"]) - pad): int(b["y1"]) + pad,
                    max(0, int(b["x0"]) - pad): int(b["x1"]) + pad]
        if area.size == 0:
            return None
        ink = area <= cls._otsu(area)
        if ink.mean() > 0.5:                      # light text on a dark background
            ink = ~ink
        rows = np.where(ink.any(axis=1))[0]
        if len(rows) == 0:
            return None
        ink = ink[rows[0]: rows[-1] + 1]
        height = ink.shape[0]
        chars, start = [], None
        for x, filled in enumerate(list(ink.any(axis=0)) + [False]):
            if filled and start is None:
                start = x
            elif not filled and start is not None:
                piece = ink[:, start:x]
                used = np.where(piece.any(axis=1))[0]
                if (used[-1] - used[0] + 1) / height > 0.55:       # a full-height character
                    if (x - start) > 0.95 * height:                # too wide: merged characters
                        return None
                    chars.append(piece[used[0]: used[-1] + 1])
                start = None
        return chars or None

    @staticmethod
    def _shape(char):
        """A character as a small normalised picture, for comparing shapes."""
        small = Image.fromarray((char * 255).astype("uint8")).resize((16, 24), Image.BILINEAR)
        v = np.asarray(small, dtype=float).ravel()
        v -= v.mean()
        norm = float(np.linalg.norm(v))
        return v / norm if norm else v

    @classmethod
    def _capture_rupee_icons(cls, image: Image.Image, boxes: list[dict]) -> bool:
        """Find the ₹ icon in front of amounts and rewrite those amounts so the
        icon is "₹" and never a digit. Changes boxes[i]["text"] in place.
        Returns True when some amount was too unclear to check (if the bill
        has icons, the caller then asks the person to compare the price)."""
        gray = np.asarray(image.convert("L"), dtype=float)
        icons, same_count, unclear = [], [], False
        for b in boxes:
            text = b["text"].strip()
            if len(text) > 12 or not cls._AMOUNT_BOX.fullmatch(text):
                continue
            chars = cls._characters(gray, b)
            if chars is None:
                unclear = True
                continue
            digits = len(re.findall(r"[0-9O]", text))
            lettered = text[0] in "R#₹₨"
            if len(chars) == digits + 1:
                # one more character in the picture than digits read: that
                # extra first character is the icon
                icons.append(cls._shape(chars[0]))
                b["text"] = "₹" + (text[1:].lstrip() if lettered else text)
            elif len(chars) == digits and not lettered and digits >= 2:
                same_count.append((b, text, chars))      # maybe icon read as a digit
            else:
                unclear = unclear or lettered
        if icons:
            for b, text, chars in same_count:
                first = cls._shape(chars[0])
                if max(float(first @ icon) for icon in icons) >= cls._ICON_MATCH:
                    # the first "digit" is really the icon: drop it
                    b["text"] = "₹" + text[1:]
        return unclear


# The OCR model does not know the rupee icon (₹) that many bills and app
# receipts print right before each amount. It usually reads it as "R" or "#"
# ("₹212.00" -> "R212.00", "₹17.98" -> "#17.98"). Put the real sign back, so the
# amount is read as a rupee amount and the letter is never taken as part of it.
# Only a short number (a price) qualifies — "#255207410180504" is an order
# number and is left alone.
_RUPEE_MISREAD = re.compile(
    r"(?<![A-Za-z0-9])(?:R|#|₨)\s?(?=[0-9O]{1,6}(?:[.,][0-9]{1,2})?(?![0-9A-Za-z]))")


def fix_rupee_icon(text: str) -> str:
    text = _RUPEE_MISREAD.sub("₹", text or "")
    # after the icon, a letter O can only be the digit 0 ("₹O.50" -> "₹0.50")
    return re.sub(r"₹[0-9O.,]+", lambda m: m.group(0).replace("O", "0"), text)


# ---------------------------------------------------------------------------
# File -> text
# ---------------------------------------------------------------------------
def extract_text(file_path: str) -> tuple[str, str]:
    """Return (text, engine_label) for a photo or PDF."""
    text, engine, _ = extract_text_info(file_path)
    return text, engine


def extract_text_info(file_path: str) -> tuple[str, str, bool]:
    """Return (text, engine_label, check_price) for a photo or PDF.
    check_price: the picture has rupee icons the scan could not verify."""
    lower = file_path.lower()

    if lower.endswith(".pdf"):
        text = ""
        if _FITZ_OK:
            try:
                doc = fitz.open(file_path)
                try:
                    text = "\n".join(page.get_text() for page in doc)
                    # A digital PDF holds its real text: nothing to guess.
                    if len(text.strip()) >= 20:
                        return text, "pdf-text", False
                    # Scanned PDF (little/no embedded text): OCR the pages.
                    parts, check = [], False
                    for page in list(doc)[: config.MAX_OCR_PAGES]:
                        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                        img = Image.open(io.BytesIO(pix.tobytes("png")))
                        page_text, page_check = _OCR.read_image_info(img)
                        parts.append(page_text)
                        check = check or page_check
                    ocr_text = "\n".join(parts).strip()
                    if ocr_text:
                        return ocr_text, "rapidocr(pdf-scan)", check
                finally:
                    doc.close()
            except Exception:  # noqa: BLE001
                pass
        return text, ("pdf-text" if text.strip() else "heuristic"), False

    # image
    try:
        img = Image.open(file_path)
    except Exception:  # noqa: BLE001
        return "", "heuristic", False
    ocr_text, check = _OCR.read_image_info(img)
    return ocr_text, ("rapidocr" if ocr_text.strip() else "heuristic"), check


# ---------------------------------------------------------------------------
# Field parsers
# ---------------------------------------------------------------------------
def _to_float(value) -> float:
    """Turn a printed number into a float, whichever way it is written:
    '1,234.50' (India/US), '1,23,456' (Indian grouping), '277,29' and
    '1.234,56' (European decimal comma). Returns 0.0 for things that are not
    a single number, such as a date like '12.06.2026'."""
    if value is None:
        return 0.0
    s = re.sub(r"[^0-9.,]", "", str(value)).strip(".,")
    if not s:
        return 0.0
    if "," in s and "." in s:
        # whichever separator comes last is the decimal point
        dec = "," if s.rfind(",") > s.rfind(".") else "."
        thou = "." if dec == "," else ","
        s = s.replace(thou, "").replace(dec, ".")
    elif "," in s:
        head, _, tail = s.rpartition(",")
        if len(tail) == 3:                       # 1,234 / 1,23,456 -> thousands
            s = s.replace(",", "")
        elif len(tail) <= 2 and "," not in head:  # 277,29 -> decimal comma
            s = f"{head}.{tail}"
        else:
            return 0.0
    elif s.count(".") > 1:
        parts = s.split(".")
        if all(len(p) == 3 for p in parts[1:]):  # 1.234.567 -> thousands
            s = "".join(parts)
        else:                                    # 12.06.2026 -> a date
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


# Confirmation / unique-ID labels, highest priority first. Covers shop orders,
# flight tickets (PNR / booking reference), bus tickets (ticket no / booking id),
# invoices, receipts, payments, shipping and other business documents.
_ORDER_LABELS = [
    # flight / travel confirmation ids (most specific first)
    "pnr no", "pnr number", "pnr", "booking reference", "booking ref",
    "booking id", "booking number", "booking no", "booking",
    "confirmation number", "confirmation code", "confirmation no", "confirmation",
    "ticket number", "ticket no", "ticket id", "ticket", "ticket pnr",
    "ticket(s) no",
    # hotel-stay confirmation ids
    "reservation number", "reservation no", "reservation id", "reservation",
    "folio no", "folio number", "folio", "gr no", "grc no",
    # shop / generic order ids ("order no" also covers sales / purchase order no)
    "order id", "order no", "order number", "order #", "order",
    "po no", "po number", "so no", "so number",
    "invoice id", "invoice no", "invoice number", "invoice #", "invoice",
    "bill id", "bill no", "bill number", "bill #",
    "receipt id", "receipt no", "receipt number", "receipt #",
    # payments
    "upi transaction id", "upi ref no", "upi ref", "utr no", "utr number", "utr",
    "transaction id", "transaction no", "transaction number", "transaction ref",
    "txn id", "txn no", "txn ref",
    "payment id", "payment reference number", "payment reference no",
    "payment reference", "payment ref", "payment no",
    "bank reference number", "bank reference no", "bank ref no", "bank ref",
    "settlement id", "settlement no", "cheque number", "cheque no", "check number",
    # other business documents
    "voucher number", "voucher no", "voucher id",
    "document id", "document number", "document no", "doc no",
    "credit note number", "credit note no", "debit note number", "debit note no",
    "delivery challan number", "delivery challan no", "challan number", "challan no",
    "delivery note number", "delivery note no",
    "quotation number", "quotation no", "quote no",
    "estimate number", "estimate no",
    # travel details that are still unique to one trip
    "trip code", "trip id", "trip no", "journey id", "journey no",
    # shipping / returns
    "shipment id", "shipment no", "tracking number", "tracking no", "tracking id",
    "awb number", "awb no", "awb", "consignment no",
    "return id", "return no", "refund reference number", "refund reference no",
    "refund ref", "refund id",
    "reference id", "reference no", "reference number", "ref no", "ref",
    "serial number", "serial no", "irn",
]

# Last resort only: these identify the shop or the customer, not one bill, so
# they are used just when the bill shows no number of its own.
_PARTY_ID_LABELS = [
    "customer id", "customer no", "supplier id", "vendor id",
    "gstin", "gst no", "gst number", "gst in", "vat number", "vat no", "vat reg no",
]

# "… No.: 8969" where the scan garbled the word in front ("B NO.:8969" for
# "Bill No.: 8969"). Not when the word in front says it is some other number.
_BARE_NO = re.compile(r"(?<![a-z])no\s*[.:#\-]+\s*([a-z0-9][a-z0-9\-/]{2,})")
_NOT_A_BILL_NO = re.compile(
    r"token|seat|room|table|gst|fssai|fssat|phone|mob|contact|tel|shop|flat|house|"
    r"plot|vehicle|veh|pump|nozzle|pan|tin|cin|vat|hsn|sac|pin|a/c|account|card|"
    r"coach|flight|bus|train|gate|pax|lic|reg|cust|emp|staff|counter|terminal|"
    r"pos|lot|batch|item|sr|sl|s\.")


# Price labels, highest priority first.
_PRICE_LABELS = [
    "grand total", "bill total", "total bill", "amount payable", "total payable",
    "net payable", "total paid", "amount to pay", "to pay",
    "total fare", "net fare", "ticket fare", "fare amount",
    "total amount", "net amount", "order total", "bill amount",
    "amount paid", "total", "fare", "amount", "paid",
]

# What must NOT come right before a price label: a letter ("subtotal"), or the
# words "item"/"sub" — "Item Total" and "Sub Total" are parts of the bill, not
# the amount to pay.
_NOT_A_PART = r"(?<![a-z])(?<!item\s)(?<!items\s)(?<!sub\s)"
# Labels that can only mean the final amount of the bill.
_STRONG_TOTAL_LABELS = ["grand total", "bill total", "total bill", "amount payable",
                        "total payable", "net payable", "total paid", "amount to pay"]

_CURRENCY = r"(?:₹|rs\.?|inr|usd|\$|eur|€)?"
# A whole printed number, with any mix of , and . inside it; _to_float works
# out which one is the decimal point.
_NUM = r"([0-9](?:[0-9.,]*[0-9])?)"

# Words that, right after a price label, mean the number is NOT the bill total
# ("total savings 120", "total items: 3", "total tax 45").
_NOT_A_TOTAL = (
    r"(?!\s*(?:savings?|saved|discounts?|items?|qty|quantity|tax(?:es)?|gst|cgst|"
    r"sgst|igst|vat|points?|weight|distance|kms?|nights?|pax|guests?|rooms?|"
    r"pieces?|pcs|units?)(?![a-z]))"
)


def _label_regex(label: str) -> str:
    """Build a label pattern tolerant of OCR joining/splitting words, e.g.
    'order id' will also match 'orderid' or 'order  id'."""
    return r"\s*".join(re.escape(w) for w in label.split())


# The word that follows an ID on the same line, when the scan drops the space
# between them: "ORDER #2552…504 | Thu, Dec 3" is read as "ORDER#2552…5041Thu,Dec3".
_GLUED_DATE = re.compile(
    r"(?:mon|tue|wed|thu|fri|sat|sun|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*$", re.I)
_GLUED_WORD = re.compile(
    r"(?:[A-Z][a-z]+|help|view|details?|delivered|reorder|date|paid|total|items?|on|at)$")


def _trim_glued(token: str) -> str:
    """Cut off a following word that the scan glued onto a number-only ID.
    The ID ends where the space was on the bill."""
    m = re.fullmatch(r"(\d{6,})([A-Za-z]+)(.*)", token)
    if not m:
        return token
    digits, tail, rest = m.groups()
    if _GLUED_DATE.match(tail):
        # "ID | date": the scan reads the "|" between them as a "1"
        return digits[:-1] if digits.endswith("1") and len(digits) > 6 else digits
    if tail[0] in "Il" and _GLUED_DATE.match(tail[1:]):
        return digits                    # … or as a capital I / small l
    if not rest and (_GLUED_WORD.match(tail) or _GLUED_WORD.match(tail.lower())):
        return digits
    return token                         # IDs that mix letters and digits stay whole


def _labelled_id(text: str, low: str, labels: list[str]) -> Optional[str]:
    for label in labels:
        # ("+" is how the scan sometimes reads the "#" in "ORDER #2552…")
        pattern = _label_regex(label) + r"([\s#:.\-+]*)([A-Za-z0-9][A-Za-z0-9\-/]{2,})"
        if len(label) <= 4:          # "ref", "utr", "irn": never inside a longer word
            pattern = r"(?<![a-z])" + pattern
        for m in re.finditer(pattern, low):
            token = m.group(2)
            # a word glued straight onto the label is just a longer word
            # ("Orderdelivered on…"), not an ID
            if not m.group(1) and token[0].isalpha():
                continue
            if any(ch.isdigit() for ch in token):
                # return the token using the original casing
                start = m.start(2)
                return _trim_glued(text[start:start + len(token)])
    return None


def parse_order_id(text: str) -> Optional[str]:
    """The number that identifies this one bill: order / bill / invoice /
    receipt no, PNR, booking or transaction id … (see _ORDER_LABELS)."""
    if not text:
        return None
    low = text.lower()
    found = _labelled_id(text, low, _ORDER_LABELS)
    if found:
        return found
    for m in _BARE_NO.finditer(low):
        before = low[max(0, m.start() - 14):m.start()].rsplit("\n", 1)[-1]
        if any(ch.isdigit() for ch in m.group(1)) and not _NOT_A_BILL_NO.search(before):
            return text[m.start(1):m.end(1)]
    return _labelled_id(text, low, _PARTY_ID_LABELS)


def parse_amount(text: str) -> float:
    if not text:
        return 0.0
    low = text.lower()
    for label in _PRICE_LABELS:
        # `(?<![a-z])` is a word-boundary so the label "total" does NOT match
        # inside "subtotal". Allow any separators (":-", "=", spaces) between the
        # label and the number, but stay on the same line.
        pattern = (_NOT_A_PART + _label_regex(label) + _NOT_A_TOTAL
                   + r"[^0-9\n]{0,20}" + _CURRENCY + r"\s*" + _NUM)
        found = [v for v in (_to_float(x) for x in re.findall(pattern, low)) if v > 0]
        if found:
            # the largest value next to this label wins (grand total >= subtotal)
            return max(found)

    # --- the total's value is on the line BELOW its label ("Grand Total" / "714.00")
    lines = low.splitlines()
    for label in _STRONG_TOTAL_LABELS:
        label_only = re.compile(_NOT_A_PART + _label_regex(label) + r"[\s:=\-]*$")
        for i, line in enumerate(lines[:-1]):
            if label_only.search(line):
                m = re.fullmatch(r"\s*" + _CURRENCY + r"\s*" + _NUM + r"\s*(?:/-)?\s*", lines[i + 1])
                value = _to_float(m.group(1)) if m else 0.0
                if value > 0:
                    return value

    # --- the bill clearly prints a total, but its number could not be read
    #     (blurry photo). Guessing from the other numbers on the bill is how a
    #     wrong price gets saved, so report "not found" and let the person type it.
    for label in _STRONG_TOTAL_LABELS:
        if re.search(_NOT_A_PART + _label_regex(label) + r"(?![a-z])", low):
            return 0.0

    # --- fallbacks (label-based match failed, e.g. labels & amounts ended up in
    #     separate columns) -------------------------------------------------
    # A) prefer a number that is attached to a currency symbol/code — this is
    #    almost always a real price, and skips IDs/PNRs/booking refs that have
    #    no currency. (e.g. "€ 277.29" wins over booking ref "7361519273174")
    cur_attached = r"(?:₹|rs\.?|inr|usd|\$|eur|€|£|gbp)\s*" + _NUM
    cur = [_to_float(x) for x in re.findall(cur_attached, low)]
    if cur:
        return max(cur)

    # B) bare numbers, but drop long digit runs that are really IDs (a price
    #    almost never has 7+ digits) and numbers glued to letters.
    bare = re.findall(r"(?<![A-Za-z0-9.])" + _NUM + r"(?![A-Za-z0-9])", low)
    vals = []
    for x in bare:
        digits = x.replace(",", "").replace(".", "")
        if 0 < len(digits) <= 6:        # keep plausible prices, skip ID-length runs
            vals.append(_to_float(x))
    return max(vals) if vals else 0.0


_CURRENCY_MARKS = {
    "INR": r"₹|\brs\.?|\binr\b",
    "USD": r"\$|\busd\b",
    "EUR": r"€|\beur\b|\beuros?\b",
    "GBP": r"£|\bgbp\b",
}


def parse_currency(text: str) -> str:
    """Detect the bill's currency (defaults to INR).

    The currency written next to the amounts decides it: the one attached to
    the most numbers wins, so a stray '$' or the word 'euro' somewhere on an
    Indian bill no longer turns the whole bill into USD/EUR."""
    text = text or ""
    low = text.lower()
    counts: dict[str, int] = {}
    for cur, pat in _CURRENCY_MARKS.items():
        n = (len(re.findall(rf"(?:{pat})\s*[0-9]", low))
             + len(re.findall(rf"[0-9]\s*(?:{pat})(?![a-z])", low)))
        if n:
            counts[cur] = n
    if counts:
        return max(counts, key=lambda c: (counts[c], c == "INR"))
    # No currency attached to any number: Indian tax markers mean INR.
    if re.search(r"gstin|\bgst\b|rupee|₹|\binr\b", low):
        return "INR"
    if "€" in text or re.search(r"\beur\b|\beuros?\b", low):
        return "EUR"
    if "£" in text or re.search(r"\bgbp\b", low):
        return "GBP"
    if "$" in text or re.search(r"\busd\b", low):
        return "USD"
    return "INR"


def parse_price_from_description(description: str) -> float:
    """Read a price the user typed in the description box, e.g.
    'price 500', 'amount ₹1,200', 'fare 850', 'cost rs 300'.
    Requires a price word or a currency symbol so we don't mistake the
    food-share head-count for a price."""
    if not description:
        return 0.0
    low = description.lower()
    kw = r"(?:price|amount|cost|fare|total|paid|pay|fees?|charge[ds]?|spent|bill|rs|inr|rupees?)"
    matches = re.findall(kw + r"[^0-9\-]{0,12}" + _CURRENCY + r"\s*" + _NUM, low)
    if matches:
        return max(_to_float(x) for x in matches)
    cur = re.findall(r"(?:₹|rs\.?|inr|\$|€)\s*" + _NUM, low)
    if cur:
        return max(_to_float(x) for x in cur)
    return 0.0


_MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
           "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
_MON_ABBR = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
             "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_MON_RE = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"

# date labels, most specific first
_DATE_LABELS = [
    "date of invoice", "invoice date", "order date", "bill date",
    "date of order", "delivered on", "dated", "date",
]


def _numeric_date(text: str) -> Optional[str]:
    m = re.search(
        r"(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{4}|\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}"
        r"|\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2})",
        text,
    )
    return m.group(1) if m else None


def _month_name_date(text: str, default_year: int) -> Optional[str]:
    # day-first: "22 May", "22nd May 2026", "15 Aug 2026"
    m = re.search(rf"\b([0-3]?\d)(?!\d)(?:st|nd|rd|th)?[\s,]*({_MON_RE})[a-z]*\.?(?:[,\s]+(\d{{4}}))?",
                  text, re.I)
    if m:
        mon = _MONTHS[m.group(2).lower()[:3]]
        day = int(m.group(1))
        year = int(m.group(3)) if m.group(3) else default_year
        if 1 <= day <= 31:
            return f"{day:02d} {_MON_ABBR[mon]} {year}"
    # month-first: "May 22", "May22", "May 22, 2026"  -- (?!\d) stops the day
    # from swallowing part of a following year like "2026".
    m = re.search(rf"({_MON_RE})[a-z]*\.?\s*([0-3]?\d)(?!\d)(?:st|nd|rd|th)?(?:[,\s]+(\d{{4}}))?",
                  text, re.I)
    if m:
        mon = _MONTHS[m.group(1).lower()[:3]]
        day = int(m.group(2))
        year = int(m.group(3)) if m.group(3) else default_year
        if 1 <= day <= 31:
            return f"{day:02d} {_MON_ABBR[mon]} {year}"
    return None


def parse_date(text: str, default_year: Optional[int] = None) -> Optional[str]:
    """Find the bill's date. Prefers a date right after a date label
    (e.g. 'Date of Invoice: 11-06-2026', 'delivered on May 22'), then falls
    back to any numeric or month-name date in the text."""
    if not text:
        return None
    if default_year is None:
        import datetime as _dt
        default_year = _dt.date.today().year

    # 1) labelled date (space-insensitive, to survive OCR squashing words)
    for lab in _DATE_LABELS:
        m = re.search(lab.replace(" ", r"\s*"), text, re.I)
        if m:
            seg = text[m.end(): m.end() + 40]
            found = _numeric_date(seg) or _month_name_date(seg, default_year)
            if found:
                return found
    # 2) any numeric date, then any month-name date
    return _numeric_date(text) or _month_name_date(text, default_year)


# ---------------------------------------------------------------------------
# Vendor name
# ---------------------------------------------------------------------------
# labels whose value is the vendor name ("Restaurant Name: X", "Sold by: X")
_VENDOR_LABELS = [
    "restaurant", "merchant", "store", "vendor", "outlet", "seller", "shop",
    "sold by", "billed by", "supplier", "dealer", "hotel", "property",
    "airline", "carrier", "operated by", "operator", "bus operator", "travels",
    "station", "fuel station", "petrol pump", "company", "business",
]
_VENDOR_LABEL_RE = re.compile(
    r"^(?:" + "|".join(sorted((lab.replace(" ", r"\s*") for lab in _VENDOR_LABELS),
                              key=len, reverse=True))
    + r")(?:\s*name)?\s*(?:[:=–-]+\s*(?P<value>.*))?$", re.I)

# a line starting with one of these is a heading / detail line, not a name
_VENDOR_SKIP_PREFIX = (
    "invoice", "receipt", "bill", "order", "deliver", "date", "gst", "cgst",
    "sgst", "igst", "hsn", "total", "subtotal", "sub total", "paid", "qty",
    "quantity", "item", "amount", "www", "http", "phone", "tel", "mob",
    "address", "thank", "customer", "place of", "authorized", "authorised",
    "digitally", "reorder", "help", "welcome", "pnr", "booking", "ticket",
    "passenger", "itinerary", "e-ticket", "eticket", "by ", "to ", "from ",
    "name", "payment", "transaction", "txn", "ref", "cash memo", "retail",
)
# a line that is exactly (or starts with the word) one of these is not a name
_VENDOR_SKIP_WORD = (
    "work", "home", "state", "rate", "unit", "service", "document", "details",
    "reverse", "other", "regular", "confirmed", "original", "duplicate", "copy",
    "cash", "on time", "tax", "taxes", "table", "pax", "type", "adult", "child",
    "economy", "business class", "description", "particulars", "office",
)
# words that only appear on charge / address lines
_VENDOR_NOT_NAME = re.compile(
    r"packag|\bfee\b|discount|delivery|charges?\b|\broad\b|\bfloor\b|shop\s*no|"
    r"\bnear\b|\bstreet\b|\bplot\b|\bsector\b|\bopp\b|@|\.com\b|\.in\b|"
    r"\bx\s*\d|×|[₹$€£]|\brs\b|\d{5,}", re.I)

# words that signal a business name, per bill type (searched near the top)
_FOOD_NAME_KW = (
    "restaurant", "rasoi", "kitchen", "cafe", "café", "hotel", "dhaba", "food",
    "foods", "bakery", "bakers", "sweets", "biryani", "pizza", "burger", "tiffin",
    "mess", "eatery", "catering", "caterers", "resto", "juice", "truck", "bhojan",
    "chinese", "tandoor", "bistro", "diner", "grill", "canteen", "coffee",
    "bar & ", "pub", "dining", "snacks", "bhojnalay", "thali", "lounge",
)
_NAME_KW_RE = {
    # OCR often glues words together ("ApniRasoi"), so food words match anywhere
    "food": re.compile("|".join(re.escape(k) for k in _FOOD_NAME_KW), re.I),
    "hotel": re.compile(
        r"\b(?:hotels?|resorts?|inn|suites?|residency|lodge|guest\s*house|palace|"
        r"hostel|villas?|home\s*stay|motel|retreat|regency|continental|rooms)\b", re.I),
    "petrol": re.compile(
        r"petroleum|petrol\s*pump|\bfuels\b|fuel\s*(?:station|cent(?:er|re)|point)|"
        r"filling\s*station|service\s*station|gas\s*station|\bgasoline\b|"
        r"auto\s*(?:service|fuel)s?|highway\s*services?|\benergy\b|\boil\s*co", re.I),
    "bus": re.compile(
        r"\btravels?\b|roadways|road\s*transport|transport\s*corp|\bbus\s*(?:service|lines?)\b|"
        r"\btours\b|\bcoach(?:es)?\b|\btransit\b", re.I),
    "product": re.compile(
        r"\b(?:stores?|mart|super\s*market|supermarket|traders?|enterprises?|"
        r"electronics|pharmacy|medical|chemist|retail|emporium|agenc(?:y|ies)|"
        r"stationers?|hardware|bazaar|mall)\b", re.I),
}
# "… Pvt Ltd", "… LLC", "… GmbH": a registered company name
_COMPANY_RE = re.compile(
    r"\b(?:pvt\.?\s*ltd|private\s*limited|limited|ltd|llp|llc|inc|corp(?:oration)?|"
    r"gmbh|s\.?a\.?|plc|pte|co\.)\.?$", re.I)
_AIRLINE_RE = re.compile(
    r"\b((?:[A-Z][A-Za-z&'.-]*\s+){1,3}(?:Airlines|Airways|Air\s?Lines|Aviation))\b")

# Well-known names, per bill type. "Shown name|other spelling|…"; a leading "~"
# marks a name that is an ordinary word too, so it only counts for its own type.
_BRANDS = {
    "flight": [
        "IndiGo|indigo|interglobe aviation", "Air India Express", "Air India", "Vistara",
        "SpiceJet", "Akasa Air", "~Go First|go first|goair", "AirAsia|air asia", "Alliance Air",
        "Star Air", "Emirates", "Qatar Airways", "Etihad Airways|etihad", "Singapore Airlines",
        "Lufthansa", "British Airways", "Air France", "KLM", "Turkish Airlines",
        "Thai Airways", "Malaysia Airlines", "Cathay Pacific", "Qantas", "Air Canada",
        "American Airlines", "Delta Air Lines|delta airlines", "United Airlines",
        "Southwest Airlines", "JetBlue", "Ryanair", "easyJet", "Wizz Air", "flydubai",
        "Air Arabia", "Oman Air", "Saudia", "Gulf Air", "Kuwait Airways", "SriLankan Airlines",
        "Japan Airlines", "ANA|all nippon airways", "Korean Air", "Iberia", "Swiss International|swiss air",
        "Virgin Atlantic", "Scoot", "Vietjet", "Ethiopian Airlines", "Kenya Airways",
        "Nepal Airlines", "Biman Bangladesh", "Aeroflot", "LATAM", "Avianca", "Finnair",
    ],
    "petrol": [
        "Indian Oil|indianoil|iocl|indian oil corporation", "Hindustan Petroleum|hpcl|hp petrol|hp pump",
        "Bharat Petroleum|bpcl|bharat petrol", "Nayara Energy|nayara", "Jio-bp|jio bp|jiobp",
        "Reliance Petroleum|reliance petrol", "~Shell", "Essar Oil", "~BP|british petroleum",
        "Chevron", "ExxonMobil|exxon|mobil 1", "Texaco", "TotalEnergies|total energies",
        "Caltex", "Petronas", "ADNOC", "ENOC", "Saudi Aramco|aramco", "Sunoco", "Valero",
        "Marathon Petroleum", "Circle K", "Costco Gas", "Esso", "Gulf Oil", "Indraprastha Gas|igl",
        "Adani Total Gas|adani gas|adani cng", "Gujarat Gas", "Mahanagar Gas",
    ],
    "bus": [
        "GSRTC", "MSRTC", "KSRTC", "APSRTC", "TSRTC|tgsrtc", "UPSRTC", "RSRTC", "HRTC",
        "TNSTC", "OSRTC", "PRTC", "BMTC", "Haryana Roadways", "Punjab Roadways", "redBus|red bus",
        "AbhiBus", "zingbus", "IntrCity SmartBus|intrcity", "VRL Travels", "SRS Travels",
        "Orange Travels", "Neeta Travels", "Patel Travels", "Eagle Travels", "Shrinath Travels",
        "Greyhound", "FlixBus", "Megabus", "National Express",
    ],
    "hotel": [
        "Taj Hotels|taj mahal palace|the taj", "ITC Hotels", "Oberoi", "Trident", "Marriott",
        "JW Marriott", "Courtyard by Marriott", "Hyatt", "Hilton", "DoubleTree", "Radisson",
        "Novotel", "ibis", "Holiday Inn", "Crowne Plaza", "InterContinental", "Sheraton",
        "Westin", "Le Méridien|le meridien", "Four Seasons", "Ritz-Carlton|ritz carlton",
        "Lemon Tree", "Ginger Hotels|ginger hotel", "Fortune Hotels", "The Leela|leela palace",
        "Ramada", "Wyndham", "Best Western", "Sofitel", "Shangri-La|shangri la",
        "Treebo", "FabHotels|fabhotel", "OYO", "Zostel", "Sarovar", "The Lalit", "Vivanta",
        "Hampton Inn", "Motel 6", "Premier Inn", "Travelodge",
    ],
    "food": [
        "Domino's Pizza|dominos pizza|domino's|dominos", "McDonald's|mcdonalds|mc donald's",
        "KFC", "Burger King", "Pizza Hut", "~Subway", "Starbucks", "Cafe Coffee Day|café coffee day|ccd",
        "Haldiram's|haldirams|haldiram", "Barbeque Nation", "Taco Bell", "Dunkin'|dunkin donuts|dunkin",
        "Wow! Momo|wow momo", "Behrouz Biryani", "Faasos", "La Pino'z Pizza|la pinoz|la pino'z",
        "Chai Point", "Chaayos", "Burger Singh", "Biryani By Kilo", "Honest Restaurant",
        "Sankalp", "Saravana Bhavan", "Bikanervala", "Naturals Ice Cream", "Baskin Robbins",
        "Papa John's|papa johns", "Wendy's", "Chipotle", "Costa Coffee", "Tim Hortons",
        "Krispy Kreme", "Nando's|nandos", "Pret A Manger", "Five Guys", "Popeyes",
        "Jollibee", "Chick-fil-A|chick fil a", "Panda Express", "Third Wave Coffee", "Blue Tokai",
    ],
    "product": [
        "Amazon", "Flipkart", "Myntra", "Meesho", "Ajio", "Nykaa", "Croma", "Reliance Digital",
        "Reliance Retail", "Reliance Smart", "DMart|d mart|avenue supermarts", "Big Bazaar",
        "BigBasket|big basket", "Blinkit", "Zepto", "JioMart", "Tata CLiQ|tatacliq", "Snapdeal",
        "Decathlon", "IKEA", "Vijay Sales", "Walmart", "Costco", "Best Buy", "eBay",
        "AliExpress", "Tesco", "Carrefour", "Lulu Hypermarket", "Staples", "Apple Store",
        "Lenskart", "Pepperfry", "FirstCry", "Apollo Pharmacy", "MedPlus", "PharmEasy", "1mg|tata 1mg",
    ],
    "other": [
        "Uber", "~Ola|ola cabs", "Rapido", "BluSmart", "Meru Cabs", "Lyft", "Grab", "Bolt",
        "IRCTC", "Indian Railways", "Airtel", "Vodafone Idea", "BSNL", "Reliance Jio|jio",
        "FedEx", "DHL", "Blue Dart", "DTDC", "Delhivery", "India Post", "FASTag",
    ],
}
# booking / delivery apps: only the vendor when nothing better is on the bill
_PLATFORMS = [
    "Swiggy", "Zomato", "Uber Eats", "DoorDash", "Grubhub", "Deliveroo", "Just Eat",
    "MakeMyTrip|make my trip", "Goibibo", "Cleartrip", "ixigo", "EaseMyTrip|ease my trip",
    "Yatra", "Booking.com", "Agoda", "Expedia", "Airbnb", "Trip.com", "Skyscanner",
    "Paytm", "PhonePe", "Google Pay|gpay",
]


def _brand_regex(names: str) -> re.Pattern:
    alts = []
    for alt in names.lstrip("~").split("|"):
        pat = re.escape(alt).replace(r"\ ", r"\s*").replace("'", "['’`]?").replace(r"\-", r"[-\s]?")
        alts.append(pat)
    return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(alts) + r")(?![A-Za-z0-9])", re.I)


def _compile_brands(items: list[str]) -> list[tuple[str, re.Pattern, bool]]:
    return [(it.lstrip("~").split("|")[0], _brand_regex(it), it.startswith("~")) for it in items]


_BRAND_RE = {cat: _compile_brands(items) for cat, items in _BRANDS.items()}
_PLATFORM_RE = _compile_brands(_PLATFORMS)


def _find_brand(text: str, brands, allow_common: bool = True) -> Optional[str]:
    """The known name that appears first in the text."""
    best, best_at = None, None
    for shown, rx, common in brands:
        if common and not allow_common:
            continue
        m = rx.search(text)
        if m and (best_at is None or m.start() < best_at):
            best, best_at = shown, m.start()
    return best


def _clean_name(line: str) -> str:
    line = re.sub(r"^\d{3,}\s+", "", line.strip())          # "9834 The Fruit Truck"
    if "(" in line and ")" not in line:                    # "Martino'z Pizza (Shyamal-" + next line
        line = line.split("(", 1)[0]
    return re.sub(r"\s+", " ", line).strip(" \t-–:=|,.*#")[:120]


def _name_like(line: str) -> bool:
    """True if a line could be a business name (not a heading, an address,
    an item with its price, or a 'Label: value' detail)."""
    low = line.lower().strip()
    letters = sum(ch.isalpha() for ch in line)
    digits = sum(ch.isdigit() for ch in line)
    if not (3 <= len(line) <= 60) or letters < 3 or digits > 4 or digits >= letters:
        return False
    if ":" in line or line.count(",") >= 2 or low.startswith(_VENDOR_SKIP_PREFIX):
        return False
    if any(low == w or low.startswith(w + " ") for w in _VENDOR_SKIP_WORD):
        return False
    if re.sub(r"[^a-z]", "", low) in ("billdetails", "ticketdetails", "taxinvoice",
                                      "flightdetails", "passengerinformation"):
        return False
    return not _VENDOR_NOT_NAME.search(line)


def parse_vendor(text: str, category: Optional[str] = None,
                 file_name: Optional[str] = None) -> Optional[str]:
    """Best-effort vendor name for any kind of bill (restaurant, airline, fuel
    station, hotel, bus operator, shop …). Returns None when no name can be
    found, so the person is asked to type it instead of saving a guess."""
    category = category or "other"
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]

    # 1) labelled name: "Restaurant Name: X" / "Sold by: X" (value may be on the next line)
    for i, ln in enumerate(lines):
        m = _VENDOR_LABEL_RE.match(ln)
        if not m:
            continue
        value = _clean_name(m.group("value") or "")
        if len(value) >= 3 and re.search(r"[A-Za-z]{2}", value):
            return value
        if not value and i + 1 < len(lines) and _name_like(lines[i + 1]):
            return _clean_name(lines[i + 1])

    top = [ln for ln in lines[:15] if _name_like(ln)]

    # 2) flights: the airline is rarely at the top (the route / city is)
    if category == "flight":
        found = _find_brand(text or "", _BRAND_RE["flight"])
        if found:
            return found
        m = _AIRLINE_RE.search(text or "")
        if m:
            return _clean_name(m.group(1))

    # 3) a line near the top that reads like this type of business
    #    ("Shree Ganesh Petroleum", "Hotel Sunrise", "Patel Travels", "Apni Rasoi")
    kw = _NAME_KW_RE.get(category)
    if kw:
        for ln in top:
            if kw.search(ln):
                return _clean_name(ln)

    # 4) a well-known name for this bill type, then for any type
    found = (_find_brand(text or "", _BRAND_RE.get(category, []))
             or _find_brand(text or "", [b for bs in _BRAND_RE.values() for b in bs],
                            allow_common=False))
    if found:
        return found

    # 5) a registered company name ("… Pvt Ltd", "… LLC")
    for ln in top:
        if _COMPANY_RE.search(ln):
            return _clean_name(ln)

    # 6) the first name-like line at the top of the bill. Not for tickets:
    #    there the top line is the route or a heading, never the operator.
    if category not in ("flight", "bus"):
        for ln in top[:6]:
            return _clean_name(ln)

    # 7) the app the bill came from, on the bill or in the file name
    #    ("Screenshot_20260619_GSRTC.jpeg")
    every = [b for bs in _BRAND_RE.values() for b in bs] + _PLATFORM_RE
    return (_find_brand(text or "", _PLATFORM_RE)
            or _find_brand(re.sub(r"[_\-.]+", " ", file_name or ""), every, allow_common=False))


def classify_category(text: str) -> str:
    """Pick the bill type by counting keyword hits. Keywords match as whole
    words (plural allowed), so 'bus' no longer matches 'business', 'air' no
    longer matches 'repair', and 'hp' no longer matches 'shipping'."""
    low = (text or "").lower()
    best, best_hits = "other", 0
    for category, keywords in config.CATEGORY_KEYWORDS.items():
        hits = sum(
            1 for kw in keywords
            if re.search(r"(?<![a-z])" + _label_regex(kw) + r"(?:e?s)?(?![a-z])", low)
        )
        if hits > best_hits:
            best, best_hits = category, hits
    return best


# ---- how many people a bill was for, from the description -------------------
_PEOPLE = r"(?:" + config._PEOPLE_WORDS + r")"
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "couple": 2, "both": 2,
}
# whole month names only, so "2 juniors" and "3 marketing people" are not dates
_DESC_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
               r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?")
# numbers in a description that are NOT a number of people
_NOT_PEOPLE_NUMBERS = [
    r"\b\d{1,2}(?:st|nd|rd|th)?\s*(?:of\s+)?" + _DESC_MONTH + r"(?![a-z])(?:\s*,?\s*\d{4})?",   # 3 dec, 3rd December 2026
    r"\b" + _DESC_MONTH + r"\s*\d{1,2}(?:st|nd|rd|th)?\b(?!\s*" + _PEOPLE + r"(?![a-z]))(?:\s*,?\s*\d{4})?",                   # Dec 3, 2026
    r"\b\d{1,4}[/.-]\d{1,2}(?:[/.-]\d{2,4})?\b",                                               # 03/12/2026
    r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.|o'?clock|hrs?|hours?)(?![a-z])",           # 9 pm, 10:30 am
    r"\b\d{1,2}:\d{2}\b",
    r"(?:₹|\$|€|£|\brs\.?|\binr\b|\busd\b|\bprice\b|\bamount\b|\bcost\b|\bpaid\b|\bworth\b|\bbudget\b)"
    r"\s*(?:is|was|of|:|=|-)?\s*\d[\d,.]*(?!\s*" + _PEOPLE + r"(?![a-z]))",                     # price 500, ₹ 500
    r"\b\d[\d,.]*\s*(?:/-|rs\b|rupees?|inr\b|usd\b|dollars?|bucks|k\b|%)",                     # 500 rs
    r"\b(?:order|invoice|bill|pnr|booking|ticket|ref(?:erence)?|txn|transaction|room|table|"
    r"flight|seat|gate|floor|sprint|version|phase|ticket)\s*(?:id|no\.?|number|#)?\s*[:#-]?\s*"
    r"[a-z0-9-]*\d[a-z0-9-]*(?!\s*" + _PEOPLE + r"(?![a-z]))",                                  # order id AB123, room 204
    r"\b\d+\s*(?:days?|nights?|weeks?|months?|years?|yrs?|mins?|minutes?|kms?|kg|kgs|"
    r"lit(?:er|re)s?|ltrs?|ml|pcs|pieces?|items?|pizzas?|burgers?|plates?|thalis?|cups?|"
    r"coffees?|teas?|bottles?|box(?:es)?|packets?|meals?|dishes|rooms?|cabs?|cars?|trips?|"
    r"times|floors?|gb|mb|x)(?![a-z])",                                                        # 2 nights, 3 pizzas
]
_ME = r"(?:me|myself|i)"
_AND = r"(?:and|&|\+|plus|with|along\s*with|alongside|,)"


def count_people(description: str) -> Optional[int]:
    """How many people a bill was for, worked out from what the person wrote.
    The writer counts too: "me and my 3 team members" is 4 people.
    Returns None when the description does not say."""
    if not description or not description.strip():
        return None
    t = " " + description.lower().replace("’", "'") + " "
    for pattern in _NOT_PEOPLE_NUMBERS:
        t = re.sub(pattern, " ", t)
    t = re.sub(r"\b(?:a|the)\s+couple\s+of\b", "2", t)
    t = re.sub(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", lambda m: str(_NUMBER_WORDS[m.group(1)]), t)
    t = re.sub(r"\s+", " ", t)

    def ok(n: int) -> Optional[int]:
        return n if 1 <= n <= 500 else None

    # 1) the total is stated outright
    for pattern in (
        r"\b(?:all\s*)?(\d+)\s*of\s*us\b",                                   # 5 of us, both of us
        r"\bwe\s*(?:are|were|r|all|was)?\s*(?:a\s*)?(?:total\s*(?:of\s*)?)?(\d+)\b",   # we are 5, we 4
        r"\bus\s*(\d+)\b",                                                   # us 4
        r"\b(?:total|totally|in\s*all|altogether)\s*(?:of\s*)?(\d+)\s*" + _PEOPLE + r"?(?![a-z0-9])",
        r"\b(\d+)\s*" + _PEOPLE + r"?\s*(?:in\s*total|in\s*all|altogether|total)\b",
        r"\b(?:team|group|batch|party|family|squad|crew|table)\s*of\s*(\d+)\b",   # team of 8
        r"\b(\d+)\s*" + _PEOPLE + r"?\s*,?\s*(?:including|incl\.?|counting)\s*" + _ME + r"\b",   # 4 people including me
        r"\b(?:including|incl\.?|counting)\s*" + _ME + r"\s*,?\s*(?:we\s*(?:are|were)\s*)?(\d+)\b",
        r"\b(\d+)\s*(?:member|person|people|man)\s*team\b",                 # 6 member team
    ):
        m = re.search(pattern, t)
        if m:
            return ok(int(m.group(1)))

    groups = [int(n) for n in re.findall(r"\b(\d+)\s*(?:other\s*|more\s*|of\s*my\s*|of\s*our\s*)?"
                                         + _PEOPLE + r"(?![a-z])", t)]
    others = [int(n) for n in re.findall(r"\b(\d+)\s*(?:others|more)\b(?!\s*" + _PEOPLE + r")", t)]
    bare = re.search(r"\b" + _ME + r"\s*" + _AND + r"\s*(?:my\s*)?(\d+)\b(?!\s*(?:others|more\b|" + _PEOPLE + r"))", t)   # "me and 3"

    # 2) the writer plus others
    with_me = bool(
        re.search(r"\b" + _ME + r"\s*" + _AND + r"\s*(?:my|our|the)?\s*(?:\d+|[a-z])", t)      # me and my 3 …
        or re.search(r"(?:\d|[a-z])\s*" + _AND + r"\s*" + _ME + r"\b(?!\s*(?:am|was)\b)", t)   # … and me
        or re.search(r"\b(?:with|alongside|along\s*with|joined\s*by|shared\s*with|hosted|invited|treated)\s*"
                     r"(?:my|our|the)?\s*\d+", t)                                             # lunch with 3 clients
        or re.search(r"\b\d+\s*(?:others|more\b|other\s*" + _PEOPLE + r")", t)                 # 3 others
        or re.search(r"\bmy\s*\d+\s*" + _PEOPLE + r"\s*(?:and|&)\s*" + _ME + r"\b", t)
    )
    counted = sum(groups) + sum(others) + (int(bare.group(1)) if bare else 0)
    if counted and with_me:
        return ok(counted + 1)

    # "me and my manager" / "my friend and I": the writer plus one named person
    one_other = (r"(?:my|our|the|a)\s*(?:\w+\s+)?(?:manager|boss|friend|colleague|co-?worker|client|"
                 r"teammate|team\s*mate|lead|wife|husband|partner|brother|sister|guest|intern|driver|"
                 r"customer|vendor|senior|junior|mentor)\b")
    if not counted and (re.search(r"\b" + _ME + r"\s*" + _AND + r"\s*" + one_other, t)
                        or re.search(one_other + r"\s*(?:and|&|\+)\s*" + _ME + r"\b", t)
                        or re.search(r"\bwith\s*(?:" + one_other + r"|" + one_other.split(r"\s*", 1)[1] + r")", t)):
        return 2
    if not counted and re.search(r"\bwe\s*both\b|\bboth\s*of\s*us\b", t):
        return 2

    # 3) a plain number of people
    if counted:
        return ok(counted)
    for pattern in config.FOOD_SHARE_COUNT_PATTERNS:
        m = re.search(pattern, t)
        if m:
            return ok(int(m.group(1)))

    # 4) clearly just the writer
    if re.search(r"\b(?:only|just)\s*(?:for\s*)?" + _ME + r"\b|\b" + _ME + r"\s*(?:only|alone)\b|"
                 r"\balone\b|\bby\s*myself\b|\bfor\s*(?:me|myself)\b|\bsolo\b|\bsingle\s*person\b|"
                 r"\bmy\s*(?:own\s*)?(?:lunch|dinner|breakfast|meal|trip|travel|ticket|stay)\b", t):
        return 1
    return None


def parse_description(description: str) -> tuple[Optional[int], Optional[str]]:
    if not description:
        return None, None
    count = count_people(description)
    m = re.search(r"(?:why|because|reason[: ]+|for)\s+(.{3,200})", description, re.I)
    reason = m.group(1).strip().rstrip(".") if m else description.strip()
    return count, reason


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def extract_bill(file_path: str, description: str = "",
                 file_name: str = "") -> ExtractionResult:
    result = ExtractionResult()
    result.food_share_count, result.food_reason = parse_description(description)

    text, engine, check_price = extract_text_info(file_path)
    result.raw_text = text
    result.engine = engine
    result.rupee_icon = check_price

    # --- priority field 1: confirmation / unique ID ---
    # Look on the scanned bill first (Order ID / PNR / Booking ref / Ticket no…).
    result.order_id = parse_order_id(text)
    if result.order_id:
        result.id_source = "bill"
    else:
        # fall back to an ID the user typed in the description box
        from_desc = parse_order_id(description)
        if from_desc:
            result.order_id, result.id_source = from_desc, "description"

    # --- priority field 2: price ---
    bill_price = parse_amount(text)
    if bill_price and bill_price > 0:
        result.amount, result.price_source = bill_price, "bill"
        result.currency = parse_currency(text)
    else:
        desc_price = parse_price_from_description(description)
        if desc_price > 0:
            result.amount, result.price_source = desc_price, "description"
            result.currency = parse_currency(description)

    # category / bill type from the bill text *and* the description hint
    result.category = classify_category(f"{text}\n{description}")
    result.invoice_number = result.order_id
    # vendor rules depend on the bill type; file_name is the original upload name
    result.vendor = parse_vendor(text, result.category, file_name)
    result.bill_date = parse_date(text)
    return result


# ---------------------------------------------------------------------------
# De-duplication helpers
# ---------------------------------------------------------------------------
def file_hash(raw_bytes: bytes) -> str:
    """SHA-256 of the exact file bytes — blocks re-uploading the same file."""
    return hashlib.sha256(raw_bytes).hexdigest()


def bill_fingerprint(result: ExtractionResult) -> str:
    """Content fingerprint so the SAME bill can't be stored twice, even by two
    different employees. Built primarily from Order ID + price (your top
    priorities), with vendor + date as tie-breakers.
    """
    key = "|".join(
        [
            (result.order_id or "").strip().lower(),
            f"{result.amount:.2f}",
            (result.vendor or "").strip().lower(),
            (result.bill_date or "").strip().lower(),
        ]
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()
