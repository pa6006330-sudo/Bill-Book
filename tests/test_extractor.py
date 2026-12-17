# Copyright (c) 2026 arth-patel
# Licensed under the MIT License. See the LICENSE file in the project root.
# This notice must be kept in all copies of this file.
"""Tests for the bill-reading functions (pure text parsing, no DB, no OCR)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ai_extractor as ax  # noqa: E402


@pytest.mark.parametrize("raw, expected", [
    ("1,234.50", 1234.50),      # India / US
    ("1,23,456", 123456.0),     # Indian grouping
    ("277,29", 277.29),         # European decimal comma
    ("1.234,56", 1234.56),      # European thousands + decimal comma
    ("₹1,200", 1200.0),
    ("0.5", 0.5),
    ("12.06.2026", 0.0),        # a date, not a number
    ("", 0.0),
    (None, 0.0),
])
def test_to_float(raw, expected):
    assert ax._to_float(raw) == pytest.approx(expected)


@pytest.mark.parametrize("text, expected", [
    ("Grand Total ₹1,234.50", 1234.50),
    ("Total: € 277,29", 277.29),
    ("Subtotal 100\nTotal 118.00", 118.0),            # 'total' is not 'subtotal'
    ("Total savings 500\nTotal 120", 120.0),          # savings is not the total
    ("Total items: 3\nAmount payable Rs. 450.00", 450.0),
    ("Date 12.06.2026\nTotal 99", 99.0),
    ("Booking ref 7361519273174\n€ 277.29", 277.29),  # currency beats long IDs
    # app receipts (Swiggy / Zomato): the bill total, never the item total
    ("Item Total R212.00\nDiscount Applied R127.20\nPaid Via Bank Bill Total 146.00", 146.0),
    ("Item Total 725\nTaxes 25.71\nBill Total 528", 528.0),
    ("Sub Total 680.00\nGST 5% 34.00\nGrand Total: Rs. 714.00", 714.0),
    ("Sub Total 900\nTotal 850", 850.0),                 # total below a larger sub total
    ("Items\nGrand Total\n₹ 1,250.00\nThank you", 1250.0),   # value on the next line
    # the total is printed but unreadable -> "not found", not a guess from other numbers
    ("ItemTotal 1509\nPlatform fee 1758\nPaid Via Bank BILL TOTAL", 0.0),
    ("", 0.0),
])
def test_parse_amount(text, expected):
    assert ax.parse_amount(text) == pytest.approx(expected)


@pytest.mark.parametrize("text, expected", [
    ("Total 500", "INR"),
    ("Total ₹500 win $10 cashback", "INR"),           # stray $ doesn't win a tie
    ("GSTIN 24ABC european plan Total 900", "INR"),
    ("Total € 277.29", "EUR"),
    ("USD 20.00 paid", "USD"),
    ("Total £15.00", "GBP"),
])
def test_parse_currency(text, expected):
    assert ax.parse_currency(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Business centre repair invoice", "other"),      # not bus / flight
    ("shipping charges", "other"),                    # not petrol ('hp')
    ("Volvo bus ticket redbus", "bus"),
    ("Air India flight boarding pass", "flight"),
    ("Foods and meals restaurant", "food"),
    ("HP petrol pump fuel", "petrol"),
])
def test_classify_category(text, expected):
    assert ax.classify_category(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Order ID: OD123456789", "OD123456789"),
    ("PNR No. AB12CD", "AB12CD"),
    ("Invoice No: INV-2026/001", "INV-2026/001"),
    ("ORDER+255307410180504 HELP\nOrderdelivered on December3 by X", "255307410180504"),
    ("Orderdelivered on December3", None),            # a glued word is not an ID
    # "ORDER #2552…504 | Thu, Dec 3": the ID ends at the space, even when the scan
    # drops the space and reads the "|" as 1, I or l
    ("ORDER#2552074101865041Thu,Dec3,2026,12:26AM", "255207410186504"),
    ("ORDER#255207410186504IThu,Dec3,2026", "255207410186504"),
    ("ORDER#255207410186504lDec3,2026", "255207410186504"),
    ("ORDER #255207410186504 | Thu, Dec 3, 2026", "255207410186504"),
    ("ORDER#255207410186504Thu,Dec3", "255207410186504"),
    ("ORDER#255207410186504Delivered", "255207410186504"),
    ("ORDER#205573512608634HELP", "205573512608634"),
    ("Order ID: 123456AB", "123456AB"),               # a real letters-and-digits ID stays whole
    ("Booking ID: NF7812345KX", "NF7812345KX"),
    ("Date: 28/10/26\nCashier:   Bill No.: 8969\nToken No.: 32", "8969"),
    # the scan read "Bill" as "B": still the bill number, never the token number
    ("GSTNO-24A8EFG3800D1Z2\nDate:28/10/26\nCasher: B NO.:8969\nToken No.i32", "8969"),
    ("Token No.: 32\nRoom No: 204\nMob No.: 9876543210", None),
    ("Receipt ID: RC-5521", "RC-5521"),
    ("Sales Order Number: SO-7781", "SO-7781"),
    ("Purchase Order Number - PO/2026/14", "PO/2026/14"),
    ("Payment ID: PAY81992", "PAY81992"),
    ("UPI Transaction ID: 412345678901", "412345678901"),
    ("UTR Number: HDFCN26123456", "HDFCN26123456"),
    ("Bank Reference Number 998877", "998877"),
    ("Voucher Number: V-1002", "V-1002"),
    ("Document Number: DOC2026-88", "DOC2026-88"),
    ("Credit Note Number: CN-45", "CN-45"),
    ("Debit Note Number: DN-12", "DN-12"),
    ("Delivery Challan Number: DC/771", "DC/771"),
    ("Quotation Number: QT-900", "QT-900"),
    ("Estimate Number: EST-31", "EST-31"),
    ("Trip Code:-1800ABDDNRAC46", "1800ABDDNRAC46"),
    ("PNRNo:-g226829305\nTripCode:-1800ABDDNRAC46", "g226829305"),   # PNR comes first
    ("Journey ID: J55120", "J55120"),
    ("Reservation Number: R-88123", "R-88123"),
    ("Shipment ID: SHP12345", "SHP12345"),
    ("Tracking Number: 1Z999AA10123456784", "1Z999AA10123456784"),
    ("Return ID: RET-551", "RET-551"),
    ("Refund Reference Number: RF99812", "RF99812"),
    ("Cheque Number: 004512", "004512"),
    ("Settlement ID: STL7781", "STL7781"),
    ("Serial Number: SN12345", "SN12345"),
    ("IRN: a1b2c3d4e5f6", "a1b2c3d4e5f6"),
    # shop / customer numbers only when the bill has no number of its own
    ("GSTIN: 29ABCDE1234F1Z5\nInvoice No: INV-9", "INV-9"),
    ("GSTIN: 29ABCDE1234F1Z5\nTotal 500", "29ABCDE1234F1Z5"),
    ("Customer ID: C-1001", "C-1001"),
    ("VAT Number: GB123456789", "GB123456789"),
    ("no ids here", None),
])
def test_parse_order_id(text, expected):
    assert ax.parse_order_id(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Date of Invoice: 11-06-2026", "11-06-2026"),
    ("Delivered on May 22, 2026", "22 May 2026"),
    ("15 Aug 2026", "15 Aug 2026"),
    ("nothing", None),
])
def test_parse_date(text, expected):
    assert ax.parse_date(text, default_year=2026) == expected


def test_description_share_count():
    count, reason = ax.parse_description("lunch for 5 people because client visit")
    assert count == 5
    assert "client visit" in reason


@pytest.mark.parametrize("description, people", [
    # the writer counts too
    ("3 dec. me and my 3 team member order food at Night for project testing to stay in office.", 4),
    ("me and my 3 team members ordered dinner", 4),
    ("Me and 2 colleagues had lunch", 3),
    ("I and my 5 teammates worked late, ordered pizza", 6),
    ("myself + 2 interns, working lunch", 3),
    ("me & 4 friends", 5),
    ("me and 3", 4),
    ("me plus 2 clients", 3),
    ("3 colleagues and me stayed late for release", 4),
    ("2 clients and I had dinner after the meeting", 3),
    ("my 4 team members and me", 5),
    ("Lunch with 3 clients on 12 Dec", 4),
    ("had dinner with my 2 teammates", 3),
    ("dinner along with 6 team members for sprint 14 release", 7),
    ("I hosted 5 guests for the client visit", 6),
    ("shared with 3 colleagues", 4),
    ("me and 3 others", 4),
    ("ordered for 4 others also", 5),
    ("me, 2 clients and 3 colleagues", 6),
    ("me and three developers", 4),
    ("me and a couple of friends", 3),
    # the total is written outright
    ("4 people including me", 4),
    ("including me 5 people", 5),
    ("we are 5, late night deployment", 5),
    ("we were 6 in the office", 6),
    ("5 of us went for lunch", 5),
    ("both of us had coffee", 2),
    ("two of us travelled to Mumbai", 2),
    ("team of 8, sprint party", 8),
    ("total 7 people", 7),
    ("9 members in total", 9),
    ("6 member team dinner", 6),
    ("lunch for 5 people because client visit", 5),
    ("food sharing for 6 employees, why: client lunch", 6),
    ("lunch shared by 6 employees, why: client meeting", 6),
    ("hotel room shared by 2", 2),
    ("flight for 3 people", 3),
    ("for 12 staff members, Diwali celebration", 12),
    ("2 clients and 3 colleagues", 5),
    ("me with 2 juniors at night shift", 3),
    ("Night shift dinner, 3 testers + me", 4),
    ("we 4 stayed back for testing", 4),
    ("3 of my colleagues and me", 4),
    ("birthday party 15 employees", 15),
    ("lunch in May 3 people", 3),
    # the writer and one other person
    ("dinner with client", 2),
    ("lunch with my team lead", 2),
    ("me and my manager, client meeting", 2),
    ("my friend and I had lunch", 2),
    ("I went with my boss to the site", 2),
    ("we both had dinner", 2),
    # only the writer
    ("only me, travelling to the client site", 1),
    ("my lunch on 3 Dec", 1),
    ("travelled alone to Pune", 1),
    ("cab for myself", 1),
    # other numbers in the description are not people
    ("3 dec, late night work", None),
    ("team lunch", None),
    ("me and my team stayed late", None),
    ("ordered 2 burgers and i was hungry", None),
    ("december 3, 2026 dinner", None),
    ("lunch on 12/06/2026 price 500", None),
    ("ordered 3 pizzas at 9 pm", None),
    ("hotel for 2 nights in Pune", None),
    ("taxi price 300 order id TX1", None),
    ("paid Rs 1200 for room 204", None),
    ("food lunch for 4 people, price 500, order id AB123", 4),
    ("3 pizzas for 5 people at 9 pm on 3 Dec, bill 900 rs", 5),
    ("2 nights stay for me and 1 colleague", 2),
    ("", None),
])
def test_count_people(description, people):
    assert ax.count_people(description) == people


def test_fingerprint_same_bill_same_hash():
    a = ax.ExtractionResult(order_id="OD1", amount=100.0, vendor="Cafe", bill_date="01-01-2026")
    b = ax.ExtractionResult(order_id="od1 ", amount=100.0, vendor="CAFE", bill_date="01-01-2026")
    c = ax.ExtractionResult(order_id="OD2", amount=100.0, vendor="Cafe", bill_date="01-01-2026")
    assert ax.bill_fingerprint(a) == ax.bill_fingerprint(b)
    assert ax.bill_fingerprint(a) != ax.bill_fingerprint(c)


def test_ocr_rows_keep_label_and_amount_together():
    """Text at the same height becomes one line, left to right — even when the
    amount is far to the right and a few pixels higher or lower."""
    def box(x, y, text, h=24):
        return {"x0": x, "x1": x + 100, "y0": y, "y1": y + h, "text": text, "score": 0.9}

    lines = ax._OCR._to_lines([
        box(900, 102, "₹528"), box(60, 100, "Paid Via Bank"), box(500, 98, "Bill Total"),
        box(60, 40, "Item Total"), box(900, 44, "₹535"),
        box(60, 160, "REORDER"),
    ])
    assert lines == ["Item Total ₹535", "Paid Via Bank Bill Total ₹528", "REORDER"]
    assert ax.parse_amount("\n".join(lines)) == 528.0


def test_sideways_photo_is_detected():
    def box(w, h):
        return {"x0": 0, "x1": w, "y0": 0, "y1": h, "text": "some text", "score": 0.9}

    assert ax._OCR._is_sideways([box(30, 200)] * 5)          # text runs top-to-bottom
    assert not ax._OCR._is_sideways([box(200, 30)] * 5)      # normal
    assert not ax._OCR._is_sideways([box(30, 200)])          # too little text to tell


@pytest.mark.parametrize("raw, fixed", [
    ("ItemTotal R212.00", "ItemTotal ₹212.00"),
    ("Platform fee #17.98", "Platform fee ₹17.98"),
    ("Taxes RO.50", "Taxes ₹0.50"),
    ("Bill Total R 146", "Bill Total ₹146"),
    ("ORDER #255207410180504", "ORDER #255207410180504"),   # an order number, not a price
    ("ORDER#206868797700376 HELP", "ORDER#206868797700376 HELP"),
    ("REORDER", "REORDER"),
    ("Room R12A", "Room R12A"),                              # letters after: not a price
])
def test_rupee_icon_is_restored(raw, fixed):
    assert ax.fix_rupee_icon(raw) == fixed


def test_rupee_icon_amounts_are_read_as_inr():
    text = ax.fix_rupee_icon("Item Total R212.00\nDiscount R127.20\nBill Total R146.00")
    assert ax.parse_amount(text) == 146.0
    assert ax.parse_currency(text) == "INR"


def _rupee_font(size: int):
    """A font that can draw the ₹ sign (skips the test where none is installed)."""
    from PIL import ImageFont
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf", "NotoSans-Regular.ttf"):
        try:
            font = ImageFont.truetype(name, size)
        except OSError:
            continue
        if font.getmask("₹").getbbox() != font.getmask("\uffff").getbbox():
            return font
    pytest.skip("no font with the rupee sign is installed")


def test_rupee_icon_is_captured_from_the_picture():
    """The icon is recognised by its SHAPE in the picture, so an icon the OCR
    read as a digit is removed — and a real leading digit is kept."""
    from PIL import Image, ImageDraw

    font = _rupee_font(40)
    img = Image.new("RGB", (700, 420), "white")
    draw = ImageDraw.Draw(img)
    drawn = [("₹535", "R535"),      # icon read as a letter
             ("₹38", "38"),         # icon skipped by the OCR
             ("₹528", "7528"),      # icon read as a DIGIT  -> must become ₹528
             ("7528", "7528"),      # no icon: a real 7     -> must stay 7528
             ("₹146.00", "1146.00")]
    boxes = []
    for row, (shown, read_as) in enumerate(drawn):
        x, y = 60, 30 + row * 75
        draw.text((x, y), shown, font=font, fill="black", spacing=0)
        left, top, right, bottom = draw.textbbox((x, y), shown, font=font)
        boxes.append({"x0": left, "x1": right, "y0": top, "y1": bottom,
                      "text": read_as, "score": 0.9})

    unclear = ax._OCR._capture_rupee_icons(img, boxes)
    assert [b["text"] for b in boxes] == ["₹535", "₹38", "₹528", "7528", "₹146.00"]
    assert unclear is False


def test_blurry_amounts_are_reported_as_unclear():
    from PIL import Image, ImageDraw, ImageFilter

    font = _rupee_font(40)
    img = Image.new("RGB", (400, 120), "white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 30), "₹528", font=font, fill="black")
    left, top, right, bottom = draw.textbbox((40, 30), "₹528", font=font)
    boxes = [{"x0": left, "x1": right, "y0": top, "y1": bottom, "text": "7528", "score": 0.6}]
    blurred = img.filter(ImageFilter.GaussianBlur(6))       # characters run together
    assert ax._OCR._capture_rupee_icons(blurred, boxes) is True
    assert boxes[0]["text"] == "7528"                        # not guessed at


@pytest.mark.parametrize("category, text, file_name, expected", [
    # food: restaurant receipt, delivery-app screenshot, delivery-app tax invoice
    ("food", "Spice Garden Restaurant\nMGRoad,Bengaluru GSTIN:29ABCDE1234F\nOrderID: ORD-784512", "", "Spice Garden Restaurant"),
    ("food", "ORDER#206868797700376\nHELP\nDelivered,1ltem,R146\nShiv RoopFood\nO9,GroundFloor,JBTowers\nWork", "", "Shiv RoopFood"),
    ("food", "X Order #243099902033625\nDomino's Pizza\nMehsana Locality\nHome", "", "Domino's Pizza"),
    ("food", "TAX INVOICE\nInvoice issued by Swiggy Limited on behalf of:\nRestaurant Name:\n9834 The Fruit Truck\nCustomer Address:", "", "The Fruit Truck"),
    ("food", "Zomato\nOrder Summary\nLa Pino'z Pizza\n1 x Margherita 199", "", "La Pino'z Pizza"),
    # flight: the airline, not the city at the top or the booking site
    ("flight", "Mumbai\nBooking Reference: 7361519273174\nNew York (JFK) → Mumbai (BOM)\nSingapore Airlines RO9161", "", "Singapore Airlines"),
    ("flight", "E-Ticket\nMakeMyTrip\nAhmedabad → Delhi\nPNR: ABC123\nIndiGo 6E-203", "", "IndiGo"),
    ("flight", "Lagos\nBooking Reference: 99\nZed Pacific Airways ZP12", "", "Zed Pacific Airways"),
    # petrol pump: the dealer when printed, otherwise the oil company
    ("petrol", "WELCOME\nINDIAN OIL\nSHREE GANESH PETROLEUM\nBill No: 4521\nRate: 96.50", "", "SHREE GANESH PETROLEUM"),
    ("petrol", "Shell\n123 Main St, Houston, TX\nPump 4\nTotal $41.20", "", "Shell"),
    # hotel
    ("hotel", "TAX INVOICE\nHotel Sunrise Residency\nStation Road, Jaipur 302001\nGuest Name: Amit", "", "Hotel Sunrise Residency"),
    ("hotel", "Booking Confirmation\nMakeMyTrip\nProperty Name: The Grand Bhagwati\nTotal 5000", "", "The Grand Bhagwati"),
    # bus: operator on the ticket, or the app named in the screenshot's file name
    ("bus", "redBus\nM-Ticket\nPatel Tours and Travels\nAhmedabad to Rajkot", "", "Patel Tours and Travels"),
    ("bus", "TICKET DETAILS\nPNRNo:-g226829305\nTotalFare:-144", "Screenshot_20260619_142807_GSRTC.jpeg", "GSRTC"),
    ("bus", "TICKET DETAILS\nPNRNo:-g226829305\nTotalFare:-144", "", None),   # no guess
    # shops and everything else
    ("product", "Tax Invoice\nSold By: Appario Retail Private Ltd\nAmazon.in\nOrder Number: 402-123", "", "Appario Retail Private Ltd"),
    ("product", "Sharma Electronics\nShop 4, MG Road\nInvoice No 55", "", "Sharma Electronics"),
    ("other", "Uber\nThanks for riding, Amit\nTotal ₹230", "", "Uber"),
    ("other", "Dr. Mehta Clinic\nReceipt\nConsultation 500", "", "Dr. Mehta Clinic"),
    ("other", "", "", None),
])
def test_parse_vendor(category, text, file_name, expected):
    assert ax.parse_vendor(text, category, file_name) == expected
