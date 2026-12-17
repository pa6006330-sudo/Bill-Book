# Copyright (c) 2026 arth-patel
# Licensed under the MIT License. See the LICENSE file in the project root.
# This notice must be kept in all copies of this file.
"""End-to-end tests of the bill workflow: upload -> check details -> save ->
manager review, plus filters, CSV export, spend limits, notifications,
password reset and the "no approving your own bill" rule."""
import io
import re

from fastapi.testclient import TestClient
from PIL import Image

import config
import main
from auth import hash_password, next_user_code
from database import SessionLocal
from models import Bill, Notification, User

PASSWORD = "password123"


def make_user(name: str, role: str) -> User:
    db = SessionLocal()
    user = User(user_code=next_user_code(db, role), name=name,
                email=f"{name.lower()}@test.local",
                password_hash=hash_password(PASSWORD), role=role)
    db.add(user)
    db.commit()
    db.refresh(user)
    db.close()
    return user


def login(user: User, password: str = PASSWORD) -> TestClient:
    client = TestClient(main.app, follow_redirects=False)
    r = client.post("/login", data={"email": user.email, "password": password})
    assert r.status_code == 303, r.text
    return client


def image(shade: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), (shade, shade, shade)).save(buf, "PNG")
    return buf.getvalue()


def upload(client: TestClient, shade: int, description: str):
    return client.post("/upload", files={"file": ("bill.png", image(shade), "image/png")},
                       data={"description": description})


def bills() -> list[Bill]:
    db = SessionLocal()
    rows = db.query(Bill).order_by(Bill.id).all()
    db.close()
    return rows


def unread(user: User) -> list[str]:
    db = SessionLocal()
    rows = db.query(Notification).filter(Notification.user_id == user.id,
                                         Notification.read_at.is_(None)).all()
    db.close()
    return [n.message for n in rows]


def test_full_workflow():
    boss = make_user("Boss", "manager")
    boss2 = make_user("Second", "manager")
    emp = make_user("Emp", "employee")
    other = make_user("Other", "employee")
    c_emp, c_boss, c_boss2, c_other = login(emp), login(boss), login(boss2), login(other)

    # --- upload: nothing is saved until the employee confirms ----------------
    r = upload(c_emp, 10, "food lunch for 4 people, price 500, order id AB123")
    assert r.status_code == 303 and r.headers["location"].startswith("/upload/review/")
    review = r.headers["location"]
    assert bills() == []
    page = c_emp.get(review)
    assert page.status_code == 200 and "500.00" in page.text and "AB123" in page.text
    assert c_emp.get(review + "/file").status_code == 200
    # someone else cannot see or save another person's waiting upload
    assert c_other.get(review).headers["location"] == "/upload"
    assert c_other.get(review + "/file").status_code == 404

    # a bad price is refused and the form comes back
    r = c_emp.post(review, data={"action": "save", "amount": "", "currency": "INR",
                                 "category": "food", "bill_date": "18-Jun-2026"})
    assert r.status_code == 200 and "total price" in r.text and bills() == []

    # the employee corrects the price and saves
    r = c_emp.post(review, data={"action": "save", "order_id": "AB123", "amount": "650",
                                 "currency": "INR", "category": "food", "vendor": "Cafe",
                                 "bill_date": "18-Jun-2026", "food_share_count": "4"})
    assert r.status_code == 303 and r.headers["location"] == "/upload"
    (bill,) = bills()
    assert (bill.amount, bill.scanned_amount, bill.status) == (650.0, 500.0, "pending")
    assert bill.bill_date == "18-Jun-2026" and bill.food_share_count == 4
    assert not list(main.PENDING_DIR.glob("*.json"))
    assert "Saved as" in c_emp.get("/upload").text
    assert any(bill.bill_code in m for m in unread(boss))      # managers are told

    # the same file cannot be uploaded twice
    assert "already uploaded" in upload(c_emp, 10, "again").text

    # --- cancel removes the file --------------------------------------------
    r = upload(c_emp, 20, "taxi price 90 order id ZZ999")
    c_emp.post(r.headers["location"], data={"action": "cancel"})
    assert len(bills()) == 1
    assert len([p for p in config.UPLOAD_DIR.iterdir() if p.is_file()]) == 1

    # --- manager dashboard: scan mismatch, filters, export, limits -----------
    page = c_boss.get("/dashboard").text
    assert bill.bill_code in page and "scan read 500.00" in page
    assert "No bills match these filters" in c_boss.get("/dashboard?status=approved").text
    assert bill.bill_code in c_boss.get("/dashboard?q=ab123&category=food").text
    assert "No bills match" in c_boss.get("/dashboard?date_from=2026-07-01").text
    # export is its own page in the top menu (not a button on the dashboard)
    assert page.count('href="/bills/export"') == 1 and 'action="/bills/export"' not in page
    assert 'action="/bills/export"' in c_boss.get("/bills/export").text
    preview = c_boss.get("/bills/export?category=food").text
    assert bill.bill_code in preview and "Download CSV" in preview
    assert 'href="/bills/export.csv?category=food"' in preview
    empty = c_boss.get("/bills/export?status=rejected").text
    assert "nothing to export" in empty and "Download CSV</a>" not in empty
    assert bill.bill_code not in c_other.get("/bills/export").text
    csv_text = c_boss.get("/bills/export.csv").text
    assert bill.bill_code in csv_text and "650.00" in csv_text
    assert bill.bill_code not in c_boss.get("/bills/export.csv?status=rejected").text
    assert bill.bill_code not in c_other.get("/bills/export.csv").text   # own bills only

    # chart data: one row per person with full name + code (never merged by name)
    people = c_boss.get("/api/summary").json()["by_employee"]
    assert people == [{"name": "Emp", "code": emp.user_code, "total": 650.0,
                       "bills": people[0]["bills"]}]
    assert "by_employee" not in c_emp.get("/api/summary").json()

    assert "Over limit" not in page
    c_boss.post("/settings/limits", data={"limit_food": "600"})
    assert "Over limit" in c_boss.get("/dashboard").text
    assert c_emp.post("/settings/limits", data={"limit_food": "1"}).headers["location"] == "/login"

    # --- approve -> the employee is notified --------------------------------
    c_boss.post(f"/bills/{bill.id}/decide", data={"decision": "approved"})
    assert bills()[0].status == "approved"
    assert any("approved" in m for m in unread(emp))
    # shown in the bell at the top right of every page, not as a dashboard panel
    for path in ("/dashboard", "/upload", "/profile"):
        assert '<span class="bell-count">1</span>' in c_emp.get(path).text
    r = c_emp.post("/notifications/read", data={"next": "/upload"})
    assert r.headers["location"] == "/upload" and unread(emp) == []
    # read notifications stay in the dropdown (greyed), only the red number goes
    page_now = c_emp.get("/dashboard").text
    assert "bell-count" not in page_now and 'class="unread"' not in page_now
    assert 'class="read"' in page_now and "was approved by Boss" in page_now
    assert "No notifications yet." in c_other.get("/dashboard").text
    assert c_emp.post("/notifications/read",
                      data={"next": "//evil.example"}).headers["location"] == "/dashboard"

    # --- a manager cannot approve their own bill -----------------------------
    r = upload(c_boss, 30, "product price 200 order id MG777")
    c_boss.post(r.headers["location"], data={"action": "save", "amount": "200", "currency": "INR",
                                             "category": "product", "order_id": "X1", "vendor": "Shop", "bill_date": "19-Jun-2026"})
    own = bills()[1]
    assert "another manager must decide" in c_boss.get("/dashboard").text
    c_boss.post(f"/bills/{own.id}/decide", data={"decision": "approved"})
    assert bills()[1].status == "pending"
    # the second manager rejects it -> the first manager is told and can re-apply
    c_boss2.post(f"/bills/{own.id}/decide", data={"decision": "rejected", "note": "no receipt"})
    assert bills()[1].status == "rejected"
    assert any("rejected" in m and "no receipt" in m for m in unread(boss))
    assert f'action="/bills/{own.id}/reapply"' in c_boss.get("/dashboard").text
    assert f'action="/bills/{own.id}/reapply"' not in c_boss2.get("/dashboard").text
    c_boss.post(f"/bills/{own.id}/reapply")
    assert bills()[1].status == "pending" and bills()[1].decision_note is None
    assert any("re-applied" in m for m in unread(boss2))
    c_boss.post(f"/bills/{own.id}/decide", data={"decision": "approved"})   # still not their own
    assert bills()[1].status == "pending"
    c_boss2.post(f"/bills/{own.id}/decide", data={"decision": "approved"})
    assert bills()[1].status == "approved"

    # --- dashboard shows only the head-count + names; managing is its own page
    dash = c_boss.get("/dashboard").text
    assert "<b>2</b> employees work with us" in dash and "Emp" in dash
    assert "Deactivate</button>" not in dash and 'href="/employees"' in dash
    manage = c_boss.get("/employees").text
    assert "Deactivate</button>" in manage and emp.email in manage
    assert c_emp.get("/employees").headers["location"] == "/login"     # managers only

    # --- password reset ------------------------------------------------------
    assert c_emp.post(f"/employees/{emp.id}/reset-password").headers["location"] == "/login"

    def emp_row():
        db = SessionLocal()
        row = db.query(User).filter(User.id == emp.id).first()
        db.close()
        return row

    # without a "Forgot password?" request the manager cannot reset anything
    assert "Reset password</button>" not in c_boss.get("/employees").text
    old_hash = emp_row().password_hash
    c_boss.post(f"/employees/{emp.id}/reset-password")
    assert "has not asked for a password reset" in c_boss.get("/employees").text
    assert emp_row().password_hash == old_hash

    # the employee asks; an unknown email gets the very same answer
    anon = TestClient(main.app, follow_redirects=False)
    known = anon.post("/forgot-password", data={"email": emp.email}).text
    unknown = anon.post("/forgot-password", data={"email": "nobody@test.local"}).text
    assert "your manager has" in known and known == unknown
    assert emp_row().password_reset_requested_at is not None
    assert any("forgot their password" in m for m in unread(boss))
    page = c_boss.get("/employees").text
    assert "password reset requested" in page and "Reset password</button>" in page

    # the manager can dismiss it (password untouched) ...
    c_boss.post(f"/employees/{emp.id}/reset-password", data={"action": "dismiss"})
    assert emp_row().password_reset_requested_at is None and emp_row().password_hash == old_hash
    c_boss.get("/employees")   # show + clear the one-time message
    # ... or, after a new request, reset it
    anon.post("/forgot-password", data={"email": emp.email})
    c_boss.post(f"/employees/{emp.id}/reset-password", data={"action": "reset"})
    assert emp_row().password_reset_requested_at is None
    note = c_boss.get("/employees").text
    temp = re.search(r"Temporary password for Emp \(EMP-\d+\): (\S+)", note).group(1)
    old = TestClient(main.app, follow_redirects=False)
    assert old.post("/login", data={"email": emp.email, "password": PASSWORD}).status_code == 200
    fresh = TestClient(main.app, follow_redirects=False)
    r = fresh.post("/login", data={"email": emp.email, "password": temp})
    assert r.headers["location"] == "/profile"
    assert fresh.get("/dashboard").headers["location"] == "/profile"   # must change first
    fresh.post("/profile", data={"name": "Emp", "current_password": temp,
                                 "password": "brand-new-pass", "confirm_password": "brand-new-pass"})
    assert fresh.get("/dashboard").status_code == 200


def test_sole_manager_can_decide_own_bill():
    """With no other active manager, a manager may approve their own bill
    (nobody else could). As soon as another manager exists, they may not."""
    db = SessionLocal()
    db.query(User).filter(User.role == "manager").update({"is_active": False})
    db.commit()
    db.close()
    solo = make_user("Solo", "manager")
    c = login(solo)
    r = upload(c, 77, "product price 310 order id SOLO1")
    c.post(r.headers["location"], data={"action": "save", "amount": "310", "currency": "INR",
                                        "category": "product", "order_id": "X1", "vendor": "Shop", "bill_date": "20-Jun-2026"})
    db = SessionLocal()
    bill_id = db.query(Bill.id).filter(Bill.uploader_id == solo.id).scalar()
    db.close()
    page = c.get("/dashboard").text
    assert "another manager must decide" not in page
    assert f'action="/bills/{bill_id}/decide"' in page

    def status():
        db = SessionLocal()
        value = db.query(Bill.status).filter(Bill.id == bill_id).scalar()
        db.close()
        return value

    c.post(f"/bills/{bill_id}/decide", data={"decision": "approved"})
    assert status() == "approved"
    assert "(own bill)" in c.get("/dashboard").text

    # a second manager joins -> own bills need the other manager again
    make_user("Partner", "manager")
    r = upload(c, 78, "product price 320 order id SOLO2")
    c.post(r.headers["location"], data={"action": "save", "amount": "320", "currency": "INR",
                                        "category": "product", "order_id": "X1", "vendor": "Shop", "bill_date": "21-Jun-2026"})
    assert "another manager must decide" in c.get("/dashboard").text


def test_password_change_errors_show_under_the_right_box():
    user = make_user("Pwuser", "employee")
    c = login(user)

    def error_for(field: str, **form) -> str:
        page = c.post("/profile", data={"name": "Pwuser", **form}).text
        m = re.search(rf'class="field-err" data-for="{field}"\s*>([^<]*)<', page)
        return m.group(1) if m else ""

    assert "incorrect" in error_for("current_password", current_password="wrong",
                                    password="long-enough-1", confirm_password="long-enough-1")
    assert "at least 8" in error_for("password", current_password=PASSWORD,
                                     password="short", confirm_password="short")
    assert "does not match" in error_for("confirm_password", current_password=PASSWORD,
                                         password="long-enough-1", confirm_password="different-1")
    # a correct change shows no field errors
    page = c.post("/profile", data={"name": "Pwuser", "current_password": PASSWORD,
                                    "password": "long-enough-1", "confirm_password": "long-enough-1"}).text
    assert "Password changed successfully" in page and 'class="has-err"' not in page


def test_bills_table_is_paged():
    owner = make_user("Pager", "employee")
    db = SessionLocal()
    for i in range(23):
        db.add(Bill(bill_code=f"PG-{i:03d}", uploader_id=owner.id, file_name="x.png",
                    file_path=f"pg{i}.png", file_hash=f"pg-hash-{i}", fingerprint=f"pg-fp-{i}",
                    amount=10.0 + i, currency="INR", category="food" if i < 12 else "bus",
                    bill_date="01-Jun-2026", status="pending"))
    db.commit()
    db.close()
    c = login(owner)

    def codes(url: str) -> list[str]:
        return re.findall(r">(PG-\d{3})</a>", c.get(url).text)

    per = config.BILLS_PER_PAGE                      # 5
    last = -(-23 // per)                             # number of pages
    assert len(codes("/dashboard")) == per
    assert len(codes("/dashboard?page=2")) == per
    assert len(codes(f"/dashboard?page={last}")) == 23 - per * (last - 1)
    assert codes("/dashboard?page=99") == codes(f"/dashboard?page={last}")   # past the end -> last page
    every = [code for n in range(1, last + 1) for code in codes(f"/dashboard?page={n}")]
    assert len(every) == 23 and len(set(every)) == 23
    page1 = c.get("/dashboard").text
    assert f"Showing 1–{per} of 23 bills" in page1 and 'href="/dashboard?page=2#bills"' in page1
    # filters are kept in the page links, and the cards still count every bill
    food = c.get("/dashboard?category=food").text
    assert f"Showing 1–{per} of 12 bills" in food and "category=food&amp;page=2#bills" in food
    assert len(codes("/dashboard?category=food&page=3")) == 12 - 2 * per
    # the export is not paged: it contains all of them
    assert c.get("/bills/export.csv").text.count("PG-") == 23


def test_manager_manages_bill_types():
    boss, emp = make_user("TypeBoss", "manager"), make_user("TypeEmp", "employee")
    c_boss, c_emp = login(boss), login(emp)
    add = lambda name: c_boss.post("/bill-types", data={"name": name})
    rename = lambda old, new: c_boss.post("/bill-types/rename", data={"name": old, "new_name": new})
    remove = lambda name: c_boss.post("/bill-types/remove", data={"name": name})

    # only a manager has the page, and it is not part of the upload page
    assert c_emp.get("/bill-types").headers["location"] == "/login"
    c_emp.post("/bill-types", data={"name": "Sneaky"})
    c_emp.post("/bill-types/rename", data={"name": "hotel", "new_name": "hacked"})
    c_emp.post("/bill-types/remove", data={"name": "hotel"})
    assert "sneaky" not in main.bill_types() and "hotel" in main.bill_types()
    assert 'action="/bill-types"' not in c_emp.get("/upload").text

    # empty, odd and already-existing names are refused with a message
    assert "Please enter a name" in add("  ").text
    assert "letters, numbers" in add("<b>").text
    assert "already a bill type" in add("FOOD").text
    assert add("  Taxi ").status_code == 303 and main.bill_types()[-2:] == ["taxi", "other"]

    # an employee can now file a bill under it (picked from the description too)
    r = upload(c_emp, 91, "taxi to the airport price 300 order id TX1")
    assert re.search(r'<option value=\"taxi\"[^>]* selected>', c_emp.get(r.headers["location"]).text)
    c_emp.post(r.headers["location"], data={"action": "save", "amount": "300", "currency": "INR",
                                            "category": "taxi", "order_id": "TX1", "vendor": "Cab",
                                            "bill_date": "22-Jun-2026"})
    assert bills()[-1].category == "taxi"

    # rename: never to nothing or to another type's name; the bills follow
    assert "Please enter a name" in rename("taxi", " ").text
    assert "already a bill type" in rename("taxi", "Hotel").text
    assert rename("taxi", "Cab ride").status_code == 303
    assert "taxi" not in main.bill_types() and bills()[-1].category == "cab ride"

    # a built-in type can be renamed too, and the scan still finds it
    rename("food", "meals")
    assert main.bill_type_for("food") == "meals" and all(b.category != "food" for b in bills())
    r = upload(c_emp, 92, "food lunch for 2 people price 80 order id ML1")
    page = c_emp.get(r.headers["location"]).text
    assert re.search(r'<option value=\"meals\"[^>]* selected>', page)
    r2 = c_emp.post(r.headers["location"], data={"action": "save", "amount": "80", "currency": "INR",
                                                 "category": "meals", "order_id": "ML1", "vendor": "Cafe",
                                                 "bill_date": "22-Jun-2026", "food_share_count": ""})
    # "Shared by" left empty is saved as 1 person; 0 is refused
    assert r2.status_code == 303 and bills()[-1].food_share_count == 1
    r = upload(c_emp, 93, "taxi price 60 order id ZR1")
    assert 'name="food_share_count" value="1"' in c_emp.get(r.headers["location"]).text
    r3 = c_emp.post(r.headers["location"], data={"action": "save", "amount": "60", "currency": "INR",
                                                 "category": "other", "order_id": "ZR1", "vendor": "Cab",
                                                 "bill_date": "22-Jun-2026", "food_share_count": "0"})
    assert "at least 1 person" in r3.text
    c_emp.post(r.headers["location"], data={"action": "cancel"})
    rename("meals", "food")

    # the manager chooses the icon shown for a type (only ones from the list)
    icon_of = lambda name: next(r for r in main._bill_types_ctx(SessionLocal(), boss)["rows"]
                                if r["name"] == name)["icon"]
    assert icon_of("cab ride") == "🏷️" and icon_of("food") == "🍽️"
    c_boss.post("/bill-types/rename", data={"name": "cab ride", "new_name": "Cab ride", "icon": "🚕"})
    c_boss.post("/bill-types/rename", data={"name": "food", "new_name": "food", "icon": "<script>"})
    assert icon_of("cab ride") == "🚕" and icon_of("food") == "🍽️"
    c_boss.post("/bill-types", data={"name": "Parking", "icon": "🅿️"})
    assert icon_of("parking") == "🅿️" and "🅿️" in c_boss.get("/bill-types").text
    remove("parking")

    # delete: any unused type, built-in or added — but not one that bills use
    remove("cab ride")
    assert "cab ride" in main.bill_types()
    add("Courier")
    remove("courier")
    remove("hotel")
    assert "courier" not in main.bill_types() and "hotel" not in main.bill_types()

    # the list can never become empty
    main.set_bill_type_rows([{"name": "only", "base": None}])
    remove("only")
    assert main.bill_types() == ["only"]
    assert "disabled" in c_boss.get("/bill-types").text
    main.set_bill_type_rows([{"name": c, "base": c} for c in config.EXPENSE_CATEGORIES])
