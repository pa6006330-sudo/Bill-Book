# Copyright (c) 2026 arth-patel
# Licensed under the MIT License. See the LICENSE file in the project root.
# This notice must be kept in all copies of this file.
"""Smoke tests for the web app's security rules (run on the throw-away test
database set up in conftest.py — never on the real one)."""
import pytest
from fastapi.testclient import TestClient

import main

client = TestClient(main.app, follow_redirects=False)


def test_login_page_loads():
    assert client.get("/login").status_code == 200


@pytest.mark.parametrize("path", ["/dashboard", "/upload", "/profile"])
def test_pages_need_login(path):
    r = client.get(path)
    assert r.status_code == 303 and r.headers["location"] == "/login"


def test_uploads_are_not_public():
    r = client.get("/uploads/anything.png")
    assert r.status_code == 303 and r.headers["location"] == "/login"


def test_summary_api_needs_login():
    assert client.get("/api/summary").status_code == 401


def test_cross_site_post_is_blocked():
    r = client.post("/logout", headers={"origin": "http://evil.example"})
    assert r.status_code == 403


def test_same_site_post_is_allowed():
    r = client.post("/logout", headers={"origin": "http://testserver"})
    assert r.status_code == 303


def test_logout_by_link_does_not_log_out():
    assert client.get("/logout").headers["location"] == "/"


def test_wrong_password_is_rejected():
    r = client.post("/login", data={"email": "nobody@example.invalid", "password": "x"})
    assert r.status_code == 200 and "Invalid email or password" in r.text


def test_looks_like_checks_real_content():
    assert main._looks_like(b"%PDF-1.7 ...", ".pdf")
    assert not main._looks_like(b"not a pdf", ".pdf")
    assert not main._looks_like(b"not an image", ".png")
