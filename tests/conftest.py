# Copyright (c) 2026 arth-patel
# Licensed under the MIT License. See the LICENSE file in the project root.
# This notice must be kept in all copies of this file.
"""Test setup: every test runs against a throw-away SQLite database and a
temporary uploads folder, so the real `billstore` database and the real
uploads are never touched. This must run before the app is imported."""
import os
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="billbook-tests-"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP / 'test.db').as_posix()}"
os.environ["UPLOAD_DIR"] = str(_TMP / "uploads")
os.environ["SECRET_KEY"] = "test-only-secret-key"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402

config.AI_ENABLED = False   # no OCR model in tests: details come from the description
