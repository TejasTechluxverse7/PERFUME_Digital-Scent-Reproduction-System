"""Ensure pytest and ML libraries keep all temp/cache directories inside the project."""

from __future__ import annotations

import tempfile

from digital_scent.config import LOCAL_TEMP_DIR, configure_local_runtime_dirs

configure_local_runtime_dirs()
tempfile.tempdir = str(LOCAL_TEMP_DIR)
