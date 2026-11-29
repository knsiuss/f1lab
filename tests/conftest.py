# -*- coding: utf-8 -*-
"""Test-suite bootstrap.

Every test module used to start with its own ``sys.path.insert`` so that
``import analysis`` (the app's flat import style) worked. Doing it once here
means a new test file needs no preamble.

Known caveat, unchanged by this file: ``import openf1_client`` and
``from src import openf1_client`` produce **two** module objects for the same
file, so a monkeypatch on one is invisible to the other. The suite is
internally consistent today (bare imports in ``test_artifacts`` /
``test_intervals``, package imports in ``test_openf1_client``), but a test that
mixes both styles will silently patch nothing. Pick one style per file.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent

for entry in (ROOT, ROOT / "src"):
    path = str(entry)
    if path not in sys.path:
        sys.path.insert(0, path)
