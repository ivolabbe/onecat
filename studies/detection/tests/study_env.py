"""Study test paths: the study scripts (sim/, analytic/) on sys.path, and where aperpy's max-matched branch is
(MM_APERPY, default ~/code/aperpy-maxmatched/src): only the onecat-aperpy comparison needs it, and skips without it."""
from __future__ import annotations

import os
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
APERPY = Path(os.environ.get("MM_APERPY", str(Path.home() / "code/aperpy-maxmatched/src")))
os.environ["MM_APERPY"] = str(APERPY)
for sub in ("sim", "analytic"):
    if str(STUDY / sub) not in sys.path:
        sys.path.insert(0, str(STUDY / sub))


def onecat_mocks():
    """onecat's mock bands (tests/conftest.py of the package), loaded by path: both files are named conftest."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("onecat_test_mocks", STUDY.parents[1] / "tests" / "conftest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
