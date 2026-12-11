"""The end-to-end example on its mock cutout: onecat detection, aperpy photometry, ABC-Kron totals, QA, completeness.

Slow (a few minutes) and needs aperpy (APERPY, default ~/code/aperpy-onecat, branch feat/onecat-detection), abckron,
photutils and regions: run with `pytest -m slow tests/test_end_to_end.py`."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APERPY = Path(os.environ.get("APERPY", Path.home() / "code/aperpy-onecat"))
NEEDS = ("abckron", "photutils", "regions", "sfdmap2", "extinction", "astroquery", "shapely", "sedpy")

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not (APERPY / "src/source_extract.py").exists(), reason="aperpy not found"),
              pytest.mark.skipif(any(importlib.util.find_spec(m) is None for m in NEEDS),
                                 reason=f"needs {', '.join(NEEDS)}")]


def test_end_to_end_on_the_mock(tmp_path):
    run = subprocess.run([sys.executable, str(ROOT / "examples/end_to_end/run.py"), str(tmp_path / "mock_data"), "--mock",
                          "--work", str(tmp_path / "work")], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    s = json.loads((tmp_path / "work/summary.json").read_text())
    assert s["onecat"]["sources"] > 50 and s["aperpy"]["rows"] == s["onecat"]["sources"]
    assert {"det_snr", "det_flag", "det_template"} <= set(s["aperpy"]["det_columns"])
    # ABC-Kron detects on its own (noise-equal) image: faint sources that only onecat finds get no total (matching)
    assert s["abckron"]["checks"] in ("ok", "failed: matching") and s["abckron"]["applied"] == "none"
    assert s["abckron"]["rows_with_tot_cor_abc"] > 50
    p = s["purity_faint_x2"]
    assert p["truth_injected"] == 254 and 0 <= p["truth_unmatched_pct"] <= 100 and p["faint_x2_entries"] > 10
    m = s["completeness_m50_ab"]
    assert m["line_f410m"]["max_matched"] > m["line_f410m"]["nircam_opt"] + 0.3   # a line SED: max-matched goes deeper
    assert all(v is not None for sed in ("flat_fnu", "line_f410m") for k, v in m[sed].items() if k != "note")
