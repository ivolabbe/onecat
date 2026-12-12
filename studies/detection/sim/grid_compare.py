"""Two runs of the detection-strategies grid that differ in one setting (v20: the max-matched noise treatment),
compared from their per-injection records: the m50 of every scheme and class in run B minus run A, on the injection
positions the two runs share, and the catalog quality of run B.

The empty positions of a run on the data follow from its own max-matched segmentation map, so a few differ between
runs (v20: 6 of 220); on the shared positions a scheme that the setting does not touch has the same m50 in both runs
(the catalog and random classes draw their SEDs in position order, so they keep a scatter of up to 0.03 mag).

Usage: python grid_compare.py <run A> <run B> <label A> <label B> [schemes not valid in the mock of run B, comma list]
Reads <run>/{data,mock}/<class>/injections_<class>.fits and <run B>/tables/grid_tables.json (grid_tables.py first).
Writes compare.json and compare.html into <run A>/tables; grid_tables.py puts compare.html below its own tables, so
run it again on run A afterwards.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from grid_tables import CLASSES, QA_COLS, R_MATCH, ROWS, depth_table, qa_table
from maxmatched_injection import m50_of

log = logging.getLogger("grid_compare")


def m50_shared(a: Table, b: Table) -> tuple[dict[str, float | None], int]:
    """m50 of run B minus run A (mag, + deeper in B) per scheme on the positions both runs injected at, and their number."""
    pos = [set(zip(np.asarray(t["x"]).tolist(), np.asarray(t["y"]).tolist())) for t in (a, b)]
    shared = pos[0] & pos[1]
    m50 = []
    for t in (a, b):
        t = t[[p in shared for p in zip(np.asarray(t["x"]).tolist(), np.asarray(t["y"]).tolist())]]
        mags = np.unique(np.asarray(t["mag"], float))
        m50.append({k: m50_of(mags, [float(np.mean(np.asarray(t[f"{k}_dist"], float)[t["mag"] == m] < R_MATCH)) for m in mags])["m50"]
                    for k in ROWS if f"{k}_dist" in t.colnames})
    diff = {k: (round(m50[1][k] - m50[0][k], 3) if m50[0][k] is not None and m50[1].get(k) is not None else None)
            for k in m50[0] if k in m50[1]}
    return diff, len(shared)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_a, run_b, lab_a, lab_b = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    invalid_mock = [k for k in (sys.argv[5].split(",") if len(sys.argv) > 5 else []) if k]
    diff, n_shared = {}, {}
    for kind in ("data", "mock"):
        diff[kind], n_shared[kind] = {}, {}
        for c in CLASSES:
            fa, fb = (r / kind / c / f"injections_{c}.fits" for r in (run_a, run_b))
            if fa.exists() and fb.exists():
                diff[kind][c], n_shared[kind][c] = m50_shared(Table.read(fa), Table.read(fb))
        log.info("%s: shared positions per class %s", kind, n_shared[kind])
    for c in diff["mock"]:
        for k in invalid_mock:
            diff["mock"][c][k] = None
    rb = json.loads((run_b / "tables" / "grid_tables.json").read_text())
    out = run_a / "tables"
    out.mkdir(exist_ok=True)
    (out / "compare.json").write_text(json.dumps({"a": lab_a, "b": lab_b, "m50_b_minus_a": diff, "shared_positions": n_shared,
                                                  "not_valid_in_mock": invalid_mock}, indent=1))
    nd = sorted(set(n_shared["data"].values()))
    na = (f" Not valid in this mock (see the findings): {', '.join(ROWS[k] for k in invalid_mock)}." if invalid_mock else "")
    shown = {kind: {c: {k: (None if v is None else round(v, 2)) for k, v in d.items()} for c, d in diff[kind].items()}
             for kind in diff}                                      # two decimals, as the other depth tables
    html = f"""<h2>5. Depth on the UDS images, {lab_b} minus {lab_a}</h2>
{depth_table(shown["data"], {})}
<p class="cap">m50 of each scheme with {lab_b} minus its m50 with {lab_a} (mag, + deeper with {lab_b}), each at its own equal-purity threshold, on the {"–".join(str(n) for n in nd)} injection positions the two runs share (each run takes its empty positions from its own max-matched segmentation map). Schemes that do not use the PSF-matched rms are the same image in both runs and differ by 0, except in the catalog and random classes, which draw their SEDs in position order and so keep a scatter of up to 0.03&nbsp;mag.</p>
<h2>6. Depth in white noise, {lab_b} minus {lab_a}</h2>
{depth_table(shown["mock"], {})}
<p class="cap">As table 5 for the white-noise mock (the same positions and noise draws in both runs).{na}</p>
<h2>7. Catalog quality on the UDS images, {lab_b}</h2>
{qa_table(rb["data"]["quality"], list(QA_COLS))}
<p class="cap">As table 3, for the run with {lab_b}.</p>"""
    (out / "compare.html").write_text(html)
    log.info("wrote %s", out / "compare.html")


if __name__ == "__main__":
    main()
