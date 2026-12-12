"""Completeness at equal purity on the real noise, after the run: every image re-thresholded to the same number of
detections on the negated data (v22 and later; light, runs on a login node).

The driver calibrates every detection image to the same number of detections in its white-noise image. White noise has
no band correlations, so images that weight the bands differently end at different false-detection counts on the real
noise (the negated data). Here each image's threshold is raised to t_k, the lowest threshold at or above its run
threshold with at most `target` detections in the negated data; target defaults to the smallest negated count among
the compared images at their run thresholds, so no image has to be lowered (detections below the run threshold are not
recorded). An image already below the target keeps its run threshold and is marked "own".

Counts at t_k: rows of the section catalogs (cat_<image>_<data|negated>.fits of the flat_fnu job, saved with
MM_SAVE_SECTION) with cpeak >= t_k. An injection is recovered at t_k if the nearest detection in its window is within
2.5 px and its cpeak >= t_k (injections_<class>.fits). Both ignore that SEP would deblend a little differently at a
higher threshold.

Usage: python equal_negated.py <run dir, e.g. $B/v22/acf/data> [<out dir>] [--images a,b,c] [--target N]
Writes equal_negated.json and equal_negated.png into the out dir (default: the run dir).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import curve_fit

log = logging.getLogger("equal_negated")
DEFAULT_IMAGES = ("max_matched", "max_matched_native", "lang_union", "lang_weighted", "lang_bayes", "lang_union_prof",
                  "lang_union_corr")
MATCH_PX = 2.5


def m50(mags: np.ndarray, comp: np.ndarray) -> float | None:
    """50% point of a logistic fit of completeness against magnitude (None outside the range)."""
    f = lambda m, m0, w: 1.0 / (1.0 + np.exp((m - m0) / w))
    try:
        (m0, _), _ = curve_fit(f, mags, comp, p0=(float(np.median(mags)), 0.3), maxfev=10000)
    except RuntimeError:
        return None
    return round(float(m0), 3) if mags.min() <= m0 <= mags.max() else None


def threshold_at(cpeaks: np.ndarray, t_run: float, target: int) -> float:
    """Lowest t >= t_run with at most target values >= t."""
    c = np.sort(cpeaks[cpeaks >= t_run])[::-1]
    if len(c) <= target:
        return t_run
    return float(np.nextafter(c[target], np.inf))          # just above the (target + 1)-th largest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--images", default=",".join(DEFAULT_IMAGES))
    ap.add_argument("--target", type=int, default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run = Path(a.run)
    out = Path(a.out) if a.out else run
    out.mkdir(parents=True, exist_ok=True)
    sec = run / "flat_fnu" / "section"
    res0 = json.loads((run / "flat_fnu" / "results.json").read_text())
    t_run = res0["thresholds"]["equal_purity"]
    images = [k for k in a.images.split(",") if (sec / f"cat_{k}_negated.fits").exists()]
    neg = {k: np.asarray(Table.read(sec / f"cat_{k}_negated.fits")["cpeak"], float) for k in images}
    dat = {k: np.asarray(Table.read(sec / f"cat_{k}_data.fits")["cpeak"], float) for k in images}
    n_run = {k: int((neg[k] >= t_run[k]).sum()) for k in images}
    target = a.target if a.target is not None else min(n_run.values())
    thr = {k: threshold_at(neg[k], t_run[k], target) for k in images}
    summary = {k: {"run_threshold": round(t_run[k], 4), "threshold": round(thr[k], 4),
                   "own": bool(n_run[k] <= target and thr[k] == t_run[k] and n_run[k] < target),
                   "negated_at_run": n_run[k], "negated": int((neg[k] >= thr[k]).sum()),
                   "data": int((dat[k] >= thr[k]).sum()),
                   "faint_false_fraction": round(float(((neg[k] >= thr[k]) & (neg[k] < 2 * thr[k])).sum()
                                                       / max(((dat[k] >= thr[k]) & (dat[k] < 2 * thr[k])).sum(), 1)), 4)}
               for k in images}
    log.info("target %d negated detections per section: %s", target, summary)
    classes = {}
    for f in sorted(run.glob("*/injections_*.fits")):
        t = Table.read(f)
        name = f.stem.replace("injections_", "")
        mags = np.unique(np.asarray(t["mag"], float))
        comp = {}
        for k in images:
            hit = (np.asarray(t[f"{k}_dist"], float) < MATCH_PX) & (np.asarray(t[f"{k}_cpeak"], float) >= thr[k])
            comp[k] = [float(hit[np.asarray(t["mag"]) == m].mean()) for m in mags]
        classes[name] = {"mags": mags.tolist(), "completeness": comp,
                         "m50": {k: m50(mags, np.array(v)) for k, v in comp.items()}}
        ref = classes[name]["m50"].get("max_matched_native")
        log.info("%s: m50 %s", name, {k: (v, None if (v is None or ref is None) else round(v - ref, 3))
                                      for k, v in classes[name]["m50"].items()})
    (out / "equal_negated.json").write_text(json.dumps({"target_negated_per_section": target, "images": summary,
                                                        "classes": classes, "match_px": MATCH_PX}, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(classes)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.8), squeeze=False)
    for ax, (name, c) in zip(axes[0], classes.items()):
        for k in images:
            lab = f"{k}: m50 {c['m50'][k]}" + (" (own threshold)" if summary[k]["own"] else "")
            ax.plot(c["mags"], 100 * np.array(c["completeness"][k]), lw=2, label=lab)
        ax.axhline(50, color="0.6", lw=0.8)
        ax.set_title(name)
        ax.set_xlabel("AB magnitude of the class's normalization band")
        ax.set_ylabel("completeness (%)")
        ax.legend(frameon=False, fontsize=6)
    fig.suptitle(f"equal purity on the negated data: {target} negated detections per section", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "equal_negated.png", dpi=120)
    log.info("wrote %s", out / "equal_negated.json")


if __name__ == "__main__":
    main()
