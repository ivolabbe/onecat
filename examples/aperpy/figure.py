"""Detections and completeness of aperpy's chi-mean method and of onecat on a mock field with known sources (run.py:
the chi-mean and inside runs), both through aperpy (build_detection.py, source_extract.py).

usage: python figure.py <mock dir> <chi-mean run dir> <onecat run dir> <out.png>
"""
import sys
from itertools import pairwise
from pathlib import Path

import matplotlib
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MATCH_PX = 3.0


def matched(det: Table, truth: Table) -> tuple[np.ndarray, int]:
    """(truth detected: bool per truth source, detections without a truth source within MATCH_PX)."""
    d, _ = cKDTree(np.c_[det["x"], det["y"]]).query(np.c_[truth["x"], truth["y"]])
    hit = d < MATCH_PX
    dt, _ = cKDTree(np.c_[truth["x"], truth["y"]]).query(np.c_[det["x"], det["y"]])
    return hit, int(np.sum(dt >= MATCH_PX))


def completeness(hit: np.ndarray, truth: Table, bins: np.ndarray) -> list[float]:
    """Fraction of the truth sources detected in each F444W magnitude bin."""
    mag = np.asarray(truth["mag_f444w"])
    return [hit[(mag >= a) & (mag < b)].mean() if np.any((mag >= a) & (mag < b)) else np.nan for a, b in pairwise(bins)]


def equal_false_cut(det: Table, truth: Table, n_false: int) -> float:
    """The lowest det_peak at which onecat's catalog has at most n_false detections without a truth source."""
    dt, _ = cKDTree(np.c_[truth["x"], truth["y"]]).query(np.c_[det["x"], det["y"]])
    peak = np.asarray(det["det_peak"])
    for t in np.sort(peak):
        if np.sum((peak >= t) & (dt >= MATCH_PX)) <= n_false:
            return float(t)
    return float(peak.max())


def main(mock: Path, chi: Path, one: Path, out: Path) -> None:
    truth = Table.read(mock / "truth.fits")
    img = fits.getdata(mock / "uds_f444w_sci.fits")
    p_astro = Table.read(next((one / "catalogs").glob("*_onecat/*_purity.ecsv"))).meta["p_astro"]
    runs = {"aperpy chi-mean (thresh 1.2)": (chi, "#4C72B0", "o"), f"onecat (p_astro {p_astro:g})": (one, "#DD8452", "s")}
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1, 1.1]})
    lo, hi = np.nanpercentile(img, [20, 98.5])
    ax0.imshow(img, origin="lower", cmap="Greys", vmin=lo, vmax=hi)
    bins = np.arange(22, 31.01, 1.0)
    mid = 0.5 * (bins[1:] + bins[:-1])
    false = {}
    for label, (run, color, marker) in runs.items():
        det = Table.read(next((run / "catalogs").glob("*/f444w/*_DET_CATALOG.fits")))
        hit, false[run] = matched(det, truth)
        ax0.scatter(det["x"], det["y"], s=60 if marker == "o" else 30, facecolors="none", edgecolors=color, marker=marker,
                    lw=1.2, label=f"{label}: {len(det)} detections, {false[run]} without a source")
        ax1.plot(mid, completeness(hit, truth, bins), "-", marker=marker, color=color,
                 label=f"{label}: {hit.sum()} of {len(truth)} found, {false[run]} false")
    # onecat cut to chi-mean's number of detections without a source: completeness at an equal false count
    det = Table.read(next((one / "catalogs").glob("*/f444w/*_DET_CATALOG.fits")))
    cut = equal_false_cut(det, truth, false[chi])
    hit, n_false = matched(det[np.asarray(det["det_peak"]) >= cut], truth)
    ax1.plot(mid, completeness(hit, truth, bins), "--", marker="s", mfc="none", color="#DD8452",
             label=f"onecat at G >= {cut:.2f} (chi-mean's false count): {hit.sum()} found, {n_false} false")
    ax0.set(xticks=[], yticks=[], title="mock F444W, detections")
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8, frameon=False)
    ax1.set(xlabel="F444W magnitude of the mock source (AB)", ylabel="fraction detected", ylim=(-0.02, 1.02),
            title=f"completeness (match within {MATCH_PX:.0f} px)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:5]))
