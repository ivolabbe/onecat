"""Lang & Hogg (2026) figures on the UDS section: what each detection method finds that another one misses.

Methods (as in their Figs. 13-15): the chi-mean smoothed first (chi_smooth, their chi^2 on detection maps), the
positive chi-mean smoothed first (chi_pos, their chi^2_+), the exact-filter union over the bank (lang_union, their SED
union) and the exact-filter Bayesian mixture (lang_bayes, their SED Bayes). Each at its run threshold, equal false
detections on the calibration noise (10 per section; their comparison: equal false-positive count on noise).

A source "detected by A, not by B": a detection of A where B's map stays below B's threshold at the detection's pixel
(the maximum over the 3 x 3 pixels around its centroid), whatever B's deblending (their Sect. 6.5).

Figures (PNG, in the out dir):
    galleries.png        4 x 4 grid of RGB stamp sheets (their Fig. 13); column: detected by; row: not detected by;
                         diagonal: all detections of the method. Each sheet: the brightest 18 (top) and faintest 18
                         (bottom) by the peak of the detecting method.
    colors.png           the same grid as color-color plots (their Fig. 14), F150W-F277W against F277W-F444W from the
                         8 px aperture fluxes of the PSF-matched bands.
    median_stacks.png    median RGB stamp of each cell (their Fig. 15).
    false_colors.png     colors of the detections in the negated data (their Fig. 8).
    by_template.png      the brightest sources won by each template of the native max-matched image (their Fig. 10).
RGB: R = F410M + F444W, G = F277W + F356W, B = F150W + F200W (native bands), smoothed with a 1 px Gaussian for display,
one arcsinh stretch (6 sigma of the smoothed blank sky; off-diagonal sheets 3 sigma).

Usage (OzStar login node; memory-mapped section arrays):
    python uds_figures.py <section dir with det_*.fits, cat_*.fits> <band cache with <band>_sci.npy> <out dir>
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.visualization import make_lupton_rgb
from scipy.ndimage import gaussian_filter, maximum_filter

log = logging.getLogger("uds_figures")
METHODS = ("chi_smooth", "chi_pos", "lang_union", "lang_bayes")
LABELS = {"chi_smooth": "chi-squared (chi_smooth)", "chi_pos": "chi-positive (chi_pos)",
          "lang_union": "SED union (exact filter)", "lang_bayes": "SED Bayes (exact filter)"}
STAMP, NSHOW = 25, 18
RGB_BANDS = {"r": ("f410m", "f444w"), "g": ("f277w", "f356w"), "b": ("f150w", "f200w")}


def load_rgb(cache: Path) -> dict[str, list[np.ndarray]]:
    return {c: [np.load(cache / f"{b}_sci.npy", mmap_mode="r") for b in bs] for c, bs in RGB_BANDS.items()}


def stamp(rgb: dict, x: float, y: float) -> np.ndarray:
    """(3, STAMP, STAMP) band sums around (x, y); zeros outside the section."""
    h = STAMP // 2
    iy, ix = int(np.rint(y)), int(np.rint(x))
    out = np.zeros((3, STAMP, STAMP), np.float32)
    ny, nx = rgb["r"][0].shape
    y0, y1, x0, x1 = max(0, iy - h), min(ny, iy + h + 1), max(0, ix - h), min(nx, ix + h + 1)
    for k, c in enumerate("rgb"):
        out[k, y0 - (iy - h):y1 - (iy - h), x0 - (ix - h):x1 - (ix - h)] = sum(np.asarray(a[y0:y1, x0:x1]) for a in rgb[c])
    return gaussian_filter(out, (0, 1.0, 1.0))                  # display only: a 1 px Gaussian brings out faint sources


def to_rgb(s: np.ndarray, stretch: float) -> np.ndarray:
    return make_lupton_rgb(s[0], s[1], s[2], minimum=-0.5 * stretch, stretch=stretch, Q=8)


def sheet(stamps: list[np.ndarray], stretch: float, ncol: int = 6) -> np.ndarray:
    """Bright block (first NSHOW) over faint block (last NSHOW), 6 stamps per row, a white line between."""
    def block(ss: list[np.ndarray]) -> np.ndarray:
        rows = int(np.ceil(NSHOW / ncol))
        img = np.zeros((rows * STAMP, ncol * STAMP, 3), np.uint8)
        for i, s in enumerate(ss[:NSHOW]):
            r, c = divmod(i, ncol)
            img[r * STAMP:(r + 1) * STAMP, c * STAMP:(c + 1) * STAMP] = to_rgb(s, stretch)[::-1]   # north up
        return img
    bright, faint = block(stamps[:NSHOW]), block(stamps[-NSHOW:] if len(stamps) > NSHOW else [])
    return np.vstack([bright, np.full((2, bright.shape[1], 3), 255, np.uint8), faint])


def colors(t: Table) -> tuple[np.ndarray, np.ndarray]:
    """F150W - F277W and F277W - F444W (AB mag) from the aperture fluxes; clipped to the plot range."""
    f150, f277, f444 = (np.asarray(t[f"f_{b}"], float) for b in ("f150w", "f277w", "f444w"))
    with np.errstate(divide="ignore", invalid="ignore"):
        c1 = -2.5 * np.log10(f150 / f277)
        c2 = -2.5 * np.log10(f277 / f444)
    c1 = np.clip(np.where(np.isfinite(c1), c1, np.where(f150 <= 0, 3.0, -1.5)), -1.5, 3.0)
    c2 = np.clip(np.where(np.isfinite(c2), c2, np.where(f277 <= 0, 3.0, -1.5)), -1.5, 3.0)
    return c1, c2


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sec, cache, out = (Path(a) for a in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cats = {m: Table.read(sec / f"cat_{m}_data.fits") for m in METHODS}
    for m, t in cats.items():
        t.sort("cpeak", reverse=True)
    above = {}                                                   # 3 x 3 maximum of each map at the detections
    for m in METHODS:
        img = fits.getdata(sec / f"det_{m}.fits", memmap=True)
        above[m] = (maximum_filter(np.asarray(img, np.float32), size=3), float(cats[m].meta["THRESH"]))
        del img
    rgb = load_rgb(cache)
    blank = np.concatenate([stamp(rgb, x, y)[2].ravel() for x, y in zip(*np.random.default_rng(1).integers(500, 7600, (2, 200)))])
    sig = 1.4826 * np.median(np.abs(blank - np.median(blank)))
    stretch = 6 * sig
    sets, summary = {}, {"thresholds": {m: float(cats[m].meta["THRESH"]) for m in METHODS}, "cells": {},
                         "test": "the other map below its threshold at the 3 x 3 maximum around the centroid"}
    for c in METHODS:                                            # detected by c
        for r in METHODS:                                        # not detected by r
            t = cats[c]
            if r == c:
                sel = np.ones(len(t), bool)
            else:
                mx, thr = above[r]
                iy = np.clip(np.rint(np.asarray(t["y"], float)).astype(int), 0, mx.shape[0] - 1)
                ix = np.clip(np.rint(np.asarray(t["x"], float)).astype(int), 0, mx.shape[1] - 1)
                sel = mx[iy, ix] < thr
            sets[(r, c)] = t[sel]
            summary["cells"][f"detected by {c}, not by {r}" if r != c else f"all {c}"] = int(sel.sum())
    log.info("cells: %s", summary["cells"])
    n = len(METHODS)

    fig, axes = plt.subplots(n, n, figsize=(13, 14))
    med = {}
    for i, r in enumerate(METHODS):
        for j, c in enumerate(METHODS):
            t = sets[(r, c)]
            ss = [stamp(rgb, x, y) for x, y in zip(t["x"], t["y"])] if len(t) <= 40 else \
                [stamp(rgb, x, y) for x, y in zip(np.r_[t["x"][:NSHOW], t["x"][-NSHOW:]], np.r_[t["y"][:NSHOW], t["y"][-NSHOW:]])]
            ax = axes[i, j]
            st = stretch if r == c else stretch / 2                  # off-diagonal sheets: 2 times harder
            ax.imshow(sheet(ss, st), origin="upper", interpolation="nearest")   # bright block on top
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"{'all' if r == c else 'not by ' + r}: {len(t)}", fontsize=8)
            if i == 0:
                ax.text(0.5, 1.12, f"detected by\n{LABELS[c]}", transform=ax.transAxes, ha="center", va="bottom", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"not detected by\n{LABELS[r]}", fontsize=9)
            pick = np.linspace(0, len(t) - 1, min(len(t), 1500)).astype(int) if len(t) else []
            med[(r, c)] = np.median([stamp(rgb, t["x"][k], t["y"][k]) for k in pick], axis=0) if len(pick) else None
    fig.suptitle("UDS section: detected by the column's method, not by the row's (diagonal: all detections); "
                 "bright 18 on top, faint 18 below; stamps 1\" (25 px), smoothed 1 px for display", fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "galleries.png", dpi=110)

    fig, axes = plt.subplots(n, n, figsize=(12, 12), sharex=True, sharey=True)
    for i, r in enumerate(METHODS):
        for j, c in enumerate(METHODS):
            c1, c2 = colors(sets[(r, c)])
            ax = axes[i, j]
            ax.scatter(c2, c1, s=2 if r == c else 5, alpha=0.08 if r == c else 0.5, color="#257de0" if r == c else "#c0392b")
            ax.axhline(0, color="0.7", lw=0.6), ax.axvline(0, color="0.7", lw=0.6)
            ax.set_title(f"{'all ' + c if r == c else c + ', not ' + r} ({len(c1)})", fontsize=7)
            if i == n - 1:
                ax.set_xlabel("F277W - F444W (AB)")
            if j == 0:
                ax.set_ylabel("F150W - F277W (AB)")
    fig.suptitle("Colors of the sources in each cell (8 px apertures, PSF-matched; clipped at the edges)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "colors.png", dpi=110)

    fig, axes = plt.subplots(n, n, figsize=(9, 9.5))
    for i, r in enumerate(METHODS):
        for j, c in enumerate(METHODS):
            ax = axes[i, j]
            ax.set_xticks([]), ax.set_yticks([])
            if med[(r, c)] is not None:
                ax.imshow(to_rgb(med[(r, c)], stretch / 4), origin="lower", interpolation="nearest")
            ax.set_title(f"{'all ' + c if r == c else c + ' not ' + r}", fontsize=7)
    fig.suptitle("Median stamp of each cell (stretch 4 times harder than the galleries)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "median_stacks.png", dpi=110)

    fig, axes = plt.subplots(1, n, figsize=(14, 3.6), sharex=True, sharey=True)
    for ax, m in zip(axes, METHODS):
        t = Table.read(sec / f"cat_{m}_negated.fits")
        c1, c2 = colors(t)
        ax.scatter(c2, c1, s=6, alpha=0.5, color="#c0392b")
        ax.set_title(f"{LABELS[m]}: {len(t)} false", fontsize=8)
        ax.set_xlabel("F277W - F444W (AB)")
    axes[0].set_ylabel("F150W - F277W (AB)")
    fig.suptitle("Colors of the detections in the negated data (false detections), measured on the negated bands", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "false_colors.png", dpi=110)

    t = Table.read(sec / "cat_max_matched_native_data.fits")
    t.sort("cpeak", reverse=True)
    groups = {"flat": t["template"] == "flat", "sf_z7": t["template"] == "sf_z7",
              "quiescent_z3": t["template"] == "quiescent_z3", "lrd_z6": t["template"] == "lrd_z6",
              "a line": np.char.startswith(np.asarray(t["template"], str), "line_")}
    fig, axes = plt.subplots(1, len(groups), figsize=(16, 4.2))
    for ax, (g, sel) in zip(axes, groups.items()):
        tt = t[sel & (t["cpeak"] > 8)]
        ss = [stamp(rgb, x, y) for x, y in zip(tt["x"][:36], tt["y"][:36])]
        img = np.zeros((6 * STAMP, 6 * STAMP, 3), np.uint8)
        for k, s in enumerate(ss):
            rr, cc = divmod(k, 6)
            img[rr * STAMP:(rr + 1) * STAMP, cc * STAMP:(cc + 1) * STAMP] = to_rgb(s, stretch * 3)[::-1]
        ax.imshow(img, origin="upper", interpolation="nearest")                  # brightest at the top left
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"won by {g}: {int(sel.sum())}", fontsize=9)
    fig.suptitle("Brightest sources won by each template (native max-matched, peak > 8; stretch 3 times softer)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "by_template.png", dpi=110)
    summary["by_template"] = {g: int(s.sum()) for g, s in groups.items()}
    summary["rgb"] = {"bands": RGB_BANDS, "stretch": float(stretch), "blank_sigma": float(sig), "stamp_px": STAMP}
    (out / "uds_figures.json").write_text(json.dumps(summary, indent=1))
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
