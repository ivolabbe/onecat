"""Figures of the v3 segmentation tests (4096^2 UDS section, Sersic n 1, 2, 4), one panel row per n.

    PYTHONPATH=<onecat>/validation python seg_report_figures_v3.py <seg_thresh_kron dir> <seg_apertures dir> \
        <seg_uses dir> <figure dir>

kron_total.png    total flux (Kron flux / PSF encircled energy at the circularized Kron radius, aperpy's correction)
                  over the true total, against S/N, rows n, columns re
sizes.png         a / a_true, a / a_trunc (noise and deblending alone), r50 / r50 of the noiseless source, against S/N
apertures.png     0.16" aperture flux at each method's centroid over the same aperture at the true position
masks_kron.png    neighbor light in the target's Kron flux, (f - f_alone) / f_true, against separation
masks_ap.png      the same for 0.16" and 0.32" apertures, SEP rescaling and SExtractor mirror correction
templates.png     template-fit color against separation and S/N
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from psf40 import psf40

KRON, APS, USES, OUT = (Path(a) for a in sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
NS = (1.0, 2.0, 4.0)
M = [("det", "detection segment", "#222222"), ("g3", "grown 3σ", "#1f77b4"), ("g2", "grown 2σ", "#2ca02c"),
     ("g1.5", "grown 1.5σ", "#9467bd"), ("rings", "rings", "#ff7f0e"), ("psf_rings", "PSF support + rings", "#d62728")]


def nmad(x):
    x = np.asarray(x, float)
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def med(x):
    return float(np.median(x)) if len(x) else np.nan


# aperpy's point-source correction: 1 / EE of the PSF within the circularized Kron radius
p = psf40(half=45)
rr = np.hypot(*np.mgrid[:p.shape[0], :p.shape[1]] - 45)
radii = np.linspace(0.5, 45, 400)
ee = np.array([p[rr <= x].sum() for x in radii])

# 1. Kron totals
t = Table.read(KRON / "injections.ecsv")
t = t[t["detected"]]
tot = np.asarray(t["f_kron"], float) / np.interp(np.asarray(t["kr"], float), radii, ee)
tot_ideal = np.asarray(t["f_ideal"], float) / np.interp(np.asarray(t["kr_ideal"], float), radii, ee)
meth = np.asarray(t["method"])
snrs = sorted(set(t["snr"][t["snr"] >= 5]))
res = sorted(set(t["re"]))
fig, axes = plt.subplots(3, len(res), figsize=(2.6 * len(res), 7.5), sharex=True, sharey=True)
for i, n in enumerate(NS):
    for j, re in enumerate(res):
        ax = axes[i, j]
        cell = (t["n"] == n) & (t["re"] == re)
        for m, lab, c in M:
            ax.plot(snrs, [med(tot[cell & (meth == m) & (t["snr"] == s)]) for s in snrs], "-o", color=c, ms=3, lw=1.2,
                    label=lab)
        ax.axhline(med(tot_ideal[cell & (meth == "det")]), color="0.6", ls="--", lw=1)
        ax.axhline(1, color="0.85", lw=0.8)
        ax.set_xscale("log"); ax.set_ylim(0.55, 1.15)
        if i == 0:
            ax.set_title(f"re = {re:g} px")
        if j == 0:
            ax.set_ylabel(f"n = {n:g}\ntotal / true")
        if i == 2:
            ax.set_xlabel("S/N")
axes[0, 0].legend(fontsize=7, frameon=False)
n_cell = int(np.sum((meth == "det") & (t["n"] == 1) & (t["re"] == 1.0) & (t["snr"] == 20)))
fig.suptitle(f"Total flux (Kron / PSF EE at the Kron radius) by segment; dashed: the same on the noiseless source; "
             f"{n_cell} detected per cell")
fig.tight_layout(); fig.savefig(OUT / "kron_total.png", dpi=105); plt.close(fig)

# 2. sizes
fig, axes = plt.subplots(3, 3, figsize=(13, 8.5), sharex=True)
for i, n in enumerate(NS):
    for j, (num, den, lab) in enumerate((("a", "a_true", "a / a_true"), ("a", "a_trunc", "a / a_trunc (noise, deblending)"),
                                          ("r50", "r50_ideal", "r50 / r50 noiseless"))):
        ax = axes[i, j]
        for m, lab_m, c in M:
            s = (meth == m) & (t["n"] == n)
            v = np.asarray(t[num], float) / np.asarray(t[den], float)
            ax.plot(snrs, [med(v[s & (t["snr"] == x)]) for x in snrs], "-o", color=c, ms=3, lw=1.2, label=lab_m)
        ax.axhline(1, color="0.6", lw=0.8, ls="--"); ax.set_xscale("log")
        if i == 0:
            ax.set_title(lab)
        if j == 0:
            ax.set_ylabel(f"n = {n:g}")
        if i == 2:
            ax.set_xlabel("S/N")
axes[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle("Sizes: semi-major axis against the full-profile truth and against the truth inside the segment, and the "
             "half-light radius")
fig.tight_layout(); fig.savefig(OUT / "sizes.png", dpi=105); plt.close(fig)

# 3. aperture creep
a = Table.read(APS / "apertures.ecsv")
a = a[a["detected"]]
asn = sorted(set(a["snr"]))
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
for j, n in enumerate(NS):
    for m, lab, c in [*M, ("winpos", "windowed centroid", "#8c564b")]:
        s = (a["method"] == m) & (a["n"] == n) & (a["re"] <= 1.0)
        axes[0, j].plot(asn, [med(a["r4"][s & (a["snr"] == x)]) for x in asn], "-o", color=c, ms=3, label=lab)
        axes[1, j].plot(asn, [np.percentile(a["r4"][s & (a["snr"] == x)], 10) for x in asn], "-o", color=c, ms=3)
    axes[0, j].set_title(f"n = {n:g}, re ≤ 1 px"); axes[1, j].set_xlabel("S/N")
    for ax in axes[:, j]:
        ax.set_xscale("log"); ax.axhline(1, color="0.6", lw=0.8, ls="--")
axes[0, 0].set_ylabel("median, 0.16″ aperture\nat centroid / at truth"); axes[1, 0].set_ylabel("10th percentile")
axes[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle("Aperture flux lost to the centroid of each segment (0.16″ diameter, compact sources)")
fig.tight_layout(); fig.savefig(OUT / "apertures.png", dpi=105); plt.close(fig)

# 4. masks: Kron and apertures
u = Table.read(USES / "masks.ecsv")
u = u[u["separate"]]
seps = sorted(set(u["sep"]))
MK = [("none", "no mask", "#bbbbbb"), *M, ("model_fit", "fitted model", "#8c564b")]
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
for j, n in enumerate(NS):
    s0 = u["n"] == n
    for m, lab, c in MK:
        v = np.asarray(u[m], float) - np.asarray(u["alone"], float)
        axes[0, j].plot(seps, [med(v[s0 & (u["sep"] == x)]) for x in seps], "-o", color=c, ms=3, label=lab)
        axes[1, j].plot(seps, [nmad(v[s0 & (u["sep"] == x)]) for x in seps], "-o", color=c, ms=3)
    axes[0, j].set_title(f"n = {n:g}"); axes[1, j].set_xlabel("separation (px)")
    axes[0, j].set_ylim(-0.25, 0.8); axes[1, j].set_ylim(0, 0.7)
    for ax in axes[:, j]:
        ax.axhline(0, color="0.6", lw=0.8, ls="--")
axes[0, 0].set_ylabel("median (f − f alone) / f true"); axes[1, 0].set_ylabel("NMAD")
axes[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle("Neighbor light in the target's Kron flux (detection ellipse; no mask mostly off scale)")
fig.tight_layout(); fig.savefig(OUT / "masks_kron.png", dpi=105); plt.close(fig)

MA = [("none", "no mask", "#bbbbbb"), ("det", "detection segments (SEP)", "#222222"),
      ("det_mirror", "detection segments (SExtractor mirror)", "#7f7f7f"), ("g2", "grown 2σ (SEP)", "#2ca02c"),
      ("rings", "rings (SEP)", "#ff7f0e"), ("rings_mirror", "rings (SExtractor mirror)", "#ffbb78"),
      ("model_fit", "fitted model", "#8c564b")]
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
for row, dm in enumerate((4, 8)):
    for j, n in enumerate(NS):
        s0 = u["n"] == n
        for m, lab, c in MA:
            v = np.asarray(u[f"ap{dm}_{m}"], float) - np.asarray(u[f"ap{dm}_alone"], float)
            axes[row, j].plot(seps, [med(v[s0 & (u["sep"] == x)]) for x in seps], "-o", color=c, ms=3, label=lab)
        axes[row, j].axhline(0, color="0.6", lw=0.8, ls="--"); axes[row, j].set_ylim(-0.1, 0.3)
        axes[0, j].set_title(f"n = {n:g}")
        axes[1, j].set_xlabel("separation (px)")
    axes[row, 0].set_ylabel(f"{dm * 0.04:.2f}″ aperture\nmedian (f − f alone) / f true")
axes[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle("Neighbor light in the target's aperture flux at its detection centroid")
fig.tight_layout(); fig.savefig(OUT / "masks_ap.png", dpi=105); plt.close(fig)

# 5. templates
v = Table.read(USES / "templates.ecsv")
v = v[v["separate"]]
tseps = sorted(set(v["sep"]))
tsn = sorted(set(v["snr_t"]))
MT = [*M, ("model_fit", "fitted model", "#8c564b"), ("model_true", "true model", "#bbbbbb")]
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
for j, n in enumerate(NS):
    s0 = v["n"] == n
    for m, lab, c in MT:
        x = np.asarray(v[m], float)
        axes[0, j].plot(tseps, [med(x[s0 & (v["sep"] == k)]) for k in tseps], "-o", color=c, ms=3, label=lab)
        axes[1, j].plot(tsn, [nmad(x[s0 & (v["snr_t"] == k)]) for k in tsn], "-o", color=c, ms=3)
    axes[0, j].set_title(f"n = {n:g}"); axes[0, j].axhline(1, color="0.6", lw=0.8, ls="--")
    axes[0, j].set_xlabel("separation (px; 0 = isolated)"); axes[1, j].set_xlabel("target S/N"); axes[1, j].set_xscale("log")
axes[0, 0].set_ylabel("median color (truth 1)"); axes[1, 0].set_ylabel("NMAD of color")
axes[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle("Template footprints: color of the target from a joint template fit")
fig.tight_layout(); fig.savefig(OUT / "templates.png", dpi=105); plt.close(fig)
print("figures in", OUT)
