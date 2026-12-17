"""Figures of the segmentation tests (seg_thresh_kron.py, seg_pairs.py, seg_uses.py) for the report.

    python seg_report_figures.py <seg_thresh_kron dir> <seg_pairs dir> <figure dir> [<seg_uses dir>]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

KRON, PAIRS, OUT = (Path(a) for a in sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
THR = [("det", "detection (T = 4)"), ("g3", "grown 3σ"), ("g2", "grown 2σ"), ("g1.5", "grown 1.5σ"),
       ("rings", "rings"), ("psf_rings", "PSF support + rings")]
COLORS = ["#222222", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#d62728"]


def nmad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


t = Table.read(KRON / "injections.ecsv")
t = t[t["detected"]]
ts = np.asarray(t["method"])
snrs = [5, 7, 10, 20, 50, 100, 300]
res = [0.1, 0.3, 1.0, 2.0, 4.0, 10.0]

# 1. Kron flux / truth vs S/N, one panel per size
fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
for ax, re in zip(axes.flat, res, strict=True):
    for (g, lab), c in zip(THR, COLORS, strict=True):
        med = [np.median(t["f_kron"][(ts == g) & (t["re"] == re) & (t["snr"] == s)]) for s in snrs]
        ax.plot(snrs, med, "-o", color=c, lw=1.5, ms=4, label=lab)
    ideal = np.median(t["f_ideal"][(ts == "det") & (t["re"] == re)])
    ax.axhline(ideal, color="0.6", ls="--", lw=1)
    ax.set_xscale("log"); ax.set_ylim(0.45, 1.1); ax.set_title(f"re = {re:g} px (dashed: noiseless Kron {ideal:.3f})")
for ax in axes[1]:
    ax.set_xlabel("S/N (peak of the detection map)")
for ax in axes[:, 0]:
    ax.set_ylabel("median Kron flux / true total")
axes[0, 0].legend(title="segment", fontsize=8, frameon=False)
n_cell = int(np.sum((ts == "det") & (t["snr"] == 20) & (t["re"] == 1.0)))
fig.suptitle(f"Kron flux (aperpy rule) by segment; {n_cell} detected injections per S/N and size, q = 1, 0.5, 0.2 pooled")
fig.tight_layout(); fig.savefig(OUT / "kron_flux_vs_snr.png", dpi=110); plt.close(fig)

# 2. scatter (NMAD) and centroid error vs S/N, all sizes pooled
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
for (g, lab), c in zip(THR, COLORS, strict=True):
    m = ts == g
    ax[0].plot(snrs, [nmad(np.asarray(t["f_kron"][m & (t["snr"] == s)])) for s in snrs], "-o", color=c, ms=4, label=lab)
    ax[1].plot(snrs, [np.median(t["x_err"][m & (t["snr"] == s)]) for s in snrs], "-o", color=c, ms=4, label=lab)
    ax[2].plot(snrs, [np.median(t["a"][m & (t["snr"] == s)] / t["a_true"][m & (t["snr"] == s)]) for s in snrs],
               "-o", color=c, ms=4, label=lab)
for a, yl in zip(ax, ("NMAD of Kron flux / truth", "median centroid error (px)", "median a / true a"), strict=True):
    a.set_xscale("log"); a.set_xlabel("S/N"); a.set_ylabel(yl)
ax[0].set_yscale("log"); ax[1].set_yscale("log"); ax[2].axhline(1, color="0.6", lw=1, ls="--")
ax[0].legend(title="segment", fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "kron_scatter_centroid_size.png", dpi=110); plt.close(fig)

# 3. pairs resolved vs separation, and single sources split
p = Table.read(PAIRS / "pairs.ecsv")
s = Table.read(PAIRS / "singles.ecsv")
backs = [("sep_minarea3", "SEP minarea 3 (MINERVA)", "#222222"), ("sep_minarea1", "SEP minarea 1", "#1f77b4"),
         ("saddle", "saddle", "#d62728")]
seps = sorted(set(p["sep"]))
fig, ax = plt.subplots(1, 4, figsize=(16, 4))
for a, ratio in zip(ax[:3], (1.0, 0.3, 0.1), strict=True):
    for b, lab, c in backs:
        m = (p["backend"] == b) & (p["ratio"] == ratio)
        a.plot(seps, [np.mean(p["resolved"][m & (p["sep"] == v)]) for v in seps], "-o", color=c, ms=4, label=lab)
    a.set_xlabel("separation (px; 40 mas)"); a.set_ylabel("fraction resolved"); a.set_ylim(-0.03, 1.03)
    a.set_title(f"pairs, flux ratio {ratio:g}")
ax[0].legend(fontsize=8, frameon=False)
x = np.arange(3)
for k, (b, lab, c) in enumerate(backs):
    m = s["backend"] == b
    ax[3].bar(x + (k - 1) * 0.27, [np.mean(s["split"][m & (s["re"] == r)]) for r in (1.0, 4.0, 10.0)], 0.27,
              color=c, label=lab)
ax[3].set_xticks(x, ["re 1", "re 4", "re 10 px"]); ax[3].set_ylabel("fraction split")
ax[3].set_title("single sources split (over-deblending)")
fig.tight_layout(); fig.savefig(OUT / "pairs_and_splits.png", dpi=110); plt.close(fig)
print("figures in", OUT)

# 4. neighbor masks and template footprints (seg_uses.py), when its directory is given
if len(sys.argv) > 4:
    USES = Path(sys.argv[4])
    meth = [("none", "no mask", "#999999"), ("det", "detection segments", "#222222"), ("g3", "grown 3σ", "#1f77b4"),
            ("g2", "grown 2σ", "#2ca02c"), ("g1.5", "grown 1.5σ", "#9467bd"), ("rings", "rings", "#ff7f0e"),
            ("psf_rings", "PSF support + rings", "#d62728"), ("model_fit", "fitted model", "#8c564b"),
            ("model_true", "true model", "#bbbbbb")]
    for name, keys, ylab in (("masks", ("sep", "snr_t"), "1 + (f − f alone) / f true"),
                             ("templates", ("sep", "snr_t"), "template-fit color (truth 1)")):
        u = Table.read(USES / f"{name}.ecsv")
        u = u[u["separate"]]
        if "alone" in u.colnames:                         # the neighbor's effect: f - f_alone, 0 is right
            for m in [c for c, _, _ in meth if c in u.colnames]:
                u[m] = np.asarray(u[m], float) - np.asarray(u["alone"], float) + 1.0
        fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
        for col, key in enumerate(keys):
            vals = sorted(set(u[key]))
            for m, lab, c in meth:
                if m not in u.colnames:
                    continue
                v = np.asarray(u[m], float)
                ax[col].plot(vals, [np.median(v[u[key] == x]) for x in vals], "-o", color=c, ms=4, label=lab)
                ax[col + 2].plot(vals, [nmad(v[u[key] == x]) for x in vals], "-o", color=c, ms=4, label=lab)
            for a, yl in ((ax[col], f"median {ylab}"), (ax[col + 2], f"NMAD of {ylab}")):
                a.set_xlabel({"sep": "separation (px)", "snr_t": "target S/N (detection map)"}[key]); a.set_ylabel(yl)
                if key == "snr_t":
                    a.set_xscale("log")
            ax[col].axhline(1, color="0.6", lw=1, ls="--")
        ax[0].legend(fontsize=8, frameon=False)
        if name == "masks":
            for a in ax[:2]:
                a.set_ylim(0.8, 1.6)
            for a in ax[2:]:
                a.set_ylim(0, 0.6)
        fig.suptitle({"masks": "Neighbor masks: Kron flux of a target next to a neighbor, against the same target alone"
                               " (no mask: mostly off scale)",
                      "templates": "Template footprints: color of the target from a joint template fit"}[name])
        fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=110); plt.close(fig)
    print("mask and template figures in", OUT)
