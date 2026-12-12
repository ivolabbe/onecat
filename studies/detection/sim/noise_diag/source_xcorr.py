"""Where the excess width and tails of G on blank sky come from: statistics of the saved v18 max-matched G image
(c_b g_b) on blank sky as a function of the distance to detected sources, by source brightness.

Halos of bright sources (or background oversubtraction around them) give a trend with the distance to bright sources;
sources below the detection limit give an excess of the upper half that does not depend on that distance.

Blank sky as in noise_gauss_diag.py: the v18 max-matched segmentation map grown 10 px, 20 px inside full coverage
(coverage from wht_sample.npz, a 16 px grid, so 36 px inside). Source classes: quantiles of the F444W aperture flux
(8 px diameter) of the v18 max-matched catalog. For each class, the distance of every blank pixel to the nearest
segment of that class; "isolated": pixels at least ISO px from the segments of every other class.

Usage: python source_xcorr.py <noise_diag dir> <v18 section dir>   (reads wht_sample.npz and pure_noise_mc.json in the
first; writes source_xcorr.json and source_xcorr.png there)
"""
import json
import sys
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy import ndimage

D = Path(sys.argv[1])                                       # directory with the inputs; outputs go there too
SEC = Path(sys.argv[2])                                     # v18 data/flat_fnu/section: G image, segmap, catalog
BINS = [10, 14, 20, 28, 40, 56, 80, 112, 160, 240, 400]
CLASSES = {"faintest 50%": (0, 50), "50-90%": (50, 90), "90-99%": (90, 99), "brightest 1%": (99, 100)}
ISO = 40
PURE = json.loads((D / "pure_noise_mc.json").read_text())["pure_noise"]["pure noise, K_eff diag"]


def stats(g: np.ndarray) -> dict:
    if g.size < 2000:
        return {"n": int(g.size)}
    med = float(np.median(g))
    return {"n": int(g.size), "median": round(med, 3), "lower_sigma": round(med - float(np.percentile(g, 15.865)), 3),
            "upper_sigma": round(float(np.percentile(g, 84.135)) - med, 3), "p_lt_m3_pct": round(100 * float((g < -3).mean()), 3),
            "p_gt3_pct": round(100 * float((g > 3).mean()), 3)}


g = fits.getdata(SEC / "det_max_matched.fits").astype(np.float32)
seg = fits.getdata(SEC / "segmap_max_matched.fits")
cat = Table.read(SEC / "cat_max_matched_data.fits")
s = np.load(D / "wht_sample.npz")
cov = np.kron(np.all(s["wht"][s["has"]] > 0, axis=0), np.ones((16, 16), bool))
blank = (ndimage.distance_transform_edt(cov) > 36) & ~ndimage.binary_dilation(seg > 0, iterations=10)
flux = np.nan_to_num(np.asarray(cat["f_f444w"], float), nan=-np.inf)
edges = np.percentile(flux, [0, 50, 90, 99, 100])
cls_of = np.clip(np.searchsorted(edges, flux, side="right") - 1, 0, 3)          # class of every catalog row
lab_cls = np.concatenate([[-1], cls_of])                                        # by segment label
seg_cls = lab_cls[seg]
dist = [ndimage.distance_transform_edt(seg_cls != c).astype(np.float32) for c in range(4)]
d_any = np.minimum.reduce(dist)
out = {"blank_fraction": round(float(blank.mean()), 4), "all_blank": stats(g[blank]), "pure_noise_mc": PURE,
       "class_flux_edges": [round(float(e), 3) for e in edges], "n_sources": [int((cls_of == c).sum()) for c in range(4)],
       "far_field": {}, "profiles": {}, "profiles_isolated": {}}
print("blank fraction", out["blank_fraction"], "all blank", out["all_blank"])
for dmin in (20, 40, 60, 100):
    out["far_field"][str(dmin)] = stats(g[blank & (d_any >= dmin)])
    print(f"far field, >= {dmin:3d} px from every segment:", out["far_field"][str(dmin)])
for c, name in enumerate(CLASSES):
    others = np.minimum.reduce([dist[k] for k in range(4) if k != c])
    out["profiles"][name], out["profiles_isolated"][name] = [], []
    print(f"\n{name} ({out['n_sources'][c]} sources): distance to the nearest segment of the class")
    for lo, hi in pairwise(BINS):
        sel = blank & (dist[c] >= lo) & (dist[c] < hi)
        a, b = stats(g[sel]), stats(g[sel & (others >= ISO)])
        out["profiles"][name].append({"d_lo": lo, "d_hi": hi, **a}); out["profiles_isolated"][name].append({"d_lo": lo, "d_hi": hi, **b})
        print(f"  {lo:3d}-{hi:3d} px  all: {a}\n              isolated: {b}")
(D / "source_xcorr.json").write_text(json.dumps(out, indent=1))

fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
colors = ["#9aa5b1", "#4c9f70", "#2f6fb5", "#c0392b"]
panels = [("median", "median G", None), ("lower_sigma", "lower-half σ of G (median − 15.9th percentile)", PURE["lower_sigma"]),
          ("upper_sigma", "upper-half σ of G (84.1th percentile − median)", PURE["upper_sigma"]), ("p_gt3_pct", "P(G > 3) (%)", PURE["p_gt3_pct"])]
for ax, (key, lab, base) in zip(axes.ravel(), panels):
    for (name, prof), col in zip(out["profiles"].items(), colors):
        x = [np.sqrt(p["d_lo"] * p["d_hi"]) * 0.04 for p in prof if key in p]
        ax.plot(x, [p[key] for p in prof if key in p], "-o", color=col, ms=4, lw=1.8, label=f"{name} of sources")
    if base is not None:
        ax.axhline(base, color="k", ls="--", lw=1, label="pure noise (Monte Carlo)")
    ax.set_xscale("log"); ax.set_ylabel(lab); ax.grid(alpha=0.25)
axes[0, 0].axhline(0, color="k", ls="--", lw=1, label="pure noise (Monte Carlo)")
axes[0, 0].legend(fontsize=8.5, frameon=False, title="distance to the nearest source in the", title_fontsize=8.5)
for ax in axes[1]:
    ax.set_xlabel("distance to the nearest segment of the class (arcsec)")
fig.suptitle("G on blank sky (v18 UDS section, c$_b$ g$_b$) against the distance to detected sources, by F444W flux class", fontsize=11)
fig.tight_layout()
fig.savefig(D / "source_xcorr.png", dpi=130)
