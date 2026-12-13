"""Detection on a section with four noise models: "weight" (1/sqrt(wht)), "aperpy" (aperpy's weight-class factors,
aperpy_emulation.py, applied to the weights, then noise "weight"), "rms_corr" (onecat now: weight regions x kappa)
and "regions" (onecat: factors per exposure region). Scores: the width of G per joint exposure region (the combination
of the bands' region maps) on blank sky, and the false detections in the negated image.

Blank sky for the widths: G of the data below 3, grown by 5 px (the pipeline's first-pass rule), 20 px inside the
common coverage. Width: lower-half sigma of G (1 for a calibrated G). False detections: connected groups of at least
MINAREA pixels of the negated G above each threshold.
Offset: median of G on the same blank sky per joint region, over that region's width (sigma).
Writes <out json> and pipeline_noise.png next to it (per scenario: G width and G offset per joint exposure region, G
with the false detections, G histograms of the data and the negated image).
Usage: python pipeline_noise_check.py <section dir> <regions dir> <out json> <x0> <y0> <n> <bands> [-v]
(-v: the log on the screen too; run.log next to <out json> always gets it)"""
import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from aperpy_emulation import aperpy_factors
from scipy import ndimage

from onecat import Bands, DetectConfig, DetectionImage, default_bank
from onecat.logs import setup_logging

VERBOSE = "-v" in sys.argv
argv = [a for a in sys.argv if a != "-v"]
sec, rdir, outf = Path(argv[1]), Path(argv[2]), Path(argv[3])
x0, y0, n = (int(v) for v in argv[4:7])
names = argv[7].split(",")
setup_logging(outf.parent / "run.log", VERBOSE, extra=("pipeline_noise",))
log = logging.getLogger("pipeline_noise")
MINAREA = 5
MIN_PIX = 5000 if n <= 4096 else 20000

scis = {b: np.load(sec / f"{b}_sci.npy") for b in names}
whts = {b: np.load(sec / f"{b}_wht.npy") for b in names}
regs = {b: np.load(rdir / f"{b}_regions_{x0}_{y0}_{n}.npz")["regions"].astype(np.int64) for b in names}
bands = Bands.from_arrays(scis, whts=whts, regions=regs)
bank = default_bank(names)
joint = np.zeros((n, n), np.int64)
for b in names:
    joint = joint * (int(regs[b].max()) + 2) + (regs[b] + 1)
_, joint = np.unique(joint, return_inverse=True)
joint = joint.reshape(n, n)
cov = np.all([whts[b] > 0 for b in names], axis=0)
inner = ndimage.distance_transform_edt(cov) > 20

ap = {b: aperpy_factors(scis[b], whts[b]) for b in names}
whts_ap = {}
for b in names:
    thr, fac = ap[b]
    whts_ap[b] = (whts[b] / fac[np.clip(np.digitize(whts[b], thr), 0, len(fac) - 1)] ** 2).astype(np.float32)
bands_ap = Bands.from_arrays(scis, whts=whts_ap)
scenarios = {"weight": (bands, "weight"), "rms_corr": (bands, "rms_corr"), "aperpy": (bands_ap, "weight"),
             "regions": (bands, "regions")}
LABELS = {"weight": "1/sqrt(wht)", "rms_corr": "onecat now (classes x kappa)", "aperpy": "aperpy weight classes",
          "regions": "onecat exposure regions"}
figdata = {}

res = {"section": [x0, y0, n], "bands": names, "models": {},
       "aperpy_classes": {b: {"thresholds": np.round(ap[b][0], 2).tolist(), "factors": np.round(ap[b][1], 4).tolist()}
                          for b in names}}
for noise, (bnd, mode) in scenarios.items():
    cfg = DetectConfig(noise=mode, region_min_pixels=MIN_PIX)
    det = DetectionImage.build(bnd, bank, cfg)
    neg = DetectionImage.build(bnd, bank, cfg, negate=True, like=det)
    blank = inner & ~ndimage.binary_dilation(det.g > 3.0, iterations=5)
    lab, v = joint[blank], det.g[blank]
    order = np.lexsort((v, lab))
    lab_s, v_s = lab[order], v[order]
    nj = int(joint.max()) + 1
    start, stop = np.searchsorted(lab_s, np.arange(nj)), np.searchsorted(lab_s, np.arange(nj), side="right")
    widths, offs, cnts = [], [], []
    for k in np.nonzero(stop - start >= MIN_PIX)[0]:
        s = v_s[start[k]:stop[k]]
        widths.append(float(s[len(s) // 2] - s[int(0.15865 * len(s))]))
        offs.append(float(s[len(s) // 2]))
        cnts.append(int(stop[k] - start[k]))
    widths, offs, cnts = np.array(widths), np.array(offs), np.array(cnts)
    used = np.nonzero(stop - start >= MIN_PIX)[0]
    paint = np.full(nj, np.nan, np.float32)
    paint[used] = widths / np.median(widths) - 1
    paint_off = np.full(nj, np.nan, np.float32)
    paint_off[used] = offs / widths                    # offset in units of the region's G width
    off_mean = float(np.average(offs / widths, weights=cnts))
    lab_neg, _ = ndimage.label((neg.g > 4.0) & cov)
    sizes = np.bincount(lab_neg.ravel())
    keep = np.nonzero(sizes >= MINAREA)[0]
    keep = keep[keep > 0]
    pos = np.array(ndimage.center_of_mass(np.ones_like(lab_neg), lab_neg, keep)) if len(keep) else np.zeros((0, 2))
    figdata[noise] = {"width_map": paint[joint], "offset_map": paint_off[joint], "g": det.g, "pos": pos,
                      "g_blank": det.g[blank][::3], "neg": neg.g[cov & inner][::3]}
    false = {}
    for t in (4.0, 5.0):
        lab_n, nn = ndimage.label((neg.g > t) & cov)
        sizes = np.bincount(lab_n.ravel())[1:]
        false[f"{t:g}"] = int((sizes >= MINAREA).sum())
        lab_d, nd = ndimage.label((det.g > t) & cov)
        false[f"data_{t:g}"] = int((np.bincount(lab_d.ravel())[1:] >= MINAREA).sum())
    s_all = np.sort(v)
    res["models"][noise] = {
        "g_width_all": round(float(s_all[len(s_all) // 2] - s_all[int(0.15865 * len(s_all))]), 4),
        "joint_regions": len(widths),
        "g_width_median": round(float(np.median(widths)), 4),
        "g_width_rms_pct": round(float(100 * np.sqrt(np.average((widths / np.median(widths) - 1) ** 2, weights=cnts))), 2),
        "g_width_range": [round(float(widths.min()), 3), round(float(widths.max()), 3)],
        "g_offset_all": round(float(s_all[len(s_all) // 2]) / float(s_all[len(s_all) // 2] - s_all[int(0.15865 * len(s_all))]), 4),
        "g_offset_mean": round(off_mean, 4),
        "g_offset_rms": round(float(np.sqrt(np.average((offs / widths - off_mean) ** 2, weights=cnts))), 4),
        "g_offset_range": [round(float((offs / widths).min()), 3), round(float((offs / widths).max()), 3)],
        "negated_groups_ge_minarea": false,
        "kappa": None if det.kappa is None else np.round(det.kappa, 3).tolist(),
    }
    log.info("%s %s", noise, json.dumps(res["models"][noise]))
Path(outf).write_text(json.dumps(res, indent=1))

# diagnostics: one column per scenario
cmap = plt.get_cmap("RdBu_r").copy()
cmap.set_bad("#d9d9d9")
fig, axes = plt.subplots(4, 4, figsize=(16, 16.5), constrained_layout=True)
bins = np.linspace(-6, 8, 141)
centers = 0.5 * (bins[1:] + bins[:-1])
for j, (noise, label) in enumerate(LABELS.items()):
    d, m = figdata[noise], res["models"][noise]
    ax = axes[0, j]
    im0 = ax.imshow(100 * d["width_map"], origin="lower", cmap=cmap, vmin=-15, vmax=15, interpolation="nearest")
    ax.set_title(f"{label}\nG width per joint region: rms {m['g_width_rms_pct']}%, median {m['g_width_median']:.3f}",
                 fontsize=9)
    ax = axes[1, j]
    im1 = ax.imshow(d["offset_map"], origin="lower", cmap=cmap, vmin=-0.15, vmax=0.15, interpolation="nearest")
    ax.set_title(f"G offset per joint region (median / width): mean {m['g_offset_mean']:+.3f},\nscatter "
                 f"{m['g_offset_rms']:.3f}, range {m['g_offset_range'][0]:+.3f} to {m['g_offset_range'][1]:+.3f}",
                 fontsize=9)
    ax = axes[2, j]
    ax.imshow(np.clip(d["g"], -3, 8), origin="lower", cmap="gray_r", vmin=-3, vmax=8, interpolation="nearest")
    if len(d["pos"]):
        ax.scatter(d["pos"][:, 1], d["pos"][:, 0], s=22, facecolors="none", edgecolors="#d62728", lw=0.8,
                   label="negated G > 4")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    f = m["negated_groups_ge_minarea"]
    ax.set_title(f"G with the false detections (negated G > 4, >= {MINAREA} px)\n> 4: {f['4']}, > 5: {f['5']} "
                 f"(data: {f['data_4']}, {f['data_5']})", fontsize=9)
    ax = axes[3, j]
    for vals, lab, col in ((d["g_blank"], "data, blank sky", "#1f77b4"), (d["neg"], "negated, all", "#d62728")):
        h, _ = np.histogram(vals, bins)
        ax.step(centers, np.maximum(h / h.sum() / np.diff(bins), 1e-9), where="mid", color=col, label=lab)
    ax.plot(centers, np.exp(-0.5 * centers ** 2) / np.sqrt(2 * np.pi), "k--", lw=0.8, label="unit Gaussian")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1)
    ax.axvline(4, color="0.5", lw=0.6)
    ax.set_xlabel("G (sigma)")
    ax.set_ylabel("density")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title(f"G histograms; blank-sky width {m['g_width_all']:.3f}", fontsize=9)
for ax in axes[:3].ravel():
    ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im0, ax=axes[0], shrink=0.8, label="G width / median - 1 (%)")
fig.colorbar(im1, ax=axes[1], shrink=0.8, label="G offset (sigma)")
fig.suptitle(f"Detection with four noise models; section {n}² at ({x0}, {y0}); bands {', '.join(b.upper() for b in names)}",
             fontsize=11)
fig.savefig(outf.parent / "pipeline_noise.png", dpi=90)
