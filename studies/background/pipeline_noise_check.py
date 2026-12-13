"""Detection on a section with four noise models: "weight" (1/sqrt(wht)), "aperpy" (aperpy's weight-class factors,
aperpy_emulation.py, applied to the weights, then noise "weight"), "rms_corr" (onecat now: weight regions x kappa)
and "regions" (onecat: factors per exposure region). Scores: the width of G per joint exposure region (the combination
of the bands' region maps) on blank sky, and the false detections in the negated image.

Blank sky for the widths: G of the data below 3, grown by 5 px (the pipeline's first-pass rule), 20 px inside the
common coverage. Width: lower-half sigma of G (1 for a calibrated G). False detections: connected groups of at least
MINAREA pixels of the negated G above each threshold.
Usage: python pipeline_noise_check.py <section dir> <regions dir> <out json> <x0> <y0> <n> <bands> [-v]
(-v: the log on the screen too; run.log next to <out json> always gets it)"""
import json
import logging
import sys
from pathlib import Path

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
scenarios = {"weight": (bands, "weight"), "aperpy": (bands_ap, "weight"), "rms_corr": (bands, "rms_corr"),
             "regions": (bands, "regions")}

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
    widths, cnts = [], []
    for k in np.nonzero(stop - start >= MIN_PIX)[0]:
        s = v_s[start[k]:stop[k]]
        widths.append(float(s[len(s) // 2] - s[int(0.15865 * len(s))]))
        cnts.append(int(stop[k] - start[k]))
    widths, cnts = np.array(widths), np.array(cnts)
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
        "negated_groups_ge_minarea": false,
        "kappa": None if det.kappa is None else np.round(det.kappa, 3).tolist(),
    }
    log.info("%s %s", noise, json.dumps(res["models"][noise]))
Path(outf).write_text(json.dumps(res, indent=1))
