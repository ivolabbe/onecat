"""Detection with noise "rms_corr" (weight regions x kappa) against noise "regions" (factors per exposure region), on a
section: the width of G per joint exposure region (the combination of the bands' region maps) on blank sky, and the
false detections in the negated image.

Blank sky for the widths: G of the data below 3, grown by 5 px (the pipeline's first-pass rule), 20 px inside the
common coverage. Width: lower-half sigma of G (1 for a calibrated G). False detections: connected groups of at least
MINAREA pixels of the negated G above each threshold.
Usage: python pipeline_noise_check.py <section dir> <regions dir> <out json> <x0> <y0> <n> <bands>"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from onecat import Bands, DetectConfig, DetectionImage, default_bank

sec, rdir, outf = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
x0, y0, n = (int(v) for v in sys.argv[4:7])
names = sys.argv[7].split(",")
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

res = {"section": [x0, y0, n], "bands": names, "models": {}}
for noise in ("rms_corr", "regions"):
    cfg = DetectConfig(noise=noise, region_min_pixels=MIN_PIX)
    det = DetectionImage.build(bands, bank, cfg)
    neg = DetectionImage.build(bands, bank, cfg, negate=True, like=det)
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
    print(noise, json.dumps(res["models"][noise]), flush=True)
Path(outf).write_text(json.dumps(res, indent=1))
