"""Spatial pattern of the between-band correlation: the correlation coefficient of the smoothed S/N of band pairs on
blank sky in square cells of the v18 UDS section (as band_xcorr.py: native bands, Gaussian FWHM 3.5 px, unit lower-half
sigma on blank sky). To compare with the exposures that cover each cell (band_xcorr_exposures.py).
Usage: python band_xcorr_map.py <out.json> [cell size in px, default 256] [pairs, e.g. f250m:f335m,f250m:f300m]
(light: about 2 GB, under a minute)"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

B = Path(os.environ.get("MM_BASE", "/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0")) / "maxmatched_test"
BANDS = ["f200w", "f277w", "f356w", "f444w", "f300m", "f360m"]
PAIRS = [("f277w", "f356w"), ("f277w", "f444w"), ("f356w", "f444w"), ("f300m", "f360m"), ("f200w", "f444w"), ("f277w", "f300m")]
X0, Y0 = 11584, 13952                                            # section corner in the mosaic
cell = int(sys.argv[2]) if len(sys.argv) > 2 else 256
if len(sys.argv) > 3:                                            # other pairs: "f250m:f335m,f250m:f300m"
    PAIRS = [tuple(p.split(":")) for p in sys.argv[3].split(",")]
    BANDS = sorted({b for p in PAIRS for b in p})
seg = fits.getdata(B / "v18/data/flat_fnu/section/segmap_max_matched.fits")
cov = np.ones(seg.shape, bool)
snr = {}
for b in BANDS:
    s, w = np.load(B / "v01/section" / f"{b}_sci.npy"), np.load(B / "v01/section" / f"{b}_wht.npy")
    cov &= w > 0
    snr[b] = ndimage.gaussian_filter(np.where(w > 0, np.nan_to_num(s) * np.sqrt(np.where(w > 0, w, 0)), 0).astype(np.float32), 3.5 / 2.3548)
blank = (ndimage.distance_transform_edt(cov) > 20) & ~ndimage.binary_dilation(seg > 0, iterations=10)
n = seg.shape[0] // cell
out = {"section_corner": [X0, Y0], "cell": cell, "pairs": [f"{a} x {b}" for a, b in PAIRS], "n_blank": np.zeros((n, n), int).tolist(),
       "corr": {}, "sigma": {}}
nb = np.zeros((n, n), int)
corr = {p: np.full((n, n), np.nan) for p in out["pairs"]}
sig = {b: np.full((n, n), np.nan) for b in BANDS}
for j in range(n):
    for i in range(n):
        sl = (slice(j * cell, (j + 1) * cell), slice(i * cell, (i + 1) * cell))
        m = blank[sl]
        nb[j, i] = int(m.sum())
        if nb[j, i] < 5000:
            continue
        z = {b: snr[b][sl][m].astype(np.float64) for b in BANDS}
        for b in BANDS:
            sig[b][j, i] = np.median(z[b]) - np.percentile(z[b], 15.865)       # local noise scale of the smoothed S/N
        for (a, b), p in zip(PAIRS, out["pairs"]):
            corr[p][j, i] = np.corrcoef(z[a], z[b])[0, 1]
out["n_blank"] = nb.tolist()
out["corr"] = {p: np.round(v, 4).tolist() for p, v in corr.items()}
out["sigma"] = {b: np.round(v, 4).tolist() for b, v in sig.items()}
Path(sys.argv[1]).write_text(json.dumps(out).replace("NaN", "null"))
for p, v in corr.items():
    print(p, "cells", int(np.isfinite(v).sum()), "median", round(float(np.nanmedian(v)), 4), "16-84%", np.round(np.nanpercentile(v, [16, 84]), 4).tolist())
