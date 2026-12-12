"""Cross-band correlation of the smoothed S/N on blank sky for 12 bands of the v18 UDS section, to separate sky signal
(correlates every pair) from signal tied to a detector channel or an observing program (correlates only pairs that
share it). As band_xcorr.py (native bands, Gaussian FWHM 3.5 px, unit lower-half sigma), lag 0 only, all blank sky.
Usage: python band_xcorr_groups.py <out.json> [bands, comma separated]"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

B = Path(os.environ.get("MM_BASE", "/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0")) / "maxmatched_test"
BANDS = ["f814w", "f115w", "f150w", "f200w", "f182m", "f210m", "f277w", "f356w", "f444w", "f410m", "f300m", "f360m"]
if len(sys.argv) > 2:                                             # another band list, comma separated
    BANDS = sys.argv[2].split(",")
seg = fits.getdata(B / "v18/data/flat_fnu/section/segmap_max_matched.fits")
cov = np.ones(seg.shape, bool)
snr = []
for b in BANDS:
    s, w = np.load(B / "v01/section" / f"{b}_sci.npy"), np.load(B / "v01/section" / f"{b}_wht.npy")
    cov &= w > 0
    snr.append(ndimage.gaussian_filter(np.where(w > 0, np.nan_to_num(s) * np.sqrt(np.where(w > 0, w, 0)), 0).astype(np.float32), 3.5 / 2.3548))
blank = (ndimage.distance_transform_edt(cov) > 20) & ~ndimage.binary_dilation(seg > 0, iterations=10)
z = np.array([x[blank][::3] for x in snr], np.float64)
z = (z - np.median(z, axis=1, keepdims=True)) / (np.median(z, axis=1) - np.percentile(z, 15.865, axis=1))[:, None]
core = np.all(np.abs(z) < 3, axis=0)                              # without pixels where any band is beyond 3 sigma
out = {"bands": BANDS, "blank_fraction": round(float(blank.mean()), 4), "n_pix": int(z.shape[1]),
       "corr": np.round(np.corrcoef(z), 4).tolist(), "corr_core": np.round(np.corrcoef(z[:, core]), 4).tolist(),
       "core_fraction": round(float(core.mean()), 4)}
Path(sys.argv[1]).write_text(json.dumps(out))
print(json.dumps(out))
