"""Sample the v18 section weight maps on a 16 px grid, with the blank-sky mask of noise_gauss_diag.py, for a local
pure-noise Monte Carlo of G. Light: memory-mapped weight maps, one segmentation map."""
import os
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

B = Path(os.environ.get("MM_BASE", "/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0")) / "maxmatched_test"
BANDS = ["f435w", "f606w", "f775w", "f814w", "f850lp", "f090w", "f115w", "f140m", "f150w", "f162m", "f182m", "f200w",
         "f210m", "f250m", "f277w", "f300m", "f335m", "f356w", "f360m", "f410m", "f430m", "f444w", "f460m", "f480m"]
whts = [np.load(B / "v01/section" / f"{b}_wht.npy", mmap_mode="r") for b in BANDS]
has = [bool((w[::8, ::8] > 0).mean() > 0.05) for w in whts]
cov = np.ones(whts[0].shape, bool)
for w, h in zip(whts, has):
    if h:
        cov &= np.asarray(w) > 0
seg = fits.getdata(B / "v18/data/flat_fnu/section/segmap_max_matched.fits")
blank = (ndimage.distance_transform_edt(cov) > 20) & ~ndimage.binary_dilation(seg > 0, iterations=10)
sub = (slice(None, None, 16), slice(None, None, 16))
np.savez_compressed(sys.argv[1], bands=np.array(BANDS), has=np.array(has), blank=blank[sub],
                    wht=np.array([np.asarray(w[sub], np.float32) for w in whts]))
print("blank fraction", round(float(blank.mean()), 4), "covered bands", sum(has), "sample", blank[sub].shape, int(blank[sub].sum()))
