"""Coverage of the UDS MIRI mosaics (80 mas) on the 64 px block grid of the 40 mas NIRCam mosaics (= 32 px blocks)."""
import numpy as np
from astropy.io import fits

D = "/fred/oz030/ilabbe/mophongo/data"
out = {}
for b in ("f770w", "f1280w", "f1500w", "f1800w"):
    w = fits.getdata(f"{D}/uds-sbkgsub-v3.1-80mas-{b}_drz_wht.fits")
    ny, nx = w.shape
    c = (w > 0).astype(np.float32).reshape(ny // 32, 32, nx // 32, 32).mean(axis=(1, 3))
    out[b] = c
    print(b, w.shape, c.shape, round(float(c.mean()), 4), flush=True)
np.savez("/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0/maxmatched_test/v19_prep/coverage_miri.npz", **out)
