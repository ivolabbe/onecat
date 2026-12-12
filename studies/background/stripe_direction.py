"""Direction of the stripes in the blank sky of a mosaic section, against the detector row and column directions of
the exposures that cover it. 1/f noise of the NIRCam readout leaves stripes along detector rows (the fast-read
direction) that differ from exposure to exposure; a per-exposure pedestal does not remove them.

Blank-sky means in 8 px bins (sources masked with the segmentation map grown 10 px), their 2D power spectrum, and the
power per direction on scales of 64-1024 px. The detector axes of each exposure come from its WCS (*_wcs.csv).
Usage: python stripe_direction.py <sci.fits> <wht.fits> <wcs.csv> <segmap.fits> <x0> <y0> <size>"""
import sys
import warnings
from collections import Counter

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS, FITSFixedWarning
from matplotlib.path import Path as MplPath
from scipy import ndimage

warnings.simplefilter("ignore", FITSFixedWarning)
sci_f, wht_f, csv, seg_f = sys.argv[1:5]
x0, y0, n = (int(v) for v in sys.argv[5:8])
sl = (slice(y0, y0 + n), slice(x0, x0 + n))
sci = np.nan_to_num(np.asarray(fits.open(sci_f, memmap=True)[0].data[sl], np.float32))
wht = np.nan_to_num(np.asarray(fits.open(wht_f, memmap=True)[0].data[sl], np.float32))
blank = (wht > 0) & ~ndimage.binary_dilation(np.asarray(fits.open(seg_f, memmap=True)[0].data[sl]) > 0, iterations=10)
k = 8
w = np.where(blank, wht, 0).reshape(n // k, k, n // k, k).sum((1, 3))
b = np.where(w > 0, (np.where(blank, wht * sci, 0)).reshape(n // k, k, n // k, k).sum((1, 3)) / np.where(w > 0, w, 1), 0)
b = np.where(w > 0, b - np.median(b[w > 0]), 0)
p = np.abs(np.fft.fftshift(np.fft.fft2(b))) ** 2
m = n // k
fy, fx = np.mgrid[-m // 2:m // 2, -m // 2:m // 2] / m             # cycles per bin
fr = np.hypot(fx, fy)
band = (fr > k / 1024) & (fr < k / 64)                           # scales 64-1024 px
ang = np.degrees(np.arctan2(fy, fx)) % 180                       # direction of the wave vector
hist = np.bincount(np.round(ang[band]).astype(int) % 180, weights=p[band], minlength=180)
hist = ndimage.uniform_filter1d(hist, 3, mode="wrap")
peak = int(np.argmax(hist))
stripe = (peak + 90) % 180                                       # stripes run perpendicular to their wave vector
print(f"power per direction, scales 64-1024 px: peak {hist[peak] / np.median(hist):.1f} x the median, wave vector at {peak} deg, "
      f"stripes along {stripe} deg (mosaic x axis = 0, counterclockwise)")
mos = WCS(fits.getheader(sci_f))
t = Table.read(csv, format="csv")
cx, cy = x0 + n / 2, y0 + n / 2
rows, cols = Counter(), Counter()
for row in t:
    h = fits.Header()
    for c in t.colnames:
        if c not in ("file", "ext") and row[c] is not np.ma.masked:
            h[c.upper()] = row[c].item() if hasattr(row[c], "item") else row[c]
    wcs = WCS(h)
    # forward only (the inverse of a SIP WCS diverges far outside the detector): the detector outline on the mosaic
    nx, ny = h["NAXIS1"], h["NAXIS2"]
    ox, oy = mos.all_world2pix(*wcs.all_pix2world([0, nx - 1, nx - 1, 0], [0, 0, ny - 1, ny - 1], 0), 0)
    if not MplPath(np.column_stack([ox, oy])).contains_point((cx, cy)):
        continue                                                 # this exposure does not cover the section center
    sx, sy = mos.all_world2pix(*wcs.all_pix2world([nx / 2, nx / 2 + 100, nx / 2], [ny / 2, ny / 2, ny / 2 + 100], 0), 0)
    rows[round(float(np.degrees(np.arctan2(sy[1] - sy[0], sx[1] - sx[0])) % 180))] += float(row["exptime"])
    cols[round(float(np.degrees(np.arctan2(sy[2] - sy[0], sx[2] - sx[0])) % 180))] += float(row["exptime"])
print("exposures at the section center, detector row direction (deg): exposure time", dict(sorted(rows.items())))
print("                                     detector column direction (deg): exposure time", dict(sorted(cols.items())))
