"""Out to which lag must the pixel autocorrelation be measured to predict the noise in a circular aperture, and how
does the prediction compare with random apertures?

Four bands of the v18 UDS section, native pixels (40 mas), z = sci * sqrt(wht) scaled to unit lower-half sigma on
blank sky (the v18 max-matched segmentation map grown 10 px, 20 px inside coverage).
  closed form   noise of the aperture sum over its white-noise value sqrt(N): sqrt(sum_lag rho(lag) A(lag) / N), with
                rho the masked autocorrelation of z on blank sky kept within +-R px and A the autocorrelation of the
                aperture mask (the number of pixel pairs at that lag; zero beyond the diameter)
  random        the same ratio measured directly: lower-half sigma of the sums in apertures that lie fully on blank
                sky, over sqrt(N)
for D = 5 px (0.20 arcsec), 8 px (0.32 arcsec), 12.5 px (0.50 arcsec) and for the detection kernel (Gaussian, FWHM 3.5 px;
its "A" is the kernel's autocorrelation). Light: about 1.5 GB, under a minute.
Usage: python aperture_noise_scales.py <out.json>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage
from scipy.signal import fftconvolve

B = Path(os.environ.get("MM_BASE", "/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0")) / "maxmatched_test"
BANDS = ["f115w", "f200w", "f277w", "f444w"]
RS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
RMAX = 32


def lower_sigma(x: np.ndarray) -> float:
    return float(np.median(x) - np.percentile(x, 15.865))


def disk(d: float) -> np.ndarray:
    n = int(np.ceil(d)) | 1
    y, x = np.mgrid[:n, :n] - n // 2
    return (np.hypot(x, y) <= d / 2).astype(float)


def masked_acf(z: np.ndarray, m: np.ndarray, r: int) -> np.ndarray:
    """Autocorrelation of z over pixel pairs that are both in the mask, within +-r px, unit at zero lag."""
    zm, mf = np.where(m, z, 0).astype(np.float64), m.astype(np.float64)
    zm -= mf * (zm.sum() / mf.sum())
    f = lambda a: np.fft.fftshift(np.fft.irfft2(np.abs(np.fft.rfft2(a)) ** 2, s=a.shape))
    acf = f(zm) / np.maximum(f(mf), 1)
    cy, cx = acf.shape[0] // 2, acf.shape[1] // 2
    return acf[cy - r:cy + r + 1, cx - r:cx + r + 1] / acf[cy, cx]


seg = fits.getdata(B / "v18/data/flat_fnu/section/segmap_max_matched.fits")
grown = ndimage.binary_dilation(seg > 0, iterations=10)
g = np.exp(-0.5 * (np.arange(-8, 9) / (3.5 / 2.3548)) ** 2)
shapes = {"D020 (5 px)": disk(5.0), "D032 (8 px)": disk(8.0), "D050 (12.5 px)": disk(12.5), "detection kernel": np.outer(g, g) / g.sum() ** 2}
yy, xx = np.mgrid[-RMAX:RMAX + 1, -RMAX:RMAX + 1]
lag = np.maximum(np.abs(yy), np.abs(xx))
out = {"bands": BANDS, "R_px": RS, "results": {}}
for b in BANDS:
    s, w = np.load(B / "v01/section" / f"{b}_sci.npy"), np.load(B / "v01/section" / f"{b}_wht.npy")
    blank = (ndimage.distance_transform_edt(w > 0) > 20) & ~grown
    z = np.where(w > 0, np.nan_to_num(s) * np.sqrt(np.where(w > 0, w, 0)), 0).astype(np.float32)
    v = z[blank][::7]
    z = (z - np.median(v)) / lower_sigma(v)
    rho = masked_acf(z, blank, RMAX)
    res = {"rho_1px": round(float(rho[RMAX, RMAX + 1]), 4), "rho_by_lag_x": {str(k): round(float(rho[RMAX, RMAX + k]), 4) for k in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)}}
    for name, a in shapes.items():
        aa = fftconvolve(a, a[::-1, ::-1])                       # pixel pairs of the shape by lag
        h = aa.shape[0] // 2
        full = np.zeros_like(rho); full[RMAX - h:RMAX + h + 1, RMAX - h:RMAX + h + 1] = aa
        white = float((a ** 2).sum())
        closed = {str(r): round(float(np.sqrt(max((rho * full)[lag <= r].sum(), 0) / white)), 4) for r in RS}
        if name.startswith("D"):
            sums = fftconvolve(z, a, mode="same")
            ok = ndimage.binary_erosion(blank, structure=a > 0)[::4, ::4]
            rnd = lower_sigma(sums[::4, ::4][ok]) / np.sqrt(white)
            n_ap = int(ok.sum())
        else:
            sm = fftconvolve(z, a, mode="same")[::3, ::3][blank[::3, ::3]]
            rnd, n_ap = lower_sigma(sm) / np.sqrt(white), int(blank[::3, ::3].sum())
        res[name] = {"closed_form_by_R": closed, "random": round(float(rnd), 4), "n_random": n_ap}
    out["results"][b] = res
    print(b, json.dumps(res))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
