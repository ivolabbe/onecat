"""Does the empty-aperture noise of aperpy depend on the weight? aperpy measures the scatter of aperture sums of
z = sci sqrt(wht) in random empty apertures over the whole mosaic, one value per diameter, and gives each source the
error sigma_ap / sqrt(w_src), w_src the median weight in a 9 x 9 px box at the source. Here the same sums are binned in
w (10 bins of equal count) to see whether sigma_ap varies with w, and a power law sigma_ap(w) = s0 (w / w_med)^beta is
fitted to the bins.

Native bands of the v20 section (aperpy runs this on PSF-matched bands); empty: the whole box of the largest aperture
outside the segmentation map (as aperpy), inside coverage. Scatter per bin: 1.4826 x MAD of the clipped sums (aperpy
fits a Gaussian to the 3-sigma-clipped sums; the two agree for Gaussian noise).
Usage: python emptyaper_weight.py <out.json> <section dir> <segmap.fits> [bands] [n apertures, default 300000]"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip
from scipy import ndimage
from scipy.optimize import curve_fit
from scipy.signal import fftconvolve

out, sec, segf = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
bands = sys.argv[4].split(",") if len(sys.argv) > 4 else ["f115w", "f200w", "f250m", "f277w", "f300m", "f444w"]
n_ap = int(sys.argv[5]) if len(sys.argv) > 5 else 300000
DIAMS = [0.20, 0.32, 0.50, 0.70]                                 # arcsec
PIX = 0.04
rng = np.random.default_rng(0)
seg0 = fits.getdata(segf) == 0


def disk(d_pix: float) -> np.ndarray:
    n = int(np.ceil(d_pix)) | 1
    y, x = np.mgrid[:n, :n] - n // 2
    return (np.hypot(x, y) <= d_pix / 2).astype(np.float32)


def nmad(x: np.ndarray) -> float:
    c = sigma_clip(x, sigma=3, masked=False)
    return float(1.4826 * np.median(np.abs(c - np.median(c))))


res = {"diameters_arcsec": DIAMS, "bands": {}}
for b in bands:
    sci, wht = np.load(sec / f"{b}_sci.npy"), np.load(sec / f"{b}_wht.npy")
    cov = wht > 0
    z = np.where(cov, np.nan_to_num(sci) * np.sqrt(np.where(cov, wht, 0)), 0).astype(np.float32)
    del sci
    rmax = int(DIAMS[-1] / PIX / 2) + 1
    ok = ndimage.binary_erosion(seg0 & cov, structure=np.ones((2 * rmax + 1,) * 2, bool), border_value=0)
    yy, xx = np.nonzero(ok)
    pick = rng.choice(len(yy), size=min(n_ap, len(yy)), replace=False)
    yy, xx = yy[pick], xx[pick]
    wbox = ndimage.uniform_filter(np.where(cov, wht, 0).astype(np.float64), 9)[yy, xx]   # mean weight in 9 x 9 (median: slow)
    edges = np.quantile(wbox, np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(edges, wbox, side="right") - 1, 0, 9)
    w0 = float(np.median(wbox))
    x = np.array([np.median(wbox[idx == k]) for k in range(10)]) / w0
    rb = {"n_apertures": len(yy), "w_bins_over_wmed": [round(float(v), 3) for v in x], "diam": {}}
    for d in DIAMS:
        s = fftconvolve(z, disk(d / PIX), mode="same")[yy, xx]
        glob = nmad(s)
        per = np.array([nmad(s[idx == k]) for k in range(10)])
        (s0, beta), _ = curve_fit(lambda x, a, bb: a * x ** bb, x, per, p0=(glob, 0.0))
        rb["diam"][str(d)] = {"global": round(glob, 4), "per_bin_over_global": [round(float(v / glob), 4) for v in per],
                              "powerlaw_beta": round(float(beta), 4), "powerlaw_s0_over_global": round(float(s0 / glob), 4),
                              "rms_resid_pct": {"global": round(float(100 * np.sqrt(np.mean((glob / per - 1) ** 2))), 2),
                                                "powerlaw": round(float(100 * np.sqrt(np.mean((s0 * x ** beta / per - 1) ** 2))), 2)},
                              "max_err_of_global_pct": round(float(100 * np.max(np.abs(glob / per - 1))), 1)}
    res["bands"][b] = rb
    print(b, "n", rb["n_apertures"], "w/w_med", rb["w_bins_over_wmed"][0], "-", rb["w_bins_over_wmed"][-1], "|",
          "; ".join(f'{d}": beta {v["powerlaw_beta"]:+.3f}, bins {min(v["per_bin_over_global"]):.3f}-{max(v["per_bin_over_global"]):.3f}, '
                    f'rms global {v["rms_resid_pct"]["global"]}% -> powerlaw {v["rms_resid_pct"]["powerlaw"]}%' for d, v in rb["diam"].items()), flush=True)
    del z, wht, cov, ok
out.write_text(json.dumps(res, indent=1))
