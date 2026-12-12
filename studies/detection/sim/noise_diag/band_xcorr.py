"""Is the excess of G on blank sky real sky signal? Detector noise is independent between bands, sky signal is not:
the cross-correlation of the smoothed S/N images of different bands on blank sky, against the lag and against the
distance to detected sources.

Six wide bands of the v18 UDS section, native, each divided by its weight-map rms, smoothed with a Gaussian of FWHM
3.5 px and scaled to unit lower-half sigma on blank sky. Blank sky as in noise_gauss_diag.py. Per distance class (to
the nearest v18 max-matched segment): the mean cross-band correlation coefficient at lags 0-64 px along x (pairs of
blank pixels), each band's median (pedestal), and the variance of the band average times the number of bands (1 for
independent noise). Light: about 2 GB, a minute or two.
Usage: python band_xcorr.py <out.json>
"""
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

B = Path(os.environ.get("MM_BASE", "/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0")) / "maxmatched_test"
BANDS = ["f115w", "f150w", "f200w", "f277w", "f356w", "f444w"]
LAGS = [0, 2, 4, 8, 16, 32, 64]
SIG = 3.5 / 2.3548


def lower_sigma(x: np.ndarray) -> float:
    return float(np.median(x) - np.percentile(x, 15.865))


seg = fits.getdata(B / "v18/data/flat_fnu/section/segmap_max_matched.fits")
cov = np.ones(seg.shape, bool)
snr = []
for b in BANDS:
    s, w = np.load(B / "v01/section" / f"{b}_sci.npy"), np.load(B / "v01/section" / f"{b}_wht.npy")
    cov &= w > 0
    snr.append(ndimage.gaussian_filter(np.where(w > 0, np.nan_to_num(s) * np.sqrt(np.where(w > 0, w, 0)), 0).astype(np.float32), SIG))
d_any = ndimage.distance_transform_edt(seg == 0).astype(np.float32)
blank = (ndimage.distance_transform_edt(cov) > 20) & ~ndimage.binary_dilation(seg > 0, iterations=10)
for i in range(len(snr)):                                       # unit lower-half sigma, zero median on blank sky
    v = snr[i][blank][::7]
    snr[i] = (snr[i] - np.median(v)) / lower_sigma(v)
classes = {"all blank": blank, "10-20 px": blank & (d_any < 20), "20-40 px": blank & (d_any >= 20) & (d_any < 40),
           ">= 40 px": blank & (d_any >= 40)}
out = {"bands": BANDS, "lags_px": LAGS, "blank_fraction": round(float(blank.mean()), 4), "classes": {}}
for name, m in classes.items():
    r = {"n_pix": int(m.sum()), "median": {b: round(float(np.median(z[m][::5])), 4) for b, z in zip(BANDS, snr)}}
    avg = np.mean([z[m] for z in snr], axis=0)
    r["var_of_band_average_times_n"] = round(float(len(BANDS) * np.var(avg)), 4)
    core = np.abs(avg) < 3 / np.sqrt(len(BANDS))                # without the tail of the average (bright sub-threshold sources)
    r["same_clipped_3sigma"] = round(float(len(BANDS) * np.var(avg[core])) / 0.9733, 4)     # 0.9733: variance of a unit normal cut at 3 sigma
    r["skewness_of_band_average"] = round(float(np.mean((avg - avg.mean()) ** 3) / np.var(avg) ** 1.5), 4)
    r["cross"], r["auto"] = {}, {}
    for lag in LAGS:
        mm_ = m[:, :m.shape[1] - lag] & m[:, lag:] if lag else m
        x = [(z[:, :z.shape[1] - lag] if lag else z)[mm_] for z in snr]
        y = [(z[:, lag:] if lag else z)[mm_] for z in snr]
        cc = [float(np.mean((x[i] - x[i].mean()) * (y[j] - y[j].mean())) / (x[i].std() * y[j].std()))
              for i, j in combinations(range(len(BANDS)), 2)]
        r["cross"][str(lag)] = {"mean": round(float(np.mean(cc)), 4), "min": round(min(cc), 4), "max": round(max(cc), 4)}
        if lag in (0, 8):                                       # per pair: same-detector pairs against SW x LW pairs
            r[f"pairs_lag{lag}"] = {f"{BANDS[i]} x {BANDS[j]}": round(c, 4) for (i, j), c in zip(combinations(range(len(BANDS)), 2), cc)}
        if lag:
            r["auto"][str(lag)] = round(float(np.mean([np.mean((x[i] - x[i].mean()) * (y[i] - y[i].mean())) / (x[i].std() * y[i].std())
                                                        for i in range(len(BANDS))])), 4)
    out["classes"][name] = r
    print(name, json.dumps(r))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
