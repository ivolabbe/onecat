"""Noise model of the detection step (detimage._corrected_noise, step 1) with weight classes or with exposure regions.

Per band, on a section, with onecat's library functions and the pipeline's first-pass blank sky (smoothed S/N above
MASK_SIGMA = 3 times its lower-half sigma, grown by 5 px; no external segmentation map):
  current       rms = 1/sqrt(wht) x Otsu weight-class factor (noise_factors, pixel scale) x kappa
  region_kappa  rms = 1/sqrt(wht) x exposure-region factor (region_noise_factors, pixel scale) x kappa
  region_kernel rms = 1/sqrt(wht) x exposure-region factor measured at the detection-kernel scale (kappa included,
                per region)
kappa: the correlation factor of the detection kernel for the pixel autocorrelation of sci / rms on blank sky in the central 2048 px (ACF_SIZE)
(pixel_autocorrelation, correlation_factor), one per band, as in the pipeline.
Factors are fitted on half A of a 64 px checkerboard and scored on half B: per exposure region the lower-half sigma
of z_s = K * (sci / rms) / ||K|| (1 for a correct model) on blank sky; summaries are the blank-pixel weighted rms over
regions of (sigma - 1) and of (sigma / median - 1), and the median sigma (the absolute calibration).
Usage: python noise_model_compare.py <section dir> <regions dir> <out json> <x0> <y0> <n> <bands>"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

from onecat import (
    correlation_factor,
    noise_factors,
    pixel_autocorrelation,
    region_noise_factors,
    region_rms,
    rescaled_rms,
)
from onecat.noise import RegionNoise

sec, rdir, outf = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
x0, y0, n = (int(v) for v in sys.argv[4:7])
bands = sys.argv[7].split(",")
MASK_SIGMA = 3.0
MIN_HALF = 10000
g = np.exp(-0.5 * (np.arange(-8, 9) / (3.5 / 2.3548)) ** 2)
K = np.outer(g, g) / g.sum() ** 2
KN = float(np.sqrt((K ** 2).sum()))
yy, xx = np.mgrid[:n, :n]
half = ((yy // 64 + xx // 64) % 2).astype(bool)
del yy, xx


def smooth(z: np.ndarray) -> np.ndarray:
    return (fftconvolve(z, K, mode="same") / KN).astype(np.float32)


def kappa(sci: np.ndarray, rms: np.ndarray, fit: np.ndarray, size: int) -> float:
    """The pipeline's correlation factor of the detection kernel, from the autocorrelation of sci / rms on `fit`."""
    ok = np.isfinite(rms) & fit
    z = np.where(ok, sci / np.where(ok, rms, 1.0), 0.0)
    return correlation_factor(K, pixel_autocorrelation(z, ok, size=size))


def lower_sigma_per_region(zs: np.ndarray, reg: np.ndarray, use: np.ndarray, nr: int) -> tuple[np.ndarray, np.ndarray]:
    lab, v = reg[use], zs[use]
    order = np.lexsort((v, lab))
    lab_s, v_s = lab[order], v[order]
    start, stop = np.searchsorted(lab_s, np.arange(nr)), np.searchsorted(lab_s, np.arange(nr), side="right")
    sig = np.full(nr, np.nan)
    for k in np.nonzero(stop - start >= 100)[0]:
        s = v_s[start[k]:stop[k]]
        sig[k] = s[len(s) // 2] - s[int(0.15865 * len(s))]
    return sig, stop - start


res = {"section": [x0, y0, n], "mask_sigma": MASK_SIGMA, "min_half": MIN_HALF, "bands": {}}
for b in bands:
    sci, wht = np.load(sec / f"{b}_sci.npy"), np.load(sec / f"{b}_wht.npy")
    reg = np.load(rdir / f"{b}_regions_{x0}_{y0}_{n}.npz")["regions"].astype(np.int64)
    nr = int(reg.max()) + 1
    cov = (wht > 0) & np.isfinite(sci)
    edge = ndimage.distance_transform_edt(cov) > 20
    z0 = np.where(cov, sci * np.sqrt(np.where(cov, wht, 0)), 0).astype(np.float32)
    zs0 = smooth(z0)
    v = np.sort(zs0[cov & edge][::7])
    s0 = float(v[len(v) // 2] - v[int(0.15865 * len(v))])
    blank = cov & edge & (reg >= 0) & ~ndimage.binary_dilation(zs0 > MASK_SIGMA * s0, iterations=5)
    del zs0, z0
    a_mask, b_mask = blank & ~half, blank & half

    models = {}
    nf = noise_factors(np.where(~half, sci, np.nan), np.where(~half, wht, 0), 3)   # weight classes from half A
    rms = rescaled_rms(wht, nf)
    models["current"] = rms * kappa(sci, rms, a_mask, 2048)
    # region fits: the full image is smoothed, statistics come from the blank pixels of half A only
    rn = region_noise_factors(sci, wht, reg, mask=~a_mask, min_pixels=MIN_HALF, edge=0)
    rms = region_rms(wht, reg, rn)
    models["region_kappa"] = rms * kappa(sci, rms, a_mask, 2048)
    rk = region_noise_factors(sci, wht, reg, mask=~a_mask, kernel=K, min_pixels=MIN_HALF, edge=0)
    models["region_kernel"] = region_rms(wht, reg, RegionNoise(rk.factors, rk.n_blank, rk.measured, rk.fallback))
    out = {}
    for name, rms in models.items():
        ok = np.isfinite(rms) & cov
        zs = smooth(np.where(ok, sci / np.where(ok, rms, 1.0), 0).astype(np.float32))
        sig, cnt = lower_sigma_per_region(zs, reg, b_mask, nr)
        use = (cnt >= MIN_HALF) & np.isfinite(sig)
        w = cnt[use]
        s = sig[use]
        med = float(np.median(s))
        out[name] = {"regions": int(use.sum()), "median_sigma": round(med, 4),
                     "rms_abs_pct": round(float(100 * np.sqrt(np.average((s - 1) ** 2, weights=w))), 2),
                     "rms_rel_pct": round(float(100 * np.sqrt(np.average((s / med - 1) ** 2, weights=w))), 2)}
    out["weight_classes"] = {"thresholds": np.round(nf.thresholds, 2).tolist(), "factors": np.round(nf.factors, 4).tolist()}
    out["blank_pct"] = round(float(100 * blank[cov].mean()), 1)
    res["bands"][b] = out
    print(b, json.dumps(out), flush=True)
Path(outf).write_text(json.dumps(res, indent=1))
