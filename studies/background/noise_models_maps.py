"""Noise and background offset per exposure region for four noise models of a band, as maps and summaries.

Models (fitted on half A of a 64 px checkerboard, scored on half B):
  wht            rms = 1/sqrt(wht)
  aperpy         rms = 1/sqrt(wht) x aperpy's weight-class factor (build_detection.scaled_chi_mean steps: multi-Otsu
                 classes of the weights, Gaussian fit to the negative half of sci / rms_norm, mean fixed in class 1
                 only); classes and factors from the section's half A, not the full mosaic
  onecat_now     rms = 1/sqrt(wht) x onecat weight-class factor (noise_factors) x kappa (detimage._corrected_noise)
  onecat_region  rms = 1/sqrt(wht) x factor per exposure region measured at the detection-kernel scale
                 (region_noise_factors with the kernel)
Blank sky: the pipeline's first pass on the weight-map S/N (smoothed S/N above 3 x its lower-half sigma, grown 5 px),
20 px inside the coverage; no external segmentation map. Per exposure region with at least MIN_HALF blank pixels in
half B: sigma (lower-half sigma of z_s = K * (sci / rms) / ||K||) and offset (median of z_s); noise = sigma / median
sigma - 1, offset = median / median sigma (detection sigma of that model). Summaries are blank-pixel weighted rms
over regions; median sigma is the absolute calibration (1 for a correct model).
Usage: python noise_models_maps.py <section dir> <regions dir> <out dir> <x0> <y0> <n> <bands> [fwhm px, default 4] [-v]
(-v: the log on the screen too; <out dir>/run.log always gets it)
Writes noise_models.json, noise_models.png and offset_models.png (rows: bands, columns: models) into <out dir>."""
import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.modeling.fitting import LevMarLSQFitter
from astropy.modeling.models import Gaussian1D
from astropy.stats import sigma_clipped_stats
from scipy import ndimage
from scipy.signal import fftconvolve
from skimage.filters import threshold_multiotsu

from onecat import (
    correlation_factor,
    noise_factors,
    pixel_autocorrelation,
    region_noise_factors,
    region_rms,
    rescaled_rms,
)
from onecat.logs import setup_logging

VERBOSE = "-v" in sys.argv
argv = [a for a in sys.argv if a != "-v"]
sec, rdir, out = Path(argv[1]), Path(argv[2]), Path(argv[3])
x0, y0, n = (int(v) for v in argv[4:7])
bands = argv[7].split(",")
FWHM = float(argv[8]) if len(argv) > 8 else 4.0                  # onecat default detection Gaussian since c323287
MASK_SIGMA = 3.0
MIN_HALF = 10000 if n > 4096 else 5000
DS = max(1, n // 1024)
MODELS = {"wht": "1/sqrt(wht)", "onecat_now": "onecat now (classes x kappa)", "aperpy": "aperpy weight classes",
          "onecat_region": "onecat exposure regions"}
r = int(np.ceil(2 * FWHM))
g = np.exp(-0.5 * (np.arange(-r, r + 1) / (FWHM / 2.3548)) ** 2)
K = np.outer(g, g) / g.sum() ** 2
KN = float(np.sqrt((K ** 2).sum()))
yy, xx = np.mgrid[:n, :n]
half = ((yy // 64 + xx // 64) % 2).astype(bool)
del yy, xx
out.mkdir(parents=True, exist_ok=True)
setup_logging(out / "run.log", VERBOSE, extra=("noise_models",))
log = logging.getLogger("noise_models")


def smooth(z: np.ndarray) -> np.ndarray:
    return (fftconvolve(z, K, mode="same") / KN).astype(np.float32)


def aperpy_rms(sci: np.ndarray, wht: np.ndarray, use: np.ndarray, nreg: int = 3) -> tuple[np.ndarray, dict]:
    """aperpy's scaled_chi_mean renormalization with classes and fits from the pixels in `use`."""
    w = wht[use & (wht != 0)]
    thresholds = threshold_multiotsu(w, nreg)
    regions = np.digitize(wht, bins=thresholds) + 1
    regions[wht == 0] = 0
    rms = np.where((wht == 0) | np.isnan(wht), np.inf, 1. / np.sqrt(np.where(wht > 0, wht, 1))).astype(np.float32)
    rms_norm_value = float(np.min(rms[(regions != 0) & use]))
    sci_norm = sci / (rms / rms_norm_value)
    factors = []
    for i in range(1, nreg + 1):
        v = sci_norm[(regions == i) & use]
        _, _, std_est = sigma_clipped_stats(v)
        hist1, bins = np.histogram(v, bins=200, range=[-6 * std_est, 6 * std_est])
        centers = (bins[1:] + bins[:-1]) / 2.
        model = Gaussian1D(amplitude=np.max(hist1) * 0.9, mean=0, stddev=1.0 * std_est)
        if i == 1:
            model.mean.fixed = True
        fit = LevMarLSQFitter()(model, centers[centers < 0.05 * std_est], hist1[centers < 0.05 * std_est])
        factors.append(float(fit.stddev.value) / rms_norm_value)
    f = np.ones(nreg + 1)
    f[1:] = factors
    return rms * f[regions], {"thresholds": np.round(thresholds, 2).tolist(), "factors": np.round(factors, 4).tolist()}


def kappa(sci: np.ndarray, rms: np.ndarray, fit: np.ndarray) -> float:
    ok = np.isfinite(rms) & fit
    z = np.where(ok, sci / np.where(ok, rms, 1.0), 0.0)
    return correlation_factor(K, pixel_autocorrelation(z, ok, size=min(n, 2048)))


def per_region(zs: np.ndarray, reg: np.ndarray, use: np.ndarray, nr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lab, v = reg[use], zs[use]
    order = np.lexsort((v, lab))
    lab_s, v_s = lab[order], v[order]
    start, stop = np.searchsorted(lab_s, np.arange(nr)), np.searchsorted(lab_s, np.arange(nr), side="right")
    med, sig = np.full(nr, np.nan), np.full(nr, np.nan)
    for k in np.nonzero(stop - start >= 100)[0]:
        s = v_s[start[k]:stop[k]]
        med[k] = s[len(s) // 2]
        sig[k] = med[k] - s[int(0.15865 * len(s))]
    return med, sig, stop - start


res = {"section": [x0, y0, n], "fwhm_px": FWHM, "mask_sigma": MASK_SIGMA, "min_half": MIN_HALF, "bands": {}}
maps = {}
for b in bands:
    sci, wht = np.load(sec / f"{b}_sci.npy"), np.load(sec / f"{b}_wht.npy")
    reg = np.load(rdir / f"{b}_regions_{x0}_{y0}_{n}.npz")["regions"].astype(np.int64)
    nr = int(reg.max()) + 1
    cov = (wht > 0) & np.isfinite(sci)
    sci = np.where(cov, sci, 0).astype(np.float32)
    inner = ndimage.distance_transform_edt(cov) > 20
    zs0 = smooth(sci * np.sqrt(np.where(cov, wht, 0)).astype(np.float32))
    v = np.sort(zs0[cov & inner][::7])
    s0 = float(v[len(v) // 2] - v[int(0.15865 * len(v))])
    blank = cov & inner & (reg >= 0) & ~ndimage.binary_dilation(zs0 > MASK_SIGMA * s0, iterations=5)
    del zs0, v
    fit_a, score_b = blank & ~half, blank & half
    rms_w = np.where(cov, 1.0 / np.sqrt(np.where(cov, wht, 1)), np.inf).astype(np.float32)
    models = {"wht": rms_w}
    models["aperpy"], ap = aperpy_rms(sci, wht, ~half & cov)
    nf = noise_factors(np.where(~half, sci, np.nan), np.where(~half, wht, 0), 3)
    rms = rescaled_rms(wht, nf)
    models["onecat_now"] = rms * kappa(sci, rms, fit_a)
    rn = region_noise_factors(sci, wht, reg, mask=~fit_a, kernel=K, min_pixels=MIN_HALF, edge=0)
    models["onecat_region"] = region_rms(wht, reg, rn)
    out_b = {"aperpy_classes": ap, "onecat_classes": {"thresholds": np.round(nf.thresholds, 2).tolist(),
                                                      "factors": np.round(nf.factors, 4).tolist()},
             "blank_pct": round(float(100 * blank[cov].mean()), 1)}
    regd = reg[::DS, ::DS]
    maps[b] = {}
    for name, rms in models.items():
        ok = np.isfinite(rms) & cov
        zs = smooth(np.where(ok, sci / np.where(ok, rms, 1.0), 0).astype(np.float32))
        med, sig, cnt = per_region(zs, reg, score_b, nr)
        del zs
        use = (cnt >= MIN_HALF) & np.isfinite(sig)
        w = cnt[use]
        s_med = float(np.median(sig[use]))
        noise = sig / s_med - 1
        offset = med / s_med
        out_b[name] = {"regions": int(use.sum()), "median_sigma": round(s_med, 4),
                       "noise_rms_pct": round(float(100 * np.sqrt(np.average(noise[use] ** 2, weights=w))), 2),
                       "abs_rms_pct": round(float(100 * np.sqrt(np.average((sig[use] - 1) ** 2, weights=w))), 2),
                       "offset_mean_sig": round(float(np.average(offset[use], weights=w)), 3),
                       "offset_rms_sig": round(float(np.sqrt(np.average((offset[use] - np.average(offset[use], weights=w)) ** 2, weights=w))), 3)}
        for key, val in (("noise", noise), ("offset", offset)):
            paint = np.full(nr + 1, np.nan, np.float32)
            paint[:nr][use] = val[use]
            maps[b][f"{name}_{key}"] = np.where(regd >= 0, paint[np.where(regd >= 0, regd, nr)], np.nan)
    res["bands"][b] = out_b
    log.info("%s %s", b, json.dumps({k: out_b[k] for k in MODELS}))
(out / "noise_models.json").write_text(json.dumps(res, indent=1))

cmap = plt.get_cmap("RdBu_r").copy()
cmap.set_bad("#d9d9d9")
for key, scale, lim, unit, fname in (("noise", 100, 30, "noise / model median - 1 (%)", "noise_models.png"),
                                     ("offset", 1, 0.1, "offset, median of z_s (detection sigma of the model)", "offset_models.png")):
    fig, axes = plt.subplots(len(bands), len(MODELS), figsize=(3.3 * len(MODELS), 3.4 * len(bands)), constrained_layout=True,
                             squeeze=False)
    for row, b in zip(axes, bands):
        for ax, (name, label) in zip(row, MODELS.items()):
            s = res["bands"][b][name]
            im = ax.imshow(scale * maps[b][f"{name}_{key}"], origin="lower", cmap=cmap, vmin=-lim, vmax=lim,
                           interpolation="nearest", extent=(0, n, 0, n))
            if key == "noise":
                t = f"rms {s['noise_rms_pct']}%, median sigma {s['median_sigma']:.3f}"
            else:
                t = f"mean {s['offset_mean_sig']:+.3f}, scatter {s['offset_rms_sig']:.3f}"
            ax.set_title(f"{b.upper()}, {label}\n{t}", fontsize=8.5)
            ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.6, label=unit)
    fig.suptitle(f"Per exposure region, half B of a 64 px checkerboard (fits on half A); section {n}² at ({x0}, {y0}); "
                 f"Gaussian FWHM {FWHM:g} px; gray: fewer than {MIN_HALF} blank pixels", fontsize=10)
    fig.savefig(out / fname, dpi=90)
    plt.close(fig)
