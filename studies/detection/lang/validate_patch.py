"""Validation of the exact-filter detection (onecat.matched; Lang & Hogg 2026) on a mock patch.

Mock: 6 bands of 512 x 512 px with Gaussian PSFs (FWHM 2.0 to 5.6 px), white Gaussian noise with a depth step (right
half 1.6 times shallower in bands 2, 4 and 6), a hole without data in band 1 and band 6 covering 70% of the columns.
Sources are Gaussian point sources (the PSF of each band) at sub-pixel positions on a grid. Bank: flat, red (f_nu ~
lambda^2), blue (lambda^-2) and a line in band 4, with prior weights 0.45, 0.30, 0.20, 0.05.

Checks (numbers in validate_patch.json, figures next to it):
 1. Noise: the scatter of S_k on noise in each depth region, at the step, next to the hole and at the coverage edge, for
    the exact filter and for the stack filter (the S/N stack smoothed with one Gaussian).
 2. G on noise, per pixel over many noise images: P(G > 3), P(G > 4) and the MAD, for union, weighted and bayes; and on
    band-correlated noise with the correlation off and on.
 3. Lang & Hogg Fig. 1: two bands with PSF widths a factor 2 apart and equal single-band S/N; the detection-map S/N
    against detecting on a coadd for coadd weights 0 to 1 (analytic, and measured on injected sources).
 4. Point sources: S at the source over the analytic matched-filter S/N, and F over the true flux (PSF kernels), and the
    efficiency of one Gaussian (FWHM 3.5 px) for every band.
 5. Completeness against the SED slope at equal false detections on noise (the same number per method): union, weighted
    and bayes with PSF kernels, union with one Gaussian, the onecat stack filter on PSF-matched bands, and the positive
    chi-mean with its exact null.
 6. Flux bias of detected sources: the mean of an unbiased flux (true SED and position, PSF kernels) over the true
    flux, by method, for sources at a quadrature S/N of 5.

Usage: python validate_patch.py <out dir> [--quick]
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr

import onecat as oc
from onecat.chimean import ChiMeanImage
from onecat.config import DetectConfig, SegmentConfig
from onecat.detimage import DetectionImage
from onecat.matched import band_correlation, band_maps, gaussian_kernels, template_snr
from onecat.segment import segment
from onecat.significance import gaussian_kernel, kernel_norm, smooth
from onecat.stack import matched_stack
from onecat.templates import Template

log = logging.getLogger("validate_patch")
N = 512
LAM = np.array([1.15, 1.5, 2.0, 2.77, 3.56, 4.44])            # micron, for the SED slopes only
FWHM = np.array([2.0, 2.2, 2.6, 4.0, 4.6, 5.6])               # px
RMS = np.array([1.0, 0.9, 0.8, 0.7, 0.8, 1.0])                # per-pixel noise, deep half
STEP_BANDS = (1, 3, 5)                                         # right half 1.6x shallower
SEG = SegmentConfig()


def gauss_psf(fwhm: float, size: int = 31) -> np.ndarray:
    """Unit-sum circular Gaussian, odd size."""
    s = fwhm / 2.3548
    y, x = np.mgrid[-(size // 2):size // 2 + 1, -(size // 2):size // 2 + 1]
    p = np.exp(-0.5 * (x * x + y * y) / s ** 2)
    return p / p.sum()


def pad_to(k: np.ndarray, size: int) -> np.ndarray:
    """A centered odd kernel zero-padded to size x size."""
    p = (size - k.shape[0]) // 2
    return np.pad(k, p) if p > 0 else k


def rms_maps() -> list[np.ndarray]:
    """Per-band rms with the depth step, the hole (band 1) and the partial coverage (band 6); inf without data."""
    out = []
    for b in range(6):
        r = np.full((N, N), RMS[b], np.float32)
        if b in STEP_BANDS:
            r[:, N // 2:] *= 1.6
        out.append(r)
    out[0][200:280, 120:200] = np.inf
    out[5][:, int(0.7 * N):] = np.inf
    return out


def noise(rng: np.random.Generator, rmss: list[np.ndarray], corr: np.ndarray | None = None) -> list[np.ndarray]:
    """Gaussian pixel noise of the rms maps (0 without data); corr: correlation between bands at the same pixel."""
    z = rng.standard_normal((6, N, N))
    if corr is not None:
        z = np.einsum("bc,cyx->byx", np.linalg.cholesky(corr), z)
    return [np.where(np.isfinite(r), zb * np.where(np.isfinite(r), r, 0), 0).astype(np.float32) for zb, r in zip(z, rmss)]


def render(fluxes: np.ndarray, positions: np.ndarray, fwhm: float) -> np.ndarray:
    """Point sources of a Gaussian PSF at sub-pixel positions (y, x), unit-sum per source times its flux."""
    img = np.zeros((N, N), np.float64)
    s = fwhm / 2.3548
    h = 15
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    for f, (y, x) in zip(fluxes, positions):
        iy, ix = round(y), round(x)
        p = np.exp(-0.5 * ((xx - (x - ix)) ** 2 + (yy - (y - iy)) ** 2) / s ** 2)
        img[iy - h:iy + h + 1, ix - h:ix + h + 1] += f * p / p.sum()
    return img.astype(np.float32)


def bank() -> list[Template]:
    lam0 = 2.77
    return [Template("flat", np.ones(6), 0.45), Template("red", (LAM / lam0) ** 2, 0.30),
            Template("blue", (LAM / lam0) ** -2, 0.20), Template("line_b4", np.eye(6)[3], 0.05)]


def bands_of(scis: list[np.ndarray], rmss: list[np.ndarray]) -> oc.Bands:
    return oc.Bands.from_arrays({f"b{i}": s for i, s in enumerate(scis)}, rmss={f"b{i}": r for i, r in enumerate(rmss)})


def count(img: np.ndarray, thr: float) -> int:
    return len(segment(img, thr, SEG))


def equal_false_threshold(noise_imgs: list[np.ndarray], target: int, lo: float = 1.5, hi: float = 60.0) -> float:
    """The threshold at which the noise images give `target` detections in total (bisection)."""
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if sum(count(i, mid) for i in noise_imgs) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def check_variance(rmss: list[np.ndarray], rng: np.random.Generator, n_real: int) -> dict:
    """1. Scatter of S_k on noise per region, exact against stack filter."""
    psf_k = [gauss_psf(f) for f in FWHM]
    regions = {"deep (left)": (slice(40, 470), slice(40, 200)), "shallow (right)": (slice(40, 470), slice(312, 340)),
               "depth step (+-6 px)": (slice(40, 470), slice(N // 2 - 6, N // 2 + 6)),
               "hole edge, band 1 (ring 0-8 px)": None, "band 6 edge (+-6 px)": (slice(40, 470), slice(352, 364))}
    hole = np.zeros((N, N), bool)
    hole[192:288, 112:208] = True
    hole[200:280, 120:200] = False
    vals = {m: {t: {r: [] for r in regions} for t in ("flat", "line_b4", "blue")} for m in ("exact", "stack")}
    tb = {t.name: t.weights for t in bank()}
    k_stack = gaussian_kernel(3.5)
    for _ in range(n_real):
        sc = noise(rng, rmss)
        nm, wm, om = band_maps(sc, rmss, psf_k)
        for t in vals["exact"]:
            s_ex = template_snr(nm, wm, om, tb[t])[0]
            s_st = smooth(matched_stack(sc, rmss, tb[t]), k_stack) / kernel_norm(k_stack)
            for r, sl in regions.items():
                sel = hole if sl is None else sl
                vals["exact"][t][r].append(s_ex[sel][np.isfinite(s_ex[sel])])
                vals["stack"][t][r].append(s_st[sel][np.isfinite(s_st[sel])])
    return {m: {t: {r: round(float(np.std(np.concatenate(v))), 4) for r, v in d.items()} for t, d in dm.items()}
            for m, dm in vals.items()}


def check_null(rmss: list[np.ndarray], rng: np.random.Generator, n_real: int) -> dict:
    """2. G on noise: pooled tail fractions, for each combination; and band-correlated noise with corr off / on."""
    psf_k = [gauss_psf(f) for f in FWHM]
    out = {}
    data0 = bands_of(noise(rng, rmss), rmss)
    for comb in ("union", "weighted", "bayes"):
        det = DetectionImage.build(data0, bank(), DetectConfig(filter="exact", combine=comb, null="mc"), kernels=psf_k)
        gs = [DetectionImage.build(bands_of(noise(rng, rmss), rmss), bank(), like=det).g for _ in range(n_real)]
        g = np.concatenate([x[x != 0] for x in gs])
        out[comb] = tail_stats(g)
    rcorr = np.eye(6)
    for i, j, c in ((3, 4, 0.20), (4, 5, 0.15), (0, 1, 0.05), (1, 2, 0.08)):
        rcorr[i, j] = rcorr[j, i] = c
    nm, wm, om = band_maps(noise(rng, rmss, rcorr), rmss, psf_k)
    r_meas = band_correlation(nm, wm, om, step=1)
    for name, cmat in (("correlated noise, corr off", None), ("correlated noise, corr on", r_meas)):
        det = DetectionImage.build(bands_of(noise(rng, rmss, rcorr), rmss), bank(),
                                   DetectConfig(filter="exact", combine="union", null="mc"), kernels=psf_k, corr=cmat)
        gs = [DetectionImage.build(bands_of(noise(rng, rmss, rcorr), rmss), bank(), like=det).g for _ in range(n_real)]
        g = np.concatenate([x[x != 0] for x in gs])
        out[name] = tail_stats(g)
    out["measured smoothed band correlation (pairs set)"] = {f"{i}-{j}": round(float(r_meas[i, j]), 3)
                                                             for i, j in ((3, 4), (4, 5), (0, 1), (1, 2), (0, 5))}
    return out


def tail_stats(g: np.ndarray) -> dict:
    mad = 1.4826 * np.median(np.abs(g - np.median(g)))
    return {"n_pixels": int(g.size), "MAD": round(float(mad), 4), "P(G>2) %": round(100 * float((g > 2).mean()), 4),
            "P(G>3) %": round(100 * float((g > 3).mean()), 4), "P(G>4) %": round(100 * float((g > 4).mean()), 5),
            "unit normal": {"P(G>2) %": round(100 * float(ndtr(-2)), 4), "P(G>3) %": round(100 * float(ndtr(-3)), 4),
                            "P(G>4) %": round(100 * float(ndtr(-4)), 5)}}


def check_fig1(rng: np.random.Generator, n_real: int) -> dict:
    """3. Lang & Hogg Fig. 1: detection maps against coadd-then-detect, two bands with PSF sigma 1.5 and 3 px."""
    sa, sb = 1.5, 3.0
    psf_a, psf_b = gauss_psf(sa * 2.3548, 41), gauss_psf(sb * 2.3548, 41)
    na, nb = np.sqrt((psf_a ** 2).sum()), np.sqrt((psf_b ** 2).sum())
    sig_a = 1.0
    sig_b = sig_a * nb / na                                      # equal single-band S/N
    flux = 70.0 * sig_a / na                                     # single-band S/N 70
    w = np.linspace(0, 1, 21)
    cross = (psf_a * psf_b).sum()
    snr_coadd = flux * np.sqrt(w ** 2 * na ** 2 + (1 - w) ** 2 * nb ** 2 + 2 * w * (1 - w) * cross) / np.sqrt(
        w ** 2 * sig_a ** 2 + (1 - w) ** 2 * sig_b ** 2)
    snr_map = flux * np.sqrt(na ** 2 / sig_a ** 2 + nb ** 2 / sig_b ** 2)
    pos = np.array([[y + 0.3, x - 0.2] for y in range(48, N - 40, 64) for x in range(48, N - 40, 64)])
    iy, ix = np.round(pos[:, 0]).astype(int), np.round(pos[:, 1]).astype(int)
    ra, rb = np.full((N, N), sig_a, np.float32), np.full((N, N), sig_b, np.float32)
    meas_map, meas_coadd = [], {float(x): [] for x in w[::5]}
    for _ in range(n_real):
        ima = render(np.full(len(pos), flux), pos, sa * 2.3548) + rng.normal(0, sig_a, (N, N)).astype(np.float32)
        imb = render(np.full(len(pos), flux), pos, sb * 2.3548) + rng.normal(0, sig_b, (N, N)).astype(np.float32)
        nm, wm, om = band_maps([ima, imb], [ra, rb], [psf_a, psf_b])
        meas_map.append(template_snr(nm, wm, om, np.ones(2))[0][iy, ix])
        for x, store in meas_coadd.items():
            psf_c = x * psf_a + (1 - x) * psf_b
            rc = np.full((N, N), np.sqrt(x ** 2 * sig_a ** 2 + (1 - x) ** 2 * sig_b ** 2), np.float32)
            nm, wm, om = band_maps([x * ima + (1 - x) * imb], [rc], [psf_c / psf_c.sum()])
            store.append(template_snr(nm, wm, om, np.ones(1))[0][iy, ix])
    return {"single_band_snr": 70.0, "detection_map_snr_analytic": round(float(snr_map), 3),
            "detection_map_snr_measured_mean": round(float(np.mean(meas_map)), 3),
            "coadd_weights": w.round(3).tolist(), "coadd_snr_analytic": snr_coadd.round(3).tolist(),
            "coadd_snr_best_over_map": round(float(snr_coadd.max() / snr_map), 4),
            "coadd_snr_measured_mean": {str(k): round(float(np.mean(v)), 3) for k, v in meas_coadd.items()}}


def check_point_sources(rmss: list[np.ndarray], rng: np.random.Generator, n_real: int) -> dict:
    """4. S at the source over the analytic matched-filter S/N of a centered source, and F / F_true, with PSF kernels
    and one Gaussian; sources sit 0.25 and 0.35 px off the pixel center, so the noise-free S shows the sub-pixel loss."""
    pos = np.array([[y + 0.25, x - 0.35] for y in range(40, 200, 40) for x in range(40, 220, 40)])  # deep, all bands
    iy, ix = np.round(pos[:, 0]).astype(int), np.round(pos[:, 1]).astype(int)
    t = bank()[0].weights                                         # flat SED, flux 50 in every band (S/N ~ 30)
    f = 50.0
    out = {}
    for kname, kern in (("psf", [gauss_psf(x) for x in FWHM]), ("gauss3.5", gaussian_kernels(6, 3.5))):
        psf = [gauss_psf(x) for x in FWHM]
        num = sum(t[b] * f * (pad_to(kern[b], 31) * psf[b]).sum() / RMS[b] ** 2 for b in range(6))
        den = sum(t[b] ** 2 * (kern[b] ** 2).sum() / RMS[b] ** 2 for b in range(6))
        s_exp = num / np.sqrt(den)
        best = np.sqrt(sum(f ** 2 * (psf[b] ** 2).sum() / RMS[b] ** 2 for b in range(6)))
        clean = [render(np.full(len(pos), f), pos, FWHM[b]) for b in range(6)]
        nm, wm, om = band_maps(clean, rmss, kern)
        s_clean = template_snr(nm, wm, om, t)[0][iy, ix]
        s_m, f_m = [], []
        for _ in range(n_real):
            sc = [render(np.full(len(pos), f), pos, FWHM[b]) + nz for b, nz in enumerate(noise(rng, rmss))]
            nm, wm, om = band_maps(sc, rmss, kern)
            s, fl, _ = template_snr(nm, wm, om, t)
            s_m.append(s[iy, ix])
            f_m.append(fl[iy, ix])
        out[kname] = {"S_measured_over_analytic": round(float(np.mean(s_m) / s_exp), 4),
                      "S_noise_free_over_analytic": round(float(np.mean(s_clean) / s_exp), 4),
                      "S_measured_over_noise_free": round(float(np.mean(s_m) / np.mean(s_clean)), 4),
                      "F_over_true": round(float(np.mean(f_m) / f), 4),
                      "efficiency_over_matched_filter": round(float(s_exp / best), 4)}
    return out


def check_completeness(rmss: list[np.ndarray], rng: np.random.Generator, n_noise: int, n_real: int) -> dict:
    """5 and 6. Completeness against SED slope at equal false detections, and the flux bias of detected sources."""
    psf_k = [gauss_psf(f) for f in FWHM]
    worst = FWHM.max()
    match_k = [gauss_psf(np.sqrt(max(worst ** 2 - f ** 2, 0.01)), 31) for f in FWHM]
    k35 = gaussian_kernel(3.5).astype(np.float64)
    from scipy.signal import fftconvolve
    kappa = [np.sqrt((fftconvolve(k35, k) ** 2).sum()) / kernel_norm(k35) for k in match_k]   # rms x corr (v21)
    rms_m = [np.where(np.isfinite(r), r * kp, np.inf).astype(np.float32) for r, kp in zip(rmss, kappa)]

    def psf_match(sc: list[np.ndarray]) -> list[np.ndarray]:
        return [gaussian_filter(s, np.sqrt(max(worst ** 2 - f ** 2, 0.01)) / 2.3548, mode="constant") for s, f in zip(sc, FWHM)]

    n0 = noise(rng, rmss)
    cfgs = {"union (PSF kernels)": ("exact", "union", psf_k), "weighted (PSF kernels)": ("exact", "weighted", psf_k),
            "bayes (PSF kernels)": ("exact", "bayes", psf_k), "union (one Gaussian 3.5 px)": ("exact", "union", None)}
    dets = {name: DetectionImage.build(bands_of(n0, rmss), bank(), DetectConfig(filter="exact", combine=c, null="mc"),
                                       kernels=k) for name, (_, c, k) in cfgs.items()}
    dets["stack, PSF-matched (onecat default)"] = DetectionImage.build(bands_of(psf_match(n0), rms_m), bank(), DetectConfig())
    chi = ChiMeanImage.build(bands_of(n0, rmss), DetectConfig(), positive=True, scale="exact")

    def images(sc: list[np.ndarray]) -> dict[str, np.ndarray]:
        out = {}
        for name, d in dets.items():
            if name.startswith("stack"):
                out[name] = DetectionImage.build(bands_of(psf_match(sc), rms_m), bank(), like=d).g
            else:
                out[name] = DetectionImage.build(bands_of(sc, rmss), bank(), like=d).g
        out["positive chi-mean (exact null)"] = ChiMeanImage.build(bands_of(sc, rmss), like=chi).image
        return out

    noise_imgs = [images(noise(rng, rmss)) for _ in range(n_noise)]
    target = 2 * n_noise                                           # 2 false detections per 512^2 noise image
    thr = {m: equal_false_threshold([x[m] for x in noise_imgs], target) for m in noise_imgs[0]}
    log.info("equal-false thresholds: %s", {k: round(v, 3) for k, v in thr.items()})
    false_counts = {m: sum(count(x[m], thr[m]) for x in noise_imgs) for m in thr}
    slopes = np.arange(-4.0, 6.5, 1.0)
    pos = np.array([[y + 0.3, x - 0.2] for y in range(36, N - 30, 44) for x in range(36, N - 30, 44)])
    iy, ix = np.round(pos[:, 0]).astype(int), np.round(pos[:, 1]).astype(int)
    norm_psf = [np.sqrt((gauss_psf(f) ** 2).sum()) for f in FWHM]
    sed_list = [(f"slope {a:+.0f}", (LAM / 2.77) ** a) for a in slopes] + [("line in band 4", np.eye(6)[3]),
                                                                           ("line in band 2", np.eye(6)[1])]
    res = {m: {"completeness": [], "flux_ratio_detected": []} for m in thr}
    for name, sed in sed_list:
        hits = {m: [] for m in thr}
        ratio = {m: [] for m in thr}
        for _ in range(n_real):
            snr2 = sum((sed[b] * norm_psf[b] / np.where(np.isfinite(rmss[b][iy, ix]), rmss[b][iy, ix], np.inf)) ** 2
                       for b in range(6))
            flux = 5.0 / np.sqrt(snr2)                             # quadrature S/N 5 with PSF filters at each position
            sc = [render(flux * sed[b], pos, FWHM[b]) + nz for b, nz in enumerate(noise(rng, rmss))]
            nm, wm, om = band_maps(sc, rmss, psf_k)
            f_true_sed = template_snr(nm, wm, om, sed)[1][iy, ix] / flux     # unbiased flux of the true SED
            for m, img in images(sc).items():
                o = segment(img, thr[m], SEG).objects
                if len(o):
                    d = np.hypot(np.asarray(o["x"])[None, :] - pos[:, 1:2], np.asarray(o["y"])[None, :] - pos[:, 0:1])
                    hit = d.min(axis=1) < 2.5
                else:
                    hit = np.zeros(len(pos), bool)
                hits[m].append(hit)
                ratio[m].append(f_true_sed[hit])
        for m in thr:
            res[m]["completeness"].append(round(float(np.mean(np.concatenate(hits[m]))), 4))
            res[m]["flux_ratio_detected"].append(round(float(np.mean(np.concatenate(ratio[m]))), 4))
    return {"seds": [n for n, _ in sed_list], "thresholds": {k: round(v, 4) for k, v in thr.items()},
            "false_detections_at_threshold": false_counts, "noise_images": len(noise_imgs),
            "false_detections_per_image": 2, "quadrature_snr": 5.0, "methods": res}


def figures(out: Path, r: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f1 = r["fig1"]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    scale = 100.0 / f1["detection_map_snr_analytic"]
    ax.axhline(100, ls="--", color="#257de0", label="detection maps (analytic)")
    ax.plot(f1["coadd_weights"], np.array(f1["coadd_snr_analytic"]) * scale, color="#e03e45",
            label="coadd, then detect (analytic)")
    ax.plot([float(k) for k in f1["coadd_snr_measured_mean"]], np.array(list(f1["coadd_snr_measured_mean"].values())) * scale,
            "o", color="#e03e45", label="coadd, then detect (measured)")
    ax.plot([0.5], [f1["detection_map_snr_measured_mean"] * scale], "s", color="#257de0", label="detection maps (measured)")
    ax.axhline(70 * scale, ls=":", color="0.4", label="single-band S/N")
    ax.set_xlabel("coadd weight of band A (PSF sigma 1.5 px; band B 3 px)")
    ax.set_ylabel("detection S/N (detection maps = 100)")
    ax.set_ylim(62, 104)
    ax.legend(frameon=False, fontsize=8, loc="lower center")
    fig.tight_layout()
    fig.savefig(out / "fig1_coadd.png", dpi=130)

    c = r["completeness"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(c["seds"]))
    cols = ["#257de0", "#00b894", "#e03e45", "#8e44ad", "#555555", "#f2a600"]
    for (m, v), col in zip(c["methods"].items(), cols):
        axes[0].plot(x, 100 * np.array(v["completeness"]), "o-", color=col, label=m)
        axes[1].plot(x, v["flux_ratio_detected"], "o-", color=col, label=m)
    for ax in axes:
        ax.set_xticks(x, c["seds"], rotation=60, fontsize=8)
        ax.set_xlabel("injected SED: f_nu proportional to wavelength^slope, or one line")
    axes[0].set_ylabel("completeness at quadrature S/N 5 (%)")
    axes[1].set_ylabel("mean flux / true flux of detected sources")
    axes[1].axhline(1.0, color="0.6", lw=0.8)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("equal false detections on noise (2 per 512^2 image)", fontsize=9)
    axes[1].set_title("flux of the true SED at the true position (unbiased before selection)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "completeness_bias.png", dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    q = a.quick
    t0 = time.time()
    rng = np.random.default_rng(2026)
    rmss = rms_maps()
    r = {}
    r["variance"] = check_variance(rmss, rng, 2 if q else 8)
    log.info("variance: %s (%.0f s)", r["variance"], time.time() - t0)
    r["null"] = check_null(rmss, rng, 3 if q else 16)
    log.info("null: %s (%.0f s)", r["null"], time.time() - t0)
    r["fig1"] = check_fig1(rng, 2 if q else 6)
    log.info("fig1: %s (%.0f s)", {k: v for k, v in r["fig1"].items() if "weights" not in k}, time.time() - t0)
    r["point_sources"] = check_point_sources(rmss, rng, 4 if q else 16)
    log.info("point sources: %s (%.0f s)", r["point_sources"], time.time() - t0)
    r["completeness"] = check_completeness(rmss, rng, 4 if q else 16, 2 if q else 8)
    log.info("completeness: %s (%.0f s)", r["completeness"], time.time() - t0)
    r["seconds"] = round(time.time() - t0)
    (out / "validate_patch.json").write_text(json.dumps(r, indent=1))
    figures(out, r)
    log.info("done in %.0f s", time.time() - t0)


if __name__ == "__main__":
    main()
