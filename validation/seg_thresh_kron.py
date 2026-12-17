"""Which segment gives the best Kron photometry? Injections into one real detection map.

    PYTHONPATH=<onecat>/src:<onecat>/validation python seg_thresh_kron.py <section dir> <output dir> [n per cell]

The detection map D, its noise autocorrelation, the PSF and the methods are those of seg_methods.py (the real F444W noise
of a UDS n3.0 section (the whole 4096^2), smoothed with the 4 px detection kernel, unit local noise; F444W STDPSF at 40
mas). Sersic sources (n = 1, 2, 4; unit total, onecat.inject.render_source) of S/N 3-1000 (the peak of D), half-light
radius re 0.1-10 px and axis ratio q = b/a 1, 0.5, 0.2 (random angle) are added at empty positions, to the image and to D. Per
injection: SEP on D at T = 4 (onecat.segment, MINERVA deblending), the segment at the injection, then each method of
seg_methods.METHODS, with x, y, a, b, theta measured on its segment. Kron photometry as aperpy's source_extract.py:
sep.kron_radius at r = 6 on the unsmoothed image with the other segments masked (segmap, seg_id), aperture
max(2.5 kron, 1.0) in a, b units, sep.sum_ellipse. Size: r50 = sep.flux_radius at 0.5 of the Kron flux within 6a (aperpy's call), with the segment
masks. The reference of both is the same rule on the noiseless source with its exact moments (ideal). a_trunc is a
diagnostic: the moments of the noiseless source inside the measured segment, so a / a_trunc is the effect of noise and
deblending on a, and a_trunc / a_true the effect of cutting the profile at the segment edge. Medians, NMAD and outlier fractions are the metrics: a few catastrophic cases make an RMS
meaningless at this sample size.

Writes <output dir>/injections.ecsv (one row per injection and method) and summary.json.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.signal import fftconvolve
from seg_methods import METHODS, T_DET, prepare, segmentations

SNR = [3, 5, 7, 10, 20, 50, 100, 300, 1000]
N_SERSIC = [1.0, 2.0, 4.0]
RE = [0.1, 0.3, 1.0, 2.0, 4.0, 10.0]
Q = [1.0, 0.5, 0.2]
HALF = 160                     # window half-size (px)
log = logging.getLogger("seg_thresh_kron")
_G: dict = {}


def moments(img: np.ndarray, mask: np.ndarray) -> tuple[float, float, float, float, float]:
    """x, y, a, b, theta of the image's pixels in mask, weighted by value (as SEP)."""
    yy, xx = np.nonzero(mask)
    w = img[yy, xx].astype(float)
    sw = w.sum()
    mx, my = (w * xx).sum() / sw, (w * yy).sum() / sw
    x2, y2 = (w * (xx - mx) ** 2).sum() / sw, (w * (yy - my) ** 2).sum() / sw
    xy = (w * (xx - mx) * (yy - my)).sum() / sw
    half, root = 0.5 * (x2 + y2), np.sqrt(0.25 * (x2 - y2) ** 2 + xy**2)
    return mx, my, np.sqrt(half + root), np.sqrt(max(half - root, 0.0)), 0.5 * np.arctan2(2 * xy, x2 - y2)


def kron_flux(img, x, y, a, b, theta, segmap=None, seg_id=None) -> tuple[float, float]:
    """aperpy's Kron flux and radius (circularized, px)."""
    import sep

    d = np.ascontiguousarray(img, np.float64)
    kw = {} if segmap is None else {"segmap": np.ascontiguousarray(segmap, np.int32), "seg_id": np.array([seg_id])}
    th = float(np.clip(theta, -np.pi / 2, np.pi / 2))
    kr, _ = sep.kron_radius(d, np.array([x]), np.array([y]), np.array([a]), np.array([b]), np.array([th]), 6.0, **kw)
    kr = np.nan_to_num(kr, nan=0.0) * 2.5
    kr = np.maximum(kr, 1.0)
    f, _, _ = sep.sum_ellipse(d, np.array([x]), np.array([y]), np.array([a]), np.array([b]), np.array([th]), kr,
                              subpix=0, **kw)
    return float(f[0]), float(kr[0] * np.sqrt(a * b))


def r50(img, x, y, a, b, flux, segmap=None, seg_id=None) -> float:
    """aperpy's half-light radius: sep.flux_radius at 0.5 of the given (Kron) flux within 6 a, other segments masked."""
    import sep

    d = np.ascontiguousarray(img, np.float64)
    kw = {} if segmap is None else {"segmap": np.ascontiguousarray(segmap, np.int32), "seg_id": np.array([seg_id])}
    r, _ = sep.flux_radius(d, np.array([x]), np.array([y]), np.array([6.0 * a]), 0.5, normflux=np.array([flux]),
                           subpix=5, **kw)
    return float(r[0])


def _init(section: str) -> None:
    _G.update(prepare(Path(section)))


def one(job: tuple) -> list[dict]:
    """All thresholds for one injection."""
    from onecat import SegmentConfig
    from onecat.inject.render import render_source
    from onecat.segment import segment

    i, x0, y0, snr, sersic, re, q, theta = job
    sci, kern = _G["sci"], _G["kernel"]
    ix, iy = int(x0), int(y0)
    win = (slice(iy - HALF, iy + HALF + 1), slice(ix - HALF, ix + HALF + 1))
    sk = _G["sigmap"][win]                             # local noise of the smoothed map
    n = 2 * HALF + 1
    src = render_source(_G["psf"], (n, n), HALF + (x0 - ix), HALF + (y0 - iy), re, sersic, q, theta)
    src_d = fftconvolve(src, kern, mode="same") / sk
    flux = snr / src_d.max()                           # total flux (image units) for a peak S/N on D
    img = sci[win] + flux * src
    det = fftconvolve(img, kern, mode="same") / sk
    xs, ys = HALF + (x0 - ix), HALF + (y0 - iy)
    # ideal: the noiseless source, its moments over every pixel above 1e-4 of its peak, Kron on it alone
    ok = src_d > 1e-4 * src_d.max()
    mx, my, ta, tb, tth = moments(src_d, ok)
    f_ideal, kr_ideal = kron_flux(flux * src, mx, my, ta, tb, tth)
    r50_ideal = r50(flux * src, mx, my, ta, tb, f_ideal)
    base = {"i": i, "snr": snr, "n": sersic, "re": re, "q": q, "theta": theta, "flux": flux, "a_true": ta, "b_true": tb,
                "f_ideal": f_ideal / flux, "kr_ideal": kr_ideal, "r50_ideal": r50_ideal}
    seg = segment(det, T_DET, SegmentConfig())
    lab = int(seg.segmap[round(ys), round(xs)])
    if lab == 0 and len(seg):                          # nearest object within 3 px + re
        d = np.hypot(np.asarray(seg.objects["x"]) - xs, np.asarray(seg.objects["y"]) - ys)
        j = int(np.argmin(d))
        lab = j + 1 if d[j] <= 3 + re else 0
    rows = []
    segs = segmentations(det, seg, _G["acf"], _G["profile"]) if lab > 0 else {}
    for m in METHODS:
        row = dict(base, method=m, detected=lab > 0)
        if lab > 0:
            s = segs[m]
            o = s.objects[lab - 1]
            x, y, a, b, th = (float(o[k]) for k in ("x", "y", "a", "b", "theta"))
            f, kr = kron_flux(img, x, y, a, b, th, s.segmap, lab)
            own = s.segmap == lab
            a_trunc = moments(np.clip(flux * src_d, 0, None), own)[2]
            row.update(x_err=float(np.hypot(x - xs, y - ys)), a=a, b=b, f_kron=f / flux, kr=kr,
                       a_trunc=a_trunc, r50=r50(img, x, y, a, b, f, s.segmap, lab),
                       npix=int(own.sum()), frac_in_seg=float((flux * src)[own].sum() / flux),
                       noise_frac=float(np.mean(flux * src_d[own] < 0.5)),   # pixels where the source is < 0.5 sigma
                       q_meas=b / a, kr_over_ideal=kr / kr_ideal)
        rows.append(row)
    return rows


def main() -> None:
    section, out = Path(sys.argv[1]), Path(sys.argv[2])
    per_cell = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "seg_thresh_kron.log", mode="w")])
    from onecat import SegmentConfig
    from onecat.inject.design import empty_positions
    from onecat.segment import segment

    prep = prepare(section)
    wht, sigma_k, d = prep["wht"], prep["sigma_k"], prep["d"]
    seg = segment(d, T_DET, SegmentConfig())
    log.info("measured noise autocorrelation of D: sum %.1f px (white noise smoothed by the kernel: %.1f)",
             prep["acf"].sum(), 4 * np.pi * (4.0 / 2.3548) ** 2)
    log.info("F444W %s: median kernel-scale sigma %.4g; %d detections at %.1f on D", d.shape, sigma_k, len(seg), T_DET)
    rng = np.random.default_rng(3)
    cells = [(s, n, r, q) for s in SNR for n in N_SERSIC for r in RE for q in Q]
    pos = empty_positions(rng, seg.segmap, wht > 0, per_cell * len(cells), margin=HALF + 2, min_dist=6.0)
    jobs = [(k, pos[k, 0] + rng.uniform(-0.5, 0.5), pos[k, 1] + rng.uniform(-0.5, 0.5), s, n, r, q,
             rng.uniform(-np.pi / 2, np.pi / 2))
            for k, (s, n, r, q) in enumerate(c for c in cells for _ in range(per_cell))]
    t0 = time.time()
    with ProcessPoolExecutor(6, initializer=_init, initargs=(str(section),)) as pool:
        rows = [r for rs in pool.map(one, jobs, chunksize=16) for r in rs]
    log.info("%d injections x %d thresholds in %.0f s", len(jobs), len(METHODS), time.time() - t0)
    tab = Table(rows=rows)
    tab.write(out / "injections.ecsv", overwrite=True)
    summarize(tab, out, sigma_k)


def summarize(tab: Table, out: Path, sigma_k: float) -> None:
    det = tab[tab["detected"]]
    res = {"sigma_k": sigma_k, "t_det": T_DET, "n_injections": int(len(tab) // len(METHODS)), "by_method": {},
           "detected_fraction_by_snr": {}}
    for s in SNR:
        m = (tab["snr"] == s) & (tab["method"] == "det")
        res["detected_fraction_by_snr"][str(s)] = round(float(np.mean(tab["detected"][m])), 3)
    for g in METHODS:
        m = det["method"] == g
        t = det[m & (det["snr"] >= 5)]
        err = np.asarray(t["f_kron"] - 1.0)
        rel = np.asarray(t["f_kron"] / t["f_ideal"] - 1.0)
        by = {}
        for s in SNR[1:]:
            u = t[t["snr"] == s]
            e = np.asarray(u["f_kron"] - 1.0)
            by[str(s)] = {"median_f": round(float(np.median(u["f_kron"])), 4),
                          "nmad_f": round(float(1.4826 * np.median(np.abs(e - np.median(e)))), 4),
                          "rms_err": round(float(np.sqrt(np.mean(e**2))), 4),
                          "frac_outlier": round(float(np.mean(np.abs(e) > 0.3)), 4),
                          "median_a_over_true": round(float(np.median(u["a"] / u["a_true"])), 3),
                          "median_frac_in_seg": round(float(np.median(u["frac_in_seg"])), 3),
                          "median_noise_frac": round(float(np.median(u["noise_frac"])), 3),
                          "median_x_err": round(float(np.median(u["x_err"])), 3),
                          "median_abs_dq": round(float(np.median(np.abs(u["q_meas"] - u["q"]))), 3),
                          "median_kr_over_ideal": round(float(np.median(u["kr_over_ideal"])), 3)}
        res["by_method"][g] = {
            "n": len(t), "median_f": round(float(np.median(t["f_kron"])), 4),
            "median_f_over_ideal": round(float(np.median(t["f_kron"] / t["f_ideal"])), 4),
            "nmad_f": round(float(1.4826 * np.median(np.abs(err - np.median(err)))), 4),
            "rms_err_vs_total": round(float(np.sqrt(np.mean(err**2))), 4),
            "rms_err_vs_ideal": round(float(np.sqrt(np.mean(rel**2))), 4),
            "frac_outlier_0.3": round(float(np.mean(np.abs(err) > 0.3)), 4), "by_snr": by}
    res["ideal_median_f"] = round(float(np.median(det["f_ideal"])), 4)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    log.info("wrote %s", out / "summary.json")


if __name__ == "__main__":
    main()
