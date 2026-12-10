"""Diagnose the v09 white-noise thresholds of the PSF-matched detection images.

Hypothesis: the white-noise draws, rms x N(0, 1), are huge at pixels of very low weight (finite but large rms);
PSF matching spreads them into their neighbors, which gives spikes that real data do not have. Test: the NIRCam opt
stack of the white noise as in v09, and with the draws set to zero where the rms exceeds CLIP times the band's median.

Usage: MM_CACHE=<dir with section/> python diag_white_noise.py
"""
import logging
import os

import numpy as np
from astropy.io import fits

import maxmatched_injection as mi
from mm_onecat import noise_region_factors, rescaled_rms, smoothed_template, template_noise

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("diag")
CLIP = float(os.environ.get("MM_CLIP", "5"))


def main() -> None:
    cache = mi.CACHE / "section"
    scis, rmss, whts = [], [], []
    for b in mi.BANDS:
        s, w = np.load(cache / f"{b}_sci.npy"), np.load(cache / f"{b}_wht.npy")
        s[~np.isfinite(s)] = 0
        if (w > 0).mean() > 0.05:
            th, fa = noise_region_factors(s, w, 3)
            r = rescaled_rms(w, th, fa).astype(np.float32)
        else:
            r = np.full(w.shape, np.inf, np.float32)
        scis.append(s); rmss.append(r); whts.append(w)
        f = np.isfinite(r)
        if f.mean() > 0.05:
            med = np.median(r[f])
            log.info("%-7s rms/median: p99.9 %.1f, max %.3g, fraction > %.0f: %.2e", b,
                     np.percentile(r[f], 99.9) / med, r[f].max() / med, CLIP, (r[f] > CLIP * med).mean())
    psf = {b: fits.getdata(mi.BASE / "psfs" / f"{b}_psf_norm.fits").astype(np.float32) for b in mi.BANDS}
    kern = mi.matching_kernels({b: p / p.sum() for b, p in psf.items()})
    scis_m, rmss_m = mi.psf_match(scis, whts, kern)
    w_opt = np.array([1.0 if (b not in mi.ACS and mi.BAND_EDGES[b][0] >= 1.0) else 0.0 for b in mi.BANDS])
    sigma_opt = float(template_noise(scis_m, rmss_m, w_opt[None, :], mi.KERNEL)[0])
    t_rel = 1.2 / float(np.median(template_noise(
        [scis[i] for i, r in enumerate(rmss) if np.isfinite(r).mean() > 0.5],
        [r for r in rmss if np.isfinite(r).mean() > 0.5], np.eye(sum(np.isfinite(r).mean() > 0.5 for r in rmss)),
        mi.KERNEL)))
    log.info("sigma_opt %.4f, release threshold %.3f", sigma_opt, t_rel)
    data = smoothed_template(scis_m, rmss_m, w_opt, mi.KERNEL, sigma_opt)
    log.info("data: %d detections at release threshold", len(mi.detect(data, "nircam_opt", t_rel)))
    rng = np.random.default_rng(42)
    draws = [rng.normal(0, 1, r.shape).astype(np.float32) for r in rmss]
    for tag, clip in (("v09 draws", np.inf), (f"draws zero where rms > {CLIP:g} x median", CLIP)):
        noise = []
        for z, r in zip(draws, rmss):
            f = np.isfinite(r)
            lim = clip * np.median(r[f]) if f.mean() > 0.05 else 0.0
            noise.append(np.where(f & (r <= lim), z * np.where(f, r, 0), 0).astype(np.float32))
        noise_m, _ = mi.psf_match(noise, whts, kern)
        img = smoothed_template(noise_m, rmss_m, w_opt, mi.KERNEL, sigma_opt)
        ok = np.isfinite(img)
        top = np.argsort(np.where(ok, img, -np.inf).ravel())[-5:][::-1]
        peaks = []
        for i in top:
            y, x = np.unravel_index(i, img.shape)
            box = (slice(max(y - 10, 0), y + 11), slice(max(x - 10, 0), x + 11))
            worst = max(float(np.nanmax(np.where(np.isfinite(r[box]), r[box], np.nan)) / np.median(r[np.isfinite(r)]))
                        for r in rmss if np.isfinite(r).mean() > 0.05 and np.isfinite(r[box]).any())
            peaks.append(f"{img[y, x]:.1f} at ({x},{y}), max rms/median within 10 px {worst:.3g}")
        n_rel = len(mi.detect(img, "nircam_opt", t_rel))
        mi.CAL["nircam_opt"] = t_rel
        t10 = mi.calibrate(img, "nircam_opt", 10)
        log.info("%s: pixel std %.3f (sigma-units), %d detections at release, threshold for 10: %.2f; top peaks: %s",
                 tag, float(np.std(img[ok])), n_rel, t10, "; ".join(peaks))


if __name__ == "__main__":
    main()
