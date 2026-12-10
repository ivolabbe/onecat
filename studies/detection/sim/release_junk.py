"""v2 adds stamps and the scatter map. Are the extra detections of the release chi-mean real? On the UDS injection section (v15 data setup), at v15's
equal-purity thresholds (colored calibration noise): detections of the release chi-mean, the chi-mean smoothed first,
the positive chi-mean and the NIRCam opt stack. For release-only detections (no detection of the other three within
3 px): the NIRCam opt stack S/N at the position (real faint sources: positive; junk: around 0), whether one band
carries more than half of the chi^2 at the peak pixel (an outlier) and whether that band is negative (an artifact).
Shredding: release detections that fall inside one segment of the smoothed chi-mean, counted per segment.
    python release_junk.py <v15 dir> <output dir>      (writes release_junk.json)"""
import json
import logging
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

V15, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.argv = [sys.argv[0], str(OUT)]
sys.path.insert(0, str(V15))
import maxmatched_injection as mi  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("junk")
THR = {"chi_mean": 1.05, "chi_smooth": 3.641, "chi_pos": 3.784, "nircam_opt": 2.969}   # v15 data, flat_fnu log


def main():
    cache = mi.CACHE / "section"
    scis, whts, rmss = [], [], []
    for b in mi.BANDS:
        s, w = np.load(cache / f"{b}_sci.npy"), np.load(cache / f"{b}_wht.npy")
        s[~np.isfinite(s)] = 0
        if (w > 0).mean() > 0.05:
            th, fa = mi.noise_region_factors(s, w, 3)
            r = mi.rescaled_rms(w, th, fa).astype(np.float32)
        else:
            r = np.full(w.shape, np.inf, np.float32)
        scis.append(s); whts.append(w); rmss.append(r)
    psf = {b: fits.getdata(mi.BASE / "psfs" / f"{b}_psf_norm.fits").astype(np.float32) for b in mi.BANDS}
    kern = mi.matching_kernels({b: p / p.sum() for b, p in psf.items()})
    scis_m, rmss_m = mi.psf_match(scis, whts, kern)
    w_opt = np.array([1.0 if (b not in mi.ACS and mi.BAND_EDGES[b][0] >= 1.0) else 0.0 for b in mi.BANDS])
    sig_opt = float(mi.template_noise(scis_m, rmss_m, w_opt[None, :], mi.KERNEL)[0])
    from scipy.signal import fftconvolve
    chisig = []
    for s, r in zip(scis, rmss):
        ok = np.isfinite(r)
        z = fftconvolve(np.where(ok, s / np.where(ok, r, 1), 0), mi.KERNEL, mode="same")[::3, ::3][ok[::3, ::3]]
        chisig.append(float(1.4826 * np.median(np.abs(z - np.median(z)))) if z.size > 1000 else 1.0)
    snr = mi.smoothed_snr(scis, rmss, chisig)
    img = {"chi_mean": mi.chi_mean(scis, rmss), "chi_smooth": mi.chi_mean_smoothed(snr),
           "chi_pos": mi.chi_mean_smoothed(snr, positive=True), "nircam_opt": mi.smoothed_template(scis_m, rmss_m, w_opt, mi.KERNEL, sig_opt)}
    cat, seg = {}, {}
    for k, im in img.items():
        cat[k], seg[k] = mi.detect(im, k, thresh=THR[k], segmentation_map=True)
        log.info("%s: %d detections", k, len(cat[k]))
    rel = cat["chi_mean"]
    others = np.concatenate([np.c_[cat[k]["x"], cat[k]["y"]] for k in ("chi_smooth", "chi_pos", "nircam_opt")])
    from scipy.spatial import cKDTree
    d, _ = cKDTree(others).query(np.c_[rel["x"], rel["y"]])
    only = d > 3.0
    xi, yi = np.round(rel["x"]).astype(int), np.round(rel["y"]).astype(int)
    opt_snr = img["nircam_opt"][yi, xi]
    zb = np.array([np.where(np.isfinite(r[yi, xi]), s[yi, xi] / np.where(np.isfinite(r[yi, xi]), r[yi, xi], 1), 0) for s, r in zip(scis, rmss)])
    chi2 = (zb ** 2).sum(0)
    jmax = np.argmax(zb ** 2, axis=0)
    share = (zb ** 2).max(0) / np.maximum(chi2, 1e-9)
    neg = zb[jmax, np.arange(zb.shape[1])] < 0
    inseg = seg["chi_smooth"][yi, xi]
    lab, cnt = np.unique(inseg[inseg > 0], return_counts=True)
    out = {"thresholds": THR, "n": {k: int(len(v)) for k, v in cat.items()}, "n_release_only": int(only.sum()),
           "release_only": {"nircam_opt_snr_quantiles_10_50_90": [round(float(q), 2) for q in np.quantile(opt_snr[only], [0.1, 0.5, 0.9])],
                            "frac_opt_snr_gt_2": round(float((opt_snr[only] > 2).mean()), 3),
                            "frac_opt_snr_lt_0": round(float((opt_snr[only] < 0).mean()), 3),
                            "frac_one_band_over_half_chi2": round(float((share[only] > 0.5).mean()), 3),
                            "frac_that_band_negative": round(float((neg[only] & (share[only] > 0.5)).mean()), 3),
                            "band_counts_of_dominant_band": {mi.BANDS[j]: int(((jmax == j) & only & (share > 0.5)).sum()) for j in range(len(mi.BANDS)) if ((jmax == j) & only & (share > 0.5)).any()}},
           "matched": {"nircam_opt_snr_median": round(float(np.median(opt_snr[~only])), 2)},
           "shredding": {"smoothed_segments_with_release_detections": int(len(lab)),
                         "release_detections_in_them": int(cnt.sum()), "segments_with_2_or_more": int((cnt >= 2).sum()),
                         "extra_release_children": int((cnt - 1).sum())}}
    # empty-sky scatter of the release chi image (should be 1) in 128 px blocks, and where the release-only sit
    from scipy import ndimage
    anyseg = np.zeros_like(seg["chi_mean"], bool)
    for v in seg.values():
        anyseg |= v > 0
    cov = [np.isfinite(r) for r in rmss if np.isfinite(r).mean() > 0.5]           # bands with data in the section
    allcov = np.all(cov, axis=0)
    sky = ~ndimage.binary_dilation(anyseg, iterations=6) & allcov
    edge = ndimage.binary_dilation(~allcov, iterations=10) & allcov                  # within 10 px of a band's coverage edge
    inedge = edge[yi, xi] | ~allcov[yi, xi]
    chi = img["chi_mean"]
    nbk = chi.shape[0] // 128
    smap = np.full((nbk, nbk), np.nan)
    for i in range(nbk):
        for j in range(nbk):
            b = chi[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128][sky[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128]]
            if b.size > 500:
                smap[i, j] = 1.4826 * np.median(np.abs(b - np.median(b)))
    bi, bj = np.clip(yi // 128, 0, nbk - 1), np.clip(xi // 128, 0, nbk - 1)
    s_at = smap[bi, bj]
    hi = s_at > np.nanmedian(smap) * 1.05
    out["sky_scatter"] = {"median_block_scatter": round(float(np.nanmedian(smap)), 3),
                          "p90_block_scatter": round(float(np.nanpercentile(smap, 90)), 3),
                          "frac_area_above_1.05x_median": round(float(np.nanmean(smap > np.nanmedian(smap) * 1.05)), 3),
                          "release_only_in_those_blocks": round(float(np.mean(hi[only])), 3),
                          "matched_in_those_blocks": round(float(np.mean(hi[~only])), 3)}
    out["coverage_edges"] = {"area_fraction_near_edge_or_missing_band": round(float(np.mean(edge | ~allcov)), 3),
                             "release_only_there": round(float(np.mean(inedge[only])), 3),
                             "matched_there": round(float(np.mean(inedge[~only])), 3)}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    im = ax.imshow(smap, origin="lower", cmap="magma", extent=(0, chi.shape[1], 0, chi.shape[0]))
    ax.plot(rel["x"][only], rel["y"][only], ".", ms=2, color="cyan", alpha=0.6, label="release-only detections")
    fig.colorbar(im, ax=ax, label="release chi-image scatter on empty sky (should be 1)")
    ax.legend(loc="upper right", frameon=True, fontsize=8); ax.set_title("UDS test section")
    fig.tight_layout(); fig.savefig(OUT / "release_scatter_map.png", dpi=110); plt.close(fig)
    # stamps: 24 random release-only and 8 matched detections; NIRCam opt stack, release chi, F150W, F277W, F444W
    rng = np.random.default_rng(5)
    pick = list(rng.choice(np.flatnonzero(only), 24, replace=False)) + list(rng.choice(np.flatnonzero(~only), 8, replace=False))
    show = [("NIRCam opt stack", img["nircam_opt"], -1, 4), ("release chi", chi, -1, 4)]
    for b in ("f150w", "f277w", "f444w"):
        i = mi.BANDS.index(b)
        z = np.where(np.isfinite(rmss[i]), scis[i] / np.where(np.isfinite(rmss[i]), rmss[i], 1), 0)
        show.append((b.upper() + " S/N", z, -2, 4))
    H = 15
    fig, axes = plt.subplots(len(pick), len(show), figsize=(1.7 * len(show), 1.7 * len(pick)))
    for r_, n in enumerate(pick):
        y, x = yi[n], xi[n]
        for c_, (lab, im_, lo, hi_) in enumerate(show):
            a = axes[r_, c_]
            a.imshow(im_[max(0, y - H):y + H + 1, max(0, x - H):x + H + 1], origin="lower", cmap="gray_r", vmin=lo, vmax=hi_)
            a.set_xticks([]); a.set_yticks([])
            if r_ == 0:
                a.set_title(lab, fontsize=8)
            if c_ == 0:
                a.set_ylabel(("only " if only[n] else "matched ") + f"{opt_snr[n]:.1f}", fontsize=7)
    fig.suptitle("Release chi-mean detections: 24 release-only (top), 8 also in other images (bottom); label: NIRCam opt S/N", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "release_only_stamps.png", dpi=90); plt.close(fig)
    log.info("%s", out)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "release_junk.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
