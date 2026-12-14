"""Which noise normalization makes the max-matched G a unit normal on the data: blank-sky statistics of G on the v18
UDS section (4096^2 at (11584, 13952), 24 bands, v15 bank), for five noise models of the PSF-matched bands.

  cb         rms_m = c_b / sqrt(wht): the analytic PSF-matching drop for white pixels (v16; wren's ebdbe30 run)
  cb_gb      rms_m = c_b g_b / sqrt(wht), g_b of v18 (calibration noise at the rescaled pixel rms, colored with the
             data's pixel correlations; read from the v18 results.json)
  rms_white  rms_m = c_b rms_b, rms_b the realistic pixel rms (wht rescaled per weight region to the pixel noise of
             the data, as a release RMS map should be), correlations ignored
  rms_acf    rms_m = (||K * k_b * n_b|| / ||K||) rms_b: the same pixel rms with the noise correlations n_b measured on
             blank sky (within +-ACF_R px), in closed form (no simulated noise)
  empirical  rms_m = c_b s_b / sqrt(wht), s_b the robust (lower-half) sigma of K * (PSF-matched S/N) / ||K|| on blank sky
  v15        everything measured on the data (v11-v15): rms_m from the noise factors fitted on each PSF-matched band
             (onecat aperpy_factors, negative half per weight region), sigma_k the robust sigma of each smoothed template
             on the data, K_eff from the median of the negated maximum

sigma_k = ||K|| and K_eff from the template correlations at each model's depths, as onecat does (v15: measured). Blank sky: the v18
max-matched segmentation map grown 10 px, all bands of the section covered. Unit normal: P(G > 3) = 0.00135.
Per model also the 10%-negated threshold (negated over data detections in the faintest factor of two of single-
template S/N at most 10%, the purity target of both the v18 tables and the ebdbe30 run), its counts, and the
templates that give the data and negated detections there.
Usage: python noise_gauss_diag.py <out_dir>   (env MM_BASE; $B = $MM_BASE/maxmatched_test). Writes
noise_gauss_diag.json and noise_gauss_diag.png. DIAG_MODELS=v15,cb_gb runs only those models; DIAG_QUICK=1 gives the
blank-sky statistics only (no SEP counts, no 10%-negated threshold): a few minutes for one or two models.
"""
import json
import logging
import os
import sys
from pathlib import Path

V18_BANDS = ["f435w", "f606w", "f775w", "f814w", "f850lp", "f090w", "f115w", "f140m", "f150w", "f162m", "f182m", "f200w",
             "f210m", "f250m", "f277w", "f300m", "f335m", "f356w", "f360m", "f410m", "f430m", "f444w", "f460m", "f480m"]
os.environ["MM_BANDS"] = ",".join(V18_BANDS)
os.environ["MM_WEIGHT_NOISE"] = "1"

import maxmatched_injection as mm
import numpy as np
import sep
from astropy.io import fits
from mm_onecat import max_matched_arrays, noise_region_factors, rescaled_rms, template_noise
from scipy import ndimage
from scipy.signal import fftconvolve

from onecat.significance import effective_templates_weights

log = logging.getLogger("diag")
OUT = Path(sys.argv[1])
B = mm.BASE / "maxmatched_test"
SEC = B / "v01" / "section"
V18 = B / "v18" / "data" / "flat_fnu"
KN = float(np.sqrt((mm.KERNEL.astype(float) ** 2).sum()))
NULL = {"p_gt3": 0.00135, "p_gt4": 3.17e-5, "p_lt_m3": 0.00135}
ONLY = [m for m in os.environ.get("DIAG_MODELS", "").split(",") if m]   # empty: all six models
QUICK = os.environ.get("DIAG_QUICK", "0") == "1"                        # blank-sky statistics only


def lower_sigma(x: np.ndarray) -> float:
    """Robust sigma from the lower half (faint sources only add to the upper half): median - 15.87th percentile."""
    return float(np.median(x) - np.percentile(x, 15.865))


def g_stats(g: np.ndarray) -> dict:
    return {"median": round(float(np.median(g)), 4), "std": round(float(np.std(g)), 4), "mad_sigma": round(float(1.4826 * np.median(np.abs(g - np.median(g)))), 4),
            "lower_sigma": round(lower_sigma(g), 4), "p_gt3": round(float((g > 3).mean()), 6),
            "p_gt4": round(float((g > 4).mean()), 7), "p_lt_m3": round(float((g < -3).mean()), 6)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    bands = mm.BANDS
    scis, whts = [], []
    for b in bands:
        s, w = np.load(SEC / f"{b}_sci.npy"), np.load(SEC / f"{b}_wht.npy")
        s[~np.isfinite(s)] = 0
        scis.append(s); whts.append(w)
    has = [(w > 0).mean() > 0.05 for w in whts]
    rms0 = [np.where(w > 0, 1 / np.sqrt(np.where(w > 0, w, 1)), np.inf).astype(np.float32) for w in whts]
    rmss = []
    for s, w, h in zip(scis, whts, has):
        if h:
            th, fa = noise_region_factors(s, w, 3)
            rmss.append(rescaled_rms(w, th, fa).astype(np.float32))
        else:
            rmss.append(np.full(w.shape, np.inf, np.float32))
    psf = {b: fits.getdata(mm.BASE / "psfs" / f"{b}_psf_norm.fits").astype(np.float32) for b in bands}
    psf = {b: p / p.sum() for b, p in psf.items()}
    kern = mm.matching_kernels(psf)
    scis_m, rm_cb = mm.psf_match(scis, whts, kern)               # rm_cb = c_b / sqrt(wht) (MM_WEIGHT_NOISE)
    log.info("c_b %s", mm.CB)
    bank = json.loads((B / "v18" / "v15_bank.json").read_text())
    W = np.array(bank["weights"], float)
    g_b18 = json.loads((V18 / "results.json").read_text())["g_b"]

    seg = fits.getdata(V18 / "section" / "segmap_max_matched.fits")
    cov = np.all([np.isfinite(r) for r, h in zip(rm_cb, has) if h], axis=0)
    inner = ndimage.distance_transform_edt(cov) > 20
    blank = inner & ~ndimage.binary_dilation(seg > 0, iterations=10)
    log.info("blank sky: %.1f%% of the section", 100 * blank.mean())
    sub = (slice(None, None, 3), slice(None, None, 3))
    bsub = blank[sub]

    per_band, f_rms_acf, f_emp = {}, {}, {}
    for i, b in enumerate(bands):
        if not has[i]:
            continue
        kk = fftconvolve(mm.KERNEL.astype(float), kern[b].astype(float))
        z_pix = np.where(np.isfinite(rmss[i]), scis[i] / np.where(np.isfinite(rmss[i]), rmss[i], 1), 0)
        nk, rx, ry = mm.noise_kernel(z_pix, blank)
        kappa = float(np.sqrt((fftconvolve(kk, nk.astype(float)) ** 2).sum()) / np.sqrt((kk ** 2).sum()))
        f_rms_acf[b] = mm.CB[b] * kappa                          # rms_m = f * rms_b
        zs = fftconvolve(np.where(np.isfinite(rm_cb[i]), scis_m[i] / np.where(np.isfinite(rm_cb[i]), rm_cb[i], 1), 0),
                         mm.KERNEL, mode="same")[sub][bsub] / KN
        f_emp[b] = lower_sigma(zs)                               # empirical: rms_m = c_b f / sqrt(wht)
        pix = (scis[i] / rms0[i])[sub][bsub]
        per_band[b] = {"c_b": mm.CB[b], "g_b_v18": g_b18.get(b), "pixel_sigma_wht": round(lower_sigma(pix), 4),
                       "kappa_acf": round(kappa, 4), "rho_1px": [round(rx, 3), round(ry, 3)],
                       "smoothed_sigma_cb": round(f_emp[b], 4)}
        log.info("%s %s", b, per_band[b])
    build = {
        "cb": lambda: rm_cb,
        "cb_gb": lambda: [r * g_b18.get(b, 1.0) for b, r in zip(bands, rm_cb)],
        "rms_white": lambda: [r * mm.CB.get(b, 1.0) for b, r in zip(bands, rmss)],
        "rms_acf": lambda: [r * f_rms_acf.get(b, 1.0) for b, r in zip(bands, rmss)],
        "empirical": lambda: [r * f_emp.get(b, 1.0) for b, r in zip(bands, rm_cb)],
        "v15": lambda: [rescaled_rms(w, *noise_region_factors(m, w, 3)) if h else np.full(w.shape, np.inf, np.float32)
                        for m, w, h in zip(scis_m, whts, has)],
    }
    covn = [i for i, h in enumerate(has) if h]
    sigma_ref = float(np.median(template_noise([scis[i] for i in covn], [rmss[i] for i in covn], np.eye(len(covn)), mm.KERNEL)))
    res, hists = {}, {}
    edges = np.linspace(-6, 10, 161)
    for name in [m for m in build if not ONLY or m in ONLY]:
        rms_m = [np.asarray(r, np.float32) for r in build[name]()]
        for i, b in enumerate(bands):                            # each band's smoothed S/N sigma on blank sky (target 1)
            if has[i]:
                z = fftconvolve(np.where(np.isfinite(rms_m[i]), scis_m[i] / np.where(np.isfinite(rms_m[i]), rms_m[i], 1), 0),
                                mm.KERNEL, mode="same")[sub][bsub] / KN
                per_band[b][f"smoothed_sigma_{name}"] = round(lower_sigma(z), 4)
        iv = np.array([np.where(np.isfinite(r), 1 / np.where(np.isfinite(r), r, 1) ** 2, 0)[::16, ::16].ravel() for r in rms_m]).T
        iv = iv[iv.sum(1) > 0]
        iv = iv[np.random.default_rng(0).choice(len(iv), size=min(len(iv), 4000), replace=False)]
        k_eff = float(effective_templates_weights(W, iv))
        sig = np.full(len(W), KN)
        if name == "v15":                                        # sigma_k and K_eff measured on the data, as v11-v15
            _, _, meta = max_matched_arrays(scis_m, rms_m, W, mm.KERNEL, 1.2, sigma_ref=sigma_ref)
            k_eff, sig = float(meta["k_eff"]), np.asarray(meta["sigmas"], float)
        out = {"k_eff": round(k_eff, 3), "sigma_k": [round(float(sig.min()), 4), round(float(np.median(sig)), 4), round(float(sig.max()), 4)]}
        imgs = {}
        for tag, sc in (("data", scis_m), ("negated", [-x for x in scis_m])):
            g, kmax, _ = max_matched_arrays(sc, rms_m, W, mm.KERNEL, 1.2, k_eff=k_eff, sigmas=sig, sigma_ref=sigma_ref)
            imgs[tag] = (g, kmax)
            gb = g[blank]
            out[f"{tag}_blank"] = g_stats(gb)
            hists[f"{name}_{tag}"] = np.histogram(gb, edges)[0].tolist()
            for t in () if QUICK else (4.0, 5.0):                                 # SEP detections at a fixed G threshold
                out[f"{tag}_n_sep_G{t:.0f}"] = len(sep.extract(np.ascontiguousarray(g, np.float32), t, err=None,
                                                                    minarea=3, deblend_nthresh=64, deblend_cont=1e-5,
                                                                    clean=False, filter_kernel=None))
        if QUICK:
            res[name] = out
            log.info("%s: %s", name, out)
            continue
        # the 10%-negated threshold (both runs' purity target): negated over data detections in the faintest factor of
        # two of single-template S/N at most 10%; the counts there, and the templates that give the negated detections
        t10 = mm.calibrate_false_fraction(imgs["data"][0], imgs["negated"][0], "max_matched", 0.10, k_eff, 2.0, 9.0)
        cat = {tag: mm.detect(imgs[tag][0], "max_matched", t10) for tag in imgs}
        by_t = {}
        for tag, c in cat.items():
            k = imgs[tag][1][np.clip(c["ypeak"], 0, None), np.clip(c["xpeak"], 0, None)]
            u, n = np.unique(k[k >= 0], return_counts=True)
            by_t[tag] = {bank["names"][int(i)]: int(m) for i, m in sorted(zip(u, n), key=lambda p: -p[1])}
        out["at_10pct_negated"] = {"G": round(float(t10), 3), "single_snr": round(float(mm.single_snr(t10, k_eff)), 3),
                                   "n_data": len(cat["data"]), "n_negated": len(cat["negated"]),
                                   "faint_false_fraction": round(mm.faint_false_fraction(imgs["data"][0], imgs["negated"][0], "max_matched", t10, k_eff), 4),
                                   "data_by_template": by_t["data"], "negated_by_template": by_t["negated"]}
        del imgs
        res[name] = out
        log.info("%s: %s", name, out)
    summary = {"section": "v18 (11584, 13952), 4096^2", "bands": [b for b, h in zip(bands, has) if h],
               "blank_fraction": round(float(blank.mean()), 4), "unit_normal": NULL, "models": res, "per_band": per_band,
               "hist_edges": edges.tolist(), "hists": hists}
    (OUT / "noise_gauss_diag.json").write_text(json.dumps(summary, indent=1))
    plot(summary, OUT / "noise_gauss_diag.png")


def plot(s: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm
    e = np.array(s["hist_edges"]); x = 0.5 * (e[1:] + e[:-1]); dx = e[1] - e[0]
    cols = {"cb": "#d62728", "cb_gb": "#1f77b4", "rms_white": "#ff7f0e", "rms_acf": "#2ca02c", "empirical": "#7f7f7f", "v15": "#9467bd"}
    labs = {"cb": "c_b only (v16, wren)", "cb_gb": "c_b g_b (v18)", "rms_white": "realistic rms, white",
            "rms_acf": "realistic rms + correlations", "empirical": "empirical (blank sky)",
            "v15": "measured on the data (v15)"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for name in s["models"]:
        h = np.array(s["hists"][f"{name}_data"], float)
        ax[0].semilogy(x, h / h.sum() / dx, c=cols[name], lw=1.8, label=f"{labs[name]}: P(G>3) = {s['models'][name]['data_blank']['p_gt3']:.4f}")
    ax[0].semilogy(x, norm.pdf(x), "k--", lw=1.2, label="unit normal: P(G>3) = 0.0013")
    ax[0].set_xlim(-5, 9); ax[0].set_ylim(1e-6, 1)
    ax[0].set_xlabel("G on blank sky (data)"); ax[0].set_ylabel("density"); ax[0].legend(fontsize=8)
    bands = list(s["per_band"])
    xi = np.arange(len(bands))
    for name in s["models"]:
        ax[1].plot(xi, [s["per_band"][b][f"smoothed_sigma_{name}"] for b in bands], "o-", c=cols[name], ms=4, lw=1.2, label=labs[name])
    ax[1].axhline(1, c="k", ls="--", lw=1)
    ax[1].set_xticks(xi); ax[1].set_xticklabels([b.upper() for b in bands], rotation=90, fontsize=8)
    ax[1].set_ylabel("sigma of K * (PSF-matched S/N) / ||K|| on blank sky")
    ax[1].legend(fontsize=8)
    fig.suptitle("Max-matched noise models on the v18 UDS section: blank-sky G and per-band smoothed S/N (target 1)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
