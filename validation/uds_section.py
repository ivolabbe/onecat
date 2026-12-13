"""V9: onecat on the MINERVA-UDS injection-test section, against maxmatched_test v11.

Runs on OzStar next to the v11 run (its section cache, PSFs and data-preparation code):
    PYTHONPATH=<onecat>/src MM_CACHE=<v01 dir> python uds_section.py <v11 dir> <output dir>

Same section, PSF-matched bands (v11's kernels) and white-noise recipe (seed 42: the same draws as v11), so the
equal-purity thresholds compare directly. Three onecat detection images:
    v11_bank     v11's templates (lines, flat, z7, aperpy's quiescent_z3 and lrd_qso1): checks the implementation
    default      onecat's default bank (lines, flat, quiescent_z3, the dropout templates, lrd_z6): the effect of the new templates
    z7           the z7 stack alone (v11's NIRCam opt stack)
Completeness of v11's four SEDs (r_e = 0.07" exponentials, 0.15 mag steps) at 220 empty positions (onecat's own draw);
the negated-data purity of the default image.
Writes <output dir>/results.json.
"""
import dataclasses
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from astropy.io import fits

import onecat as oc

V11 = Path(sys.argv[1])
OUT = Path(sys.argv[2])
sys.path.insert(0, str(V11))
import maxmatched_injection as mi

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("uds")
SEDS = ["line_f335m", "continuum_z8", "lrd_qso1", "quiescent_z3"]


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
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
    psf = {b: p / p.sum() for b, p in psf.items()}
    kern = mi.matching_kernels(psf)
    scis_m, rmss_m = mi.psf_match(scis, whts, kern)
    bands = oc.Bands.from_arrays(dict(zip(mi.BANDS, scis_m)), rmss=dict(zip(mi.BANDS, rmss_m)))
    noise = oc.white_noise(np.random.default_rng(42), rmss)          # v11's draws (seed 42, one per band, in order)
    noise_m, _ = mi.psf_match(noise, whts, kern)
    noise_bands = oc.Bands.from_arrays(dict(zip(mi.BANDS, noise_m)), rmss=dict(zip(mi.BANDS, rmss_m)))
    del scis, noise, noise_m
    names = list(mi.BANDS)
    lo = np.array([oc.BAND_EDGES[b][0] for b in names])
    z7 = oc.Template("z7", np.where(lo >= 1.0, 1.0, 0.0))
    banks = {
        "v11_bank": oc.line_templates(names) + [oc.Template("flat", np.ones(len(names))), z7]
        + [oc.Template(k, np.array([mi.SHAPE_TEMPLATES[k][b] for b in names])) for k in ("quiescent_z3", "lrd_qso1")],
        "default": oc.default_bank(names),
        "z7": [z7],
    }
    v11 = {k: json.loads((V11 / d / "results.json").read_text()) for k, d in
           zip(SEDS, ("line", "cont", "lrd", "qg"))}
    seds, _, mags = mi.sed_library(names)
    valid = np.all([np.isfinite(rmss_m[names.index(b)]) for b in mi.REQUIRED], axis=0)
    out = {"v11_thresholds": v11["line_f335m"]["thresholds"]["equal_purity"], "images": {}}
    positions = None
    for name, bank in banks.items():
        det = oc.DetectionImage.build(bands, bank, oc.STACK)        # PSF-matched section: the stack filter
        g_noise = oc.DetectionImage.build(noise_bands, bank, like=det).g
        t = oc.calibrate_threshold(g_noise, mi.FA_TARGET, 0.5, 30.0)
        det = dataclasses.replace(det, thresh_sigma=t, thresh_flag=oc.flag_threshold(t, det.k_eff))
        seg = oc.segment(det.g, t)
        log.info("%s: K_eff %.2f, equal-purity threshold %.3f sigma, %d detections", name, det.k_eff, t, len(seg))
        if positions is None:
            positions = oc.empty_positions(np.random.default_rng(43), seg.segmap, valid, mi.NPOS, margin=mi.WIN // 2 + 60)
        res = {"k_eff": det.k_eff, "thresh_sigma": t, "thresh_flag": det.thresh_flag, "n_detections": len(seg),
               "templates": det.names, "m50": {}}
        for sed_name in SEDS:
            sed = np.array([seds[sed_name].get(b, 0.0) for b in names])
            tab = oc.completeness(bands, det, psf[mi.MATCH_BAND], sed, mags[sed_name], positions,
                                  oc.InjectConfig(re_pix=mi.RE_ARCSEC / 0.04, window=mi.WIN, zeropoint=mi.ZP))
            m50, w = oc.logistic_fit(tab["mag"], tab["detected"])
            ref = v11[sed_name]["results"][sed_name]["logistic"]
            key = "nircam_opt" if name == "z7" else "max_matched"
            res["m50"][sed_name] = {"onecat": round(m50, 3), "width": round(w, 3), "v11": ref[key]["m50"],
                                    "v11_chi_mean": ref["chi_mean"]["m50"]}
            log.info("%s %s: m50 %.3f (v11 %s %s)", name, sed_name, m50, key, ref[key]["m50"])
        if name == "default":                                  # purity on the negated data (P1-P3)
            data, neg = oc.negated_snr(bands, det)
            area = float(valid.mean()) * (valid.size * 0.04**2) / 3600.0
            tab = oc.purity_table(data, neg, det.thresh_flag, area_arcmin2=area)
            t_pur = oc.threshold_for_purity(data, neg, det.thresh_flag, max_false=0.1)
            res["purity"] = {"area_arcmin2": round(area, 3), "faint_false_fraction": tab.meta["faint_false_fraction"],
                             "threshold_snr_for_10pct": round(t_pur, 3),
                             "threshold_sigma_for_10pct": round(float(oc.gaussianize(np.array([t_pur]), det.k_eff)[0]), 3),
                             "table": [dict(zip(tab.colnames, [float(x) for x in row])) for row in tab]}
            log.info("purity: faint false fraction %.3f at %.2f; 10%% at det_snr %.2f", res["purity"]["faint_false_fraction"],
                     det.thresh_flag, t_pur)
        out["images"][name] = res
    out["seconds"] = round(time.time() - t0)
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    log.info("done in %.0f s", time.time() - t0)


if __name__ == "__main__":
    main()
