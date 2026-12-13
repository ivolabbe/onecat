"""Negated-data purity of single detection images on the UDS injection section (onecat): the det_snr threshold at which
negated / data detections are 10% in the faintest factor of two, verified by rerunning the detection there, and the
totals at that threshold (detections, false detections, densities per arcmin^2).
    PYTHONPATH=<onecat>/src MM_CACHE=<v01 dir> python purity_z7.py <v11 dir> <output dir>
det_snr is in units of the smoothed noise measured on the data (robust sigma: the real, correlated noise).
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

V11, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(V11))
import maxmatched_injection as mi  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("purity")


def main() -> None:
    t0 = time.time()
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
    bands = oc.Bands.from_arrays(dict(zip(mi.BANDS, scis_m)), rmss=dict(zip(mi.BANDS, rmss_m)))
    del scis
    names = list(mi.BANDS)
    lo = np.array([oc.BAND_EDGES[b][0] for b in names])
    valid = np.all([np.isfinite(rmss_m[names.index(b)]) for b in mi.REQUIRED], axis=0)
    area = float(valid.mean()) * (valid.size * 0.04**2) / 3600.0
    banks = {"z7": [oc.Template("z7", np.where(lo >= 1.0, 1.0, 0.0))], "default": oc.default_bank(names)}
    out = {"area_arcmin2": round(area, 3), "units": "det_snr: smoothed noise measured on the data (real noise)", "images": {}}
    for name, bank in banks.items():
        det = oc.DetectionImage.build(bands, bank, dataclasses.replace(oc.STACK, thresh_sigma=2.0))
        data, neg = oc.negated_snr(bands, det)
        t10 = oc.threshold_for_purity(data, neg, det.thresh_flag, max_false=0.1)
        g10 = float(oc.gaussianize(np.array([t10]), det.k_eff)[0])
        det2 = dataclasses.replace(det, thresh_sigma=g10, thresh_flag=t10)       # rerun at the threshold: verify
        data2, neg2 = oc.negated_snr(bands, det2)
        res = {"k_eff": round(det.k_eff, 2), "det_snr_threshold_10pct": round(t10, 3), "G_threshold_10pct": round(g10, 3),
               "faint_false_fraction_rerun": round(oc.faint_false_fraction(data2, neg2, t10), 4),
               "n_data": int(len(data2)), "n_negated": int(len(neg2)),
               "total_false_fraction": round(len(neg2) / max(len(data2), 1), 4),
               "data_per_arcmin2": round(len(data2) / area, 1), "false_per_arcmin2": round(len(neg2) / area, 1),
               "at_det_snr_5": {"n_data": int((data2 >= 5).sum()), "n_negated": int((neg2 >= 5).sum())}}
        out["images"][name] = res
        log.info("%s: %s", name, res)
    out["seconds"] = round(time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
