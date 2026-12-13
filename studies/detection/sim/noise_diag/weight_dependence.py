"""How the noise correction depends on the weight: per band, blank-sky noise statistics in bins of the weight map, and
three models of it fitted to the bins.

For z = sci sqrt(wht) (the S/N against the weight-map rms) on blank sky (the max-matched segmentation map of a run grown
by 10 px, 20 px inside coverage), in 16 bins of equal pixel count in wht:
    f_pix   lower-half sigma of z: the pixel noise over the weight-map rms (the aperpy/onecat noise factor)
    f_sm    lower-half sigma of (K * z) / ||K||, K the detection Gaussian (FWHM 3.5 px): the smoothed noise over its
            white-noise value at the weight-map rms (= f_pix kappa)
    kappa   f_sm / f_pix, the correlation factor
Models of f(w), each fitted to the 16 bins by least squares in f:
    regions3   one factor per multi-Otsu weight region (3 regions; aperpy and onecat)
    powerlaw   f = a (w / w_med)^beta
    twoterm    f^2 = a^2 + b^2 (w / w_med): sigma_pix^2 = a^2 / w + b^2 / w_med, a part that scales with the weight map and
               a floor it does not hold
Usage: python weight_dependence.py <out.json> <section dir with <band>_sci.npy, <band>_wht.npy> <segmap.fits> [bands]"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage
from scipy.optimize import curve_fit
from scipy.signal import fftconvolve
from skimage.filters import threshold_multiotsu

out, sec, segf = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
bands = sys.argv[4].split(",") if len(sys.argv) > 4 else ["f115w", "f200w", "f250m", "f277w", "f300m", "f444w"]
g = np.exp(-0.5 * (np.arange(-8, 9) / (3.5 / 2.3548)) ** 2)
K = np.outer(g, g) / g.sum() ** 2
KN = float(np.sqrt((K ** 2).sum()))
seg = fits.getdata(segf)
grown = ndimage.binary_dilation(seg > 0, iterations=10)
del seg


def lower_sigma(x: np.ndarray) -> float:
    return float(np.median(x) - np.percentile(x, 15.865))


res = {"bins": 16, "bands": {}}
for b in bands:
    sci, wht = np.load(sec / f"{b}_sci.npy"), np.load(sec / f"{b}_wht.npy")
    cov = wht > 0
    blank = cov & (ndimage.distance_transform_edt(cov) > 20) & ~grown
    z = np.where(cov, np.nan_to_num(sci) * np.sqrt(np.where(cov, wht, 0)), 0).astype(np.float32)
    del sci
    zs = (fftconvolve(z, K, mode="same") / KN).astype(np.float32)
    w = wht[blank]
    edges = np.quantile(w, np.linspace(0, 1, 17))
    idx = np.clip(np.searchsorted(edges, w, side="right") - 1, 0, 15)
    zb, zsb = z[blank], zs[blank]
    rows = []
    for k in range(16):
        m = idx == k
        fp, fs = lower_sigma(zb[m]), lower_sigma(zsb[m])
        rows.append({"w_med": float(np.median(w[m])), "n": int(m.sum()), "f_pix": round(fp, 4), "f_sm": round(fs, 4), "kappa": round(fs / fp, 4)})
    wm = np.array([r["w_med"] for r in rows])
    w0 = float(np.median(w))
    x = wm / w0
    fit = {}
    for key in ("f_pix", "f_sm"):
        f = np.array([r[key] for r in rows])
        th = threshold_multiotsu(wht[cov][::7], 3)                # the 3 weight regions of aperpy/onecat
        reg = np.digitize(wm, th)
        lvl = np.array([lower_sigma(np.concatenate([(zb if key == "f_pix" else zsb)[(np.digitize(w, th) == r)]])) for r in range(3)])
        (a1, b1), _ = curve_fit(lambda x, a, bb: a * x ** bb, x, f, p0=(1, 0))
        (a2, b2), _ = curve_fit(lambda x, a, bb: np.sqrt(a ** 2 + bb ** 2 * x), x, f, p0=(1, 0.1))
        models = {"regions3": lvl[reg], "powerlaw": a1 * x ** b1, "twoterm": np.sqrt(a2 ** 2 + b2 ** 2 * x)}
        fit[key] = {"range": [round(float(f.min()), 4), round(float(f.max()), 4)], "otsu_thresholds_over_wmed": [round(float(t / w0), 3) for t in th],
                    "regions3_levels": [round(float(v), 4) for v in lvl], "powerlaw": [round(float(a1), 4), round(float(b1), 4)],
                    "twoterm": [round(float(abs(a2)), 4), round(float(abs(b2)), 4)],
                    "rms_resid_pct": {k: round(float(100 * np.sqrt(np.mean((v / f - 1) ** 2))), 2) for k, v in models.items()},
                    "max_resid_pct": {k: round(float(100 * np.max(np.abs(v / f - 1))), 2) for k, v in models.items()}}
    res["bands"][b] = {"w_range_over_wmed": [round(float(edges[0] / w0), 3), round(float(edges[-1] / w0), 3)], "bins": rows, "fits": fit}
    print(b, "w/w_med", res["bands"][b]["w_range_over_wmed"], "| f_pix", fit["f_pix"]["range"], "kappa", [rows[0]["kappa"], rows[-1]["kappa"]],
          "| rms resid % pix", fit["f_pix"]["rms_resid_pct"], "sm", fit["f_sm"]["rms_resid_pct"], "| powerlaw beta pix", fit["f_pix"]["powerlaw"][1],
          "| twoterm pix", fit["f_pix"]["twoterm"], flush=True)
    del z, zs, wht, cov, blank
out.write_text(json.dumps(res, indent=1))
