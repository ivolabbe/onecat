"""Does the measured between-band correlation of the blank sky explain the width and tails of G? G for Gaussian band
noise with unit variance and the correlation matrix measured on blank sky (band_xcorr_21.json), same bank, depths and
K_eff as the empirical model of noise_gauss_diag.py; compared with independent bands and with the data.
Also the noise of each template against the independent-band value (sigma_k / ||K||).
Usage: python corr_noise_mc.py <noise_diag dir>   (reads wht_sample.npz, noise_gauss_diag.json and band_xcorr_21.json
there; writes corr_noise_mc.json)"""
import json
import sys
from pathlib import Path

import numpy as np

from onecat.significance import gaussianize

D = Path(sys.argv[1])                                       # directory with the inputs; outputs go there too
s = np.load(D / "wht_sample.npz")
diag = json.loads((D / "noise_gauss_diag.json").read_text())
bank = json.loads((Path(__file__).resolve().parents[2] / "runs/v15_bank.json").read_text())
W, names = np.array(bank["weights"], float), bank["names"]
bands = [str(b) for b in s["bands"]]
x = json.loads((D / "band_xcorr_21.json").read_text())
R = np.eye(len(bands))
idx = [bands.index(b) for b in x["bands"]]
R[np.ix_(idx, idx)] = np.array(x["corr"])
L = np.linalg.cholesky(R)
pb = diag["per_band"]
f = np.array([pb[b]["c_b"] * pb[b]["smoothed_sigma_cb"] if b in pb else np.inf for b in bands])
iv = (s["wht"].reshape(len(bands), -1).T / f ** 2)[s["blank"].ravel()]
k = diag["models"]["empirical"]["k_eff"]
a = W[None] * np.sqrt(iv)[:, None, :]
u = a / np.sqrt((a ** 2).sum(2, keepdims=True))
sig_k = np.sqrt(np.einsum("pkn,nm,pkm->pk", u, R, u))            # template noise over its independent-band value
print("template noise / independent-band value (median over blank pixels):")
for n, v in zip(names, np.median(sig_k, axis=0)):
    print(f"   {n:14s} {v:.3f}")


def stats(g: np.ndarray) -> dict:
    med = float(np.median(g))
    return {"median": round(med, 3), "lower_sigma": round(med - float(np.percentile(g, 15.865)), 3),
            "upper_sigma": round(float(np.percentile(g, 84.135)) - med, 3), "mad_sigma": round(float(1.4826 * np.median(np.abs(g - med))), 3),
            "p_lt_m3_pct": round(100 * float((g < -3).mean()), 3), "p_gt3_pct": round(100 * float((g > 3).mean()), 3),
            "p_gt4_pct": round(100 * float((g > 4).mean()), 4)}


out = {"template_noise_ratio": {n: round(float(v), 4) for n, v in zip(names, np.median(sig_k, axis=0))}, "k_eff": k}
for lab, chol in (("independent bands", None), ("measured band correlations", L)):
    rng = np.random.default_rng(3)
    sm = []
    for i in range(0, len(u), 2000):
        z = rng.standard_normal((len(u[i:i + 2000]), 240, len(bands)))
        if chol is not None:
            z = z @ chol.T
        sm.append(np.einsum("pkn,pmn->pmk", u[i:i + 2000], z).max(2).ravel())
    out[lab] = stats(gaussianize(np.concatenate(sm), k))
    print(lab, out[lab])
d = diag["models"]["empirical"]
out["data"], out["negated"] = d["data_blank"], d["negated_blank"]
print("data   ", d["data_blank"]); print("negated", d["negated_blank"])
(D / "corr_noise_mc.json").write_text(json.dumps(out, indent=1))
