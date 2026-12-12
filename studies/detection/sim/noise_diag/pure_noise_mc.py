"""Baseline of the blank-sky G statistics: G on pure Gaussian noise, independent between bands and with unit smoothed
S/N in every band, for the bank and the depths of the v18 section (empirical noise model of noise_gauss_diag.py).

K_eff matches only the median of the maximum of the correlated S_k, so the width and the tails of G in pure noise show
what the Phi^K_eff form itself leaves. A second set adds a signal that is coherent between bands (flat f_nu, Gaussian,
rms a in units of the noise of the flat-template stack), to see how much coherent sky structure the data need.

Usage: python pure_noise_mc.py <noise_diag dir>   (reads wht_sample.npz and noise_gauss_diag.json there, and the v15
bank of the study; writes pure_noise_mc.json there)
"""
import json
import sys
from pathlib import Path

import numpy as np

from onecat.significance import effective_templates_weights, gaussianize

D = Path(sys.argv[1])                                       # directory with the inputs; outputs go there too
s = np.load(D / "wht_sample.npz")
diag = json.loads((D / "noise_gauss_diag.json").read_text())
bank = json.loads((Path(__file__).resolve().parents[2] / "runs/v15_bank.json").read_text())
W = np.array(bank["weights"], float)                                          # (K, 24)
bands = [str(b) for b in s["bands"]]
f = np.array([diag["per_band"][b]["c_b"] * diag["per_band"][b]["smoothed_sigma_cb"] if b in diag["per_band"] else np.inf
              for b in bands])                                                # empirical: rms_m = c_b s_b / sqrt(wht)
iv = (s["wht"].reshape(len(bands), -1).T / f ** 2)[s["blank"].ravel()]       # (P, 24) on blank sky
k_diag = diag["models"]["empirical"]["k_eff"]
k_blank = float(effective_templates_weights(W, iv[np.random.default_rng(0).choice(len(iv), 4000, replace=False)]))
print(f"blank sample pixels {len(iv)}; K_eff diag {k_diag}, recomputed on the blank sample {k_blank:.3f}")


def stats(g: np.ndarray) -> dict:
    med = float(np.median(g))
    return {"median": round(med, 3), "lower_sigma": round(med - float(np.percentile(g, 15.865)), 3),
            "upper_sigma": round(float(np.percentile(g, 84.135)) - med, 3),
            "mad_sigma": round(float(1.4826 * np.median(np.abs(g - med))), 3), "p_lt_m3_pct": round(100 * float((g < -3).mean()), 3),
            "p_gt3_pct": round(100 * float((g > 3).mean()), 3), "p_gt4_pct": round(100 * float((g > 4).mean()), 4)}


def smax(a_coh: float, n_draws: int = 240, seed: int = 1) -> np.ndarray:
    """Maximum over the templates of the S_k for unit band noise plus a band-coherent flat f_nu signal of rms a_coh."""
    rng = np.random.default_rng(seed)
    a = W[None] * np.sqrt(iv)[:, None, :]
    u = a / np.sqrt((a ** 2).sum(2, keepdims=True))                           # (P, K, N)
    shift = np.sqrt(iv) / np.sqrt(iv.sum(1, keepdims=True))                   # band S/N of a unit flat-stack signal
    out = []
    for i in range(0, len(u), 2000):
        z = rng.standard_normal((len(u[i:i + 2000]), n_draws, u.shape[2]))
        if a_coh:
            z = z + a_coh * rng.standard_normal((z.shape[0], n_draws, 1)) * shift[i:i + 2000, None, :]
        out.append(np.einsum("pkn,pmn->pmk", u[i:i + 2000], z).max(2).ravel())
    return np.concatenate(out)


res = {"k_eff": k_diag, "k_eff_blank_sample": round(k_blank, 3), "n_pixels": len(iv), "data": diag["models"]["empirical"]["data_blank"],
       "negated": diag["models"]["empirical"]["negated_blank"], "pure_noise": {}, "coherent": {}}
sm = smax(0.0)
print(f"{'':28s} median lower  upper  MAD    P<-3%   P>3%    P>4%")
for lab, k in (("pure noise, K_eff diag", k_diag), ("pure noise, K_eff blank", k_blank)):
    st = stats(gaussianize(sm, k)); res["pure_noise"][lab] = st
    print(f"{lab:28s} {st['median']:6.3f} {st['lower_sigma']:6.3f} {st['upper_sigma']:6.3f} {st['mad_sigma']:6.3f} {st['p_lt_m3_pct']:7.3f} {st['p_gt3_pct']:7.3f} {st['p_gt4_pct']:8.4f}")
for a_coh in (0.3, 0.5, 0.7, 1.0):
    lab = f"coherent flat, rms {a_coh:.1f}"
    st = stats(gaussianize(smax(a_coh), k_diag)); res["coherent"][str(a_coh)] = st
    print(f"{lab:28s} {st['median']:6.3f} {st['lower_sigma']:6.3f} {st['upper_sigma']:6.3f} {st['mad_sigma']:6.3f} {st['p_lt_m3_pct']:7.3f} {st['p_gt3_pct']:7.3f} {st['p_gt4_pct']:8.4f}")
(D / "pure_noise_mc.json").write_text(json.dumps(res, indent=1))
