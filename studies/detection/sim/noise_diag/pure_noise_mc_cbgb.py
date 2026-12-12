"""Pure-noise baseline of G for the c_b g_b model of the v18 section (the saved v18 G image): band noise independent
between bands, each band with the smoothed S/N sigma measured on blank sky under c_b g_b (1.00-1.16, not 1).
Usage: python pure_noise_mc_cbgb.py <noise_diag dir>   (after pure_noise_mc.py; adds "pure_noise_cb_gb" to pure_noise_mc.json)"""
import json
import sys
from pathlib import Path

import numpy as np

from onecat.significance import gaussianize

D = Path(sys.argv[1])                                       # directory with the inputs; outputs go there too
s = np.load(D / "wht_sample.npz")
diag = json.loads((D / "noise_gauss_diag.json").read_text())
W = np.array(json.loads((Path(__file__).resolve().parents[2] / "runs/v15_bank.json").read_text())["weights"], float)
bands = [str(b) for b in s["bands"]]
pb = diag["per_band"]
f = np.array([pb[b]["c_b"] * (pb[b]["g_b_v18"] or 1.0) if b in pb else np.inf for b in bands])
sb = np.array([pb[b]["smoothed_sigma_cb_gb"] if b in pb else 1.0 for b in bands])        # true over assumed noise
iv = (s["wht"].reshape(len(bands), -1).T / f ** 2)[s["blank"].ravel()]
k = diag["models"]["cb_gb"]["k_eff"]
rng = np.random.default_rng(2)
a = W[None] * np.sqrt(iv)[:, None, :]
u = a / np.sqrt((a ** 2).sum(2, keepdims=True))
out = {}
for lab, scale in (("unit band noise", np.ones(len(bands))), ("band noise as measured (1.00-1.16)", sb)):
    sm = np.concatenate([np.einsum("pkn,pmn->pmk", u[i:i + 2000], rng.standard_normal((len(u[i:i + 2000]), 240, len(bands))) * scale).max(2).ravel()
                         for i in range(0, len(u), 2000)])
    g = gaussianize(sm, k); med = float(np.median(g))
    out[lab] = {"median": round(med, 3), "lower_sigma": round(med - float(np.percentile(g, 15.865)), 3),
                "upper_sigma": round(float(np.percentile(g, 84.135)) - med, 3), "p_lt_m3_pct": round(100 * float((g < -3).mean()), 3),
                "p_gt3_pct": round(100 * float((g > 3).mean()), 3)}
    print(f"cb_gb, K_eff {k}, {lab}: {out[lab]}")
r = json.loads((D / "pure_noise_mc.json").read_text()); r["pure_noise_cb_gb"] = out
(D / "pure_noise_mc.json").write_text(json.dumps(r, indent=1))
