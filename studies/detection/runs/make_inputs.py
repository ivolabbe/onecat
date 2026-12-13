"""Inputs of maxmatched_test v14 (columns, user 2026-12-11: flat f_nu, LRD A2744-QSO1, quiescent z = 3, continuum z = 8
(the v11 shapes), catalog, one line in F335M (also in F356W, which contains it), two lines in two bands ([O III]+H-beta and H-alpha at z = 6.5), random) (run locally, onecat environment): v14_seds.json (the nine test SEDs, one redshift
each; catalog and random: 20 SEDs each, cycled over the injection positions) and v14_bank.json (onecat's default bank on
the 24 bands, minus the line templates of the three bands without data in the section: F775W, F850LP, F430M).
SED values are relative f_nu per band; fixed SEDs normalized at F444W (lines: at the line's band), catalog and random
SEDs at their brightest band.
`python make_inputs.py v23`: the v19 classes on the 21 bands that cover more than 10% of the default regions of
2026-12-13 (the 19 of v19 plus F335M and F480M): v23_seds.json, and v23_bank.json, onecat's default bank with the
dropout templates (17 lines + 8 SEDs) and the measured prior weights (onecat.with_priors).
`python make_inputs.py v19`: the same classes on the 19 bands of the v19 regions (F335M, F430M, F480M, F775W and F850LP
have no or patchy data there), the one-line class in F410M (and in F444W, which contains it): v19_seds.json and
v19_bank.json."""
import json
from pathlib import Path

import numpy as np
from astropy.table import Table

import onecat as oc
import sys
sys.path.insert(0, str(Path.home() / "code/aperpy-maxmatched/src"))
from max_matched import SHAPE_TEMPLATES as APERPY  # noqa: E402  (the v11 injected shapes)

HERE = Path(__file__).parent
V19 = sys.argv[1:] == ["v19"]
V23 = sys.argv[1:] == ["v23"]
BANDS = ["f435w", "f606w", "f775w", "f814w", "f850lp", "f090w", "f115w", "f140m", "f150w", "f162m", "f182m", "f200w",
         "f210m", "f250m", "f277w", "f300m", "f335m", "f356w", "f360m", "f410m", "f430m", "f444w", "f460m", "f480m"]
EMPTY = ("f775w", "f850lp", "f430m")                       # no data in the injection section
if V19:
    BANDS = [b for b in BANDS if b not in ("f335m", "f430m", "f480m", "f775w", "f850lp")]
    EMPTY = ()
if V23:                                                      # every band that covers more than 10% of the regions
    BANDS = [b for b in BANDS if b not in ("f430m", "f775w", "f850lp")]
    EMPTY = ()
SECTION = [b for b in BANDS if b not in EMPTY]
E = oc.BAND_EDGES
rng = np.random.default_rng(14)


def lbg(z):
    lb = 0.1216 * (1 + z)
    return {b: round(float(np.clip((E[b][1] - lb) / (E[b][1] - E[b][0]), 0, 1)), 5) for b in BANDS}


def shape(k):
    return {b: round(float(APERPY[k][b]), 5) for b in BANDS}


def norm_max(d):
    m = max(d[b] for b in SECTION)
    return {b: round(float(v / m), 5) for b, v in d.items()}


cat = Table.read(Path.home() / "Astro/PROJECTS/MINERVA/data/UDS/n3.0_v1.2/ACS+WEBB_chi-mean/MINERVA-UDS_n3.0_v1.2_ACS+WEBB_Kf444w_SUPER_CATALOG.fits")
ok = (np.asarray(cat["flag_star"]) == 0) & (np.asarray(cat["flag_artifact"]) == 0)
for b in SECTION:
    e = np.asarray(cat[f"e_{b}"], float)
    ok &= np.isfinite(e) & (e > 0) & (e < 1e5) & np.isfinite(np.asarray(cat[f"f_{b}"], float))
snr = np.asarray(cat["f_f444w"], float) / np.asarray(cat["e_f444w"], float)
idx = rng.choice(np.flatnonzero(ok & (snr > 10) & (snr < 100)), 20, replace=False)
catalog = [norm_max({b: max(float(cat[f"f_{b}"][i]), 0.0) if b in SECTION else 0.0 for b in BANDS}) for i in idx]
random = [norm_max({b: (float(rng.uniform(0, 1)) if b in SECTION else 0.0) for b in BANDS}) for _ in range(20)]
def lines_sed(z, lines):
    """f_nu per band of emission lines (rest um, relative flux) at redshift z: flux * lambda^2 / bandwidth in every band
    whose bandpass contains the line (top-hat bands), normalized to the brightest band."""
    out = {b: 0.0 for b in BANDS}
    for lam0, f in lines:
        lam = lam0 * (1 + z)
        for b in BANDS:
            if E[b][0] <= lam <= E[b][1]:
                out[b] += f * lam ** 2 / (E[b][1] - E[b][0])
    return norm_max(out)


# two lines in two different bands: [O III] + H-beta and H-alpha of a strong emitter at z = 6.5
# ([O III] 5007 : 4959 : H-beta = 6 : 2 : 1; H-alpha = 2.86 H-beta)
TWO = [(0.50082, 6.0), (0.49603, 2.0), (0.48627, 1.0), (0.65628, 2.86)]
seds = {"flat_fnu": [{b: 1.0 for b in BANDS}], "lrd_qso1": [shape("lrd_qso1")], "quiescent_z3": [shape("quiescent_z3")],
        "continuum_z8": [lbg(8.0)], "catalog": catalog,
        "line_f335m": [{"f335m": 1.0, "f356w": round((E["f335m"][1] - E["f335m"][0]) / (E["f356w"][1] - E["f356w"][0]), 5)}], "two_lines": [lines_sed(6.5, TWO)], "random": random}
norm = {k: "f444w" for k in seds} | {"line_f335m": "f335m", "two_lines": "brightest band", "catalog": "brightest band",
                                       "random": "brightest band"}
if V19 or V23:                                               # the line in F410M, inside F444W
    seds = {("line_f410m" if k == "line_f335m" else k): v for k, v in seds.items()}
    seds["line_f410m"] = [{"f410m": 1.0, "f444w": round((E["f410m"][1] - E["f410m"][0]) / (E["f444w"][1] - E["f444w"][0]), 5)}]
    norm = {("line_f410m" if k == "line_f335m" else k): ("f410m" if k == "line_f335m" else v) for k, v in norm.items()}
mags = {"flat_fnu": [26.6, 31.4], "lrd_qso1": [25.8, 30.6], "quiescent_z3": [26.6, 31.4], "continuum_z8": [26.6, 31.4],
        "catalog": [25.8, 31.0], "line_f335m": [24.2, 29.4], "two_lines": [24.2, 29.4],
        "random": [25.8, 31.0]}
if V19 or V23:
    mags["line_f410m"] = mags.pop("line_f335m")
TAG = "v23" if V23 else "v19" if V19 else "v14"
(HERE / f"{TAG}_seds.json").write_text(json.dumps({"seds": seds, "norm": norm, "mags": mags,
                                                  "catalog_ids": [int(cat["id"][i]) for i in idx]}, indent=1))
cov = np.array([0.0 if b in EMPTY else 1.0 for b in BANDS])
bank = oc.covered_bank(oc.default_bank(BANDS), cov, 0.1)     # NIRCam line templates, 10% coverage: 17 lines + 4 SEDs
out = {"names": [t.name for t in bank], "weights": [[round(float(x), 6) for x in t.weights] for t in bank]}
if V23:                                                      # the measured prior of the dropout bank, and its bands
    out.update(prior=[round(float(t.prior), 6) for t in oc.with_priors(bank)], bands=BANDS)
(HERE / (f"{TAG}_bank.json" if (V19 or V23) else "v15_bank.json")).write_text(json.dumps(out, indent=1))
print(len(bank), "templates:", [t.name for t in bank])
print({k: len(v) for k, v in seds.items()})
