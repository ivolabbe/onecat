"""Data for the detection-strategy page (MINERVA-UDS n3.0_v1.2): limits of detection images for high-z continuum
sources and single-band line emitters. Writes data.json. Uses odyssey.photometry.detection.required_flux.

Depths: median catalog error e_<band> (10 nJy) of the release SUPER catalog at the typical position (all 7 NIRCam
broad bands, the 9 MINERVA medium bands and ACS F435W, F606W, F814W; 159,810 sources). Bands that cover little of the
field (F775W, F850LP, F335M, F430M, F480M) are evaluated inside their own footprint only (line case).
Bandpasses: approximate top-hats between the half-power wavelengths. Detection: 50% completeness at the false-alarm
rate of a one-sided 5 sigma test in one band.
"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from odyssey.photometry.detection import required_flux, required_snr
from scipy import stats

sys.path.insert(0, str(Path.home() / "code/aperpy-maxmatched/src"))
from max_matched import SHAPE_TEMPLATES  # noqa: E402  (quiescent z = 3 and LRD A2744-QSO1 band shapes)

CAT = Path.home() / "Astro/PROJECTS/MINERVA/data/UDS/n3.0_v1.2/ACS+WEBB_chi-mean/MINERVA-UDS_n3.0_v1.2_ACS+WEBB_Kf444w_SUPER_CATALOG.fits"
EDGES = {"f435w": (0.361, 0.486), "f606w": (0.470, 0.718), "f775w": (0.693, 0.862), "f814w": (0.694, 0.964),
         "f850lp": (0.832, 1.050), "f090w": (0.795, 1.005), "f115w": (1.013, 1.282), "f140m": (1.331, 1.479),
         "f150w": (1.331, 1.668), "f162m": (1.542, 1.713), "f182m": (1.722, 1.968), "f200w": (1.755, 2.226),
         "f210m": (1.992, 2.201), "f250m": (2.412, 2.595), "f277w": (2.416, 3.127), "f300m": (2.831, 3.157),
         "f335m": (3.177, 3.537), "f356w": (3.140, 3.980), "f360m": (3.426, 3.814), "f410m": (3.866, 4.302),
         "f430m": (4.167, 4.398), "f444w": (3.880, 4.986), "f460m": (4.515, 4.747), "f480m": (4.662, 4.973)}
NIRCAM_BB = ["f090w", "f115w", "f150w", "f200w", "f277w", "f356w", "f444w"]
MB9 = ["f140m", "f162m", "f182m", "f210m", "f250m", "f300m", "f360m", "f410m", "f460m"]
ACS3 = ["f435w", "f606w", "f814w"]
LOWCOV = ["f775w", "f850lp", "f335m", "f430m", "f480m"]
LW = ["f277w", "f356w", "f444w"]
AB0 = 28.9                                                   # AB zero point of 10 nJy units

t = Table.read(CAT)
keep = (np.asarray(t["flag_star"]) == 0) & (np.asarray(t["flag_artifact"]) == 0)
def cov(b):
    e = np.asarray(t[f"e_{b}"], float); return np.isfinite(e) & (e > 0) & (e < 1e5)
typical = keep & np.all([cov(b) for b in NIRCAM_BB + MB9 + ACS3], axis=0)
anybb = keep & np.all([cov(b) for b in NIRCAM_BB], axis=0)
sig = {b: float(np.median(np.asarray(t[f"e_{b}"], float)[typical])) for b in NIRCAM_BB + MB9 + ACS3}
for b in LOWCOV:                                              # inside its own footprint
    sig[b] = float(np.median(np.asarray(t[f"e_{b}"], float)[keep & cov(b)]))
coverage = {b: float(np.mean(cov(b)[anybb])) for b in EDGES}
BANDS = sorted(NIRCAM_BB + MB9 + ACS3, key=lambda b: sum(EDGES[b]))
NIRCAM = [b for b in BANDS if b not in ACS3]

def ab(f):
    return float(AB0 - 2.5 * np.log10(f)) if np.isfinite(f) and f > 0 else None

def line_template(lam_um, bands):
    return np.array([1.0 / (EDGES[b][1] - EDGES[b][0]) if EDGES[b][0] <= lam_um <= EDGES[b][1] else 0.0 for b in bands])

def bank(bands):
    """Template bank of the max-over-matched-filters image: one line template per band (line at the band center,
    in every band containing it), flat-f_nu NIRCam and z ~ 8 continuum templates, and the aperpy SED shapes
    (quiescent z = 3, LRD A2744-QSO1)."""
    t = [line_template(0.5 * sum(EDGES[x]), bands) for x in sorted(EDGES, key=lambda b: sum(EDGES[b]))]
    flat = np.array([0.0 if b in ACS3 + ["f775w", "f850lp"] else 1.0 for b in bands])
    z8 = np.array([1.0 if EDGES[b][0] >= 1.0 else 0.0 for b in bands])   # aperpy 'z7': every band redward of F090W
    shapes = [np.array([SHAPE_TEMPLATES[k][b] for b in bands]) for k in SHAPE_TEMPLATES]
    lines = []
    for w in t:                                    # distinct line templates only, as in aperpy template_bank
        if w.any() and not any(np.array_equal(w, u) for u in lines):
            lines.append(w)
    return lines + [flat, z8] + shapes

def bank_flux(s, n, templates, sigma=5.0):
    """50% limit of max_k D_k: detection through the best-matching template, threshold for K independent templates
    at the false-alarm rate of a one-sided `sigma` test (conservative: the templates are correlated)."""
    z = stats.norm.isf(stats.norm.sf(sigma) / len(templates))
    best = max(np.sum(w * s / n ** 2) / np.sqrt(np.sum(w ** 2 / n ** 2)) for w in templates)
    return float(z / best)

def limits(sed, bands):
    """50% limits (normalization of sed) for each detection image, over the band set `bands`."""
    s = np.array([sed.get(b, 0.0) for b in bands]); n = np.array([sig[b] for b in bands])
    only = lambda names: np.where(np.isin(bands, names), n, np.inf)
    nircam = [b for b in bands if b not in ACS3 + ["f775w", "f850lp"]]
    return {"optimal": required_flux(s, n, "stack", s / n ** 2),
            "nircam_stack": required_flux(s, only(nircam), "stack", 1 / n ** 2),
            "chi_mean": required_flux(s, n, "chi2"),
            "lw_stack": required_flux(s, only(LW), "stack", 1 / n ** 2),
            "union": required_flux(s, n, "union"),
            "max_matched": bank_flux(s, n, bank(bands))}

# high-z continuum: flat f_nu redward of Lyman alpha, zero blueward
zs = np.round(np.arange(6.0, 14.01, 0.1), 2)
highz = {k: [] for k in ("optimal", "nircam_stack", "chi_mean", "lw_stack", "union", "max_matched")}
for z in zs:
    lb = 0.1216 * (1 + z)
    sed = {b: float(np.clip((hi - lb) / (hi - lo), 0, 1)) for b, (lo, hi) in EDGES.items()}
    for k, v in limits(sed, BANDS).items():
        highz[k].append(ab(v))

# single-band line emitters: line at the pivot of band X; f_nu in every band containing it (10 nJy per 1e-18 cgs)
def line_sed(lam_um):
    out = {}
    for b, (lo, hi) in EDGES.items():
        if lo <= lam_um <= hi:
            lam, dlam = lam_um * 1e4, (hi - lo) * 1e4           # Angstrom
            out[b] = 1e-18 * lam ** 2 / (2.998e18 * dlam) / 1e-31  # in units of 10 nJy
    return out
lines = []
for x in sorted(EDGES, key=lambda b: sum(EDGES[b])):
    bands = BANDS + ([x] if x in LOWCOV else [])
    lam = 0.5 * sum(EDGES[x])
    sed = {b: v for b, v in line_sed(lam).items() if b in bands}
    lim = limits(sed, bands)
    lines.append({"band": x, "lam_um": round(lam, 3), "in_bands": sorted(sed, key=lambda b: sum(EDGES[b])),
                  "coverage": round(coverage[x], 3),
                  **{k: (round(v, 3) if np.isfinite(v) else None) for k, v in lim.items()}})   # 1e-18 erg/s/cm2

def at(z):
    i = int(np.argmin(np.abs(zs - z))); return {k: highz[k][i] for k in highz}

idealized = {f"{case}_{n}": {s: round(required_snr(s, n, k), 2) for s in ("single", "chi2", "stack", "union")}
             for n in (3, 19, 24) for case, k in (("line", 1), ("flat", n))}
out = {"bands": [{"band": b, "sigma_10nJy": round(sig[b], 3), "mag5": round(AB0 - 2.5 * np.log10(5 * sig[b]), 2),
                  "coverage": round(coverage[b], 3), "lam_um": round(0.5 * sum(EDGES[b]), 3),
                  "typical": b in BANDS} for b in sorted(EDGES, key=lambda b: sum(EDGES[b]))],
       "z": zs.tolist(), "highz": highz, "highz_at": {str(z): at(z) for z in (7, 9, 11, 13)},
       "lines": lines, "idealized": idealized,
       "n_typical": int(typical.sum()), "n_anybb": int(anybb.sum())}
Path(__file__).with_name("data.json").write_text(json.dumps(out))
print(json.dumps(out["highz_at"], indent=0))
for r in lines:
    print(r["band"], r["in_bands"], {k: r[k] for k in ("optimal", "nircam_stack", "chi_mean", "lw_stack", "union")})
print(json.dumps(idealized))
