"""Analytic comparison of detection images in Wren's layout (rows: schemes, columns: source classes), at the depths of
the UDS injection section (21 bands; median v1.2 SUPER catalog errors, data.json), per pixel, at the false-alarm rate
of a one-sided 5 sigma test. Cell: 50% limit relative to the ideal chi-mean (smoothed before combining), mag, + deeper.

Columns: the test SEDs of v14 (main); formerly Wren's classes: flat f_nu; LBG z = 6-16 (flat f_nu redward of Lyman alpha);
quiescent z = 1-7 (EAZY corr_sfhz_13_bin3_av0.01); EELG z = 2-10 (corr_sfhz_13_bin0_av0.25 with H-beta + [O III] at rest
EW 1000 A); red/dusty/LRD (odyssey average LRD at z = 4-9 and corr_sfhz_13_bin2_av1.00 at z = 1-5); catalog population
(400 v1.2 SUPER sources with 10 < S/N(F444W) < 100); line in one band; line in two bands (medium band inside a broad band,
or two broad bands); random SED (uniform 0-1 per band, 300 draws). Then the four SEDs injected on UDS (v11).
Rows: oracle (the stack built for each SED), max-matched with onecat's default bank (K_eff from noise), the z = 7
(NIRCam opt) stack, positive-only chi-mean (Monte Carlo), LW stack, union of single bands.
Run with the odyssey environment: python wren_table.py  (writes wren_table.json).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats

HERE = Path(__file__).parent
sys.path.insert(0, str(Path.home() / "code/onecat/src"))
sys.path.insert(0, str(Path.home() / "code/onecat/scripts"))
sys.path.insert(0, str(Path.home() / "code/aperpy-maxmatched/src"))
import onecat as oc  # noqa: E402
from max_matched import SHAPE_TEMPLATES as APERPY_SHAPES  # noqa: E402
from odyssey.photometry.detection import required_flux  # noqa: E402

SIGMA, NMC = 5.0, 40000
P = stats.norm.sf(SIGMA)
DATA = Path(os.environ.get("DS_DATA", str(Path.home() / "data/minerva/kron_injections/detection_strategies/v01")))    # data.json (depths) of the detection page
data = json.loads((DATA / "data.json").read_text())
NOISE = {b["band"]: b["sigma_10nJy"] for b in data["bands"]}
EDGES = {b: tuple(v) for b, v in oc.BAND_EDGES.items()}
BANDS = [b for b in sorted(NOISE, key=lambda b: sum(EDGES[b])) if b not in ("f775w", "f850lp", "f430m")]   # the section
n = np.array([NOISE[b] for b in BANDS])
lam_c = {b: 0.5 * sum(EDGES[b]) for b in BANDS}
rng = np.random.default_rng(7)
Z = rng.normal(size=(NMC, len(BANDS)))


def vec(d):
    return np.array([max(float(d.get(b, 0.0)), 0.0) for b in BANDS])


# ---- the schemes: required flux (units of NOISE per unit SED) at 50% completeness
def f_chi(s):
    return required_flux(s, n, "chi2", sigma=SIGMA)


def f_stack(s, w):
    return required_flux(s, n, "stack", w, sigma=SIGMA)


def k_eff(W):
    U = W / n / np.linalg.norm(W / n, axis=1, keepdims=True)          # noise-weighted unit template vectors
    return float(np.log(0.5) / stats.norm.logcdf(np.median((Z @ U.T).max(1))))


BANK = np.array([t.weights for t in oc.default_bank(BANDS)])
KB = k_eff(BANK)
TB = stats.norm.isf(P / KB)


def f_bank(s):
    snr = (BANK @ (s / n ** 2)) / np.sqrt((BANK ** 2) @ (1 / n ** 2))
    return float(TB / snr.max()) if snr.max() > 0 else np.inf


w_mix = stats.binom.pmf(np.arange(len(BANDS) + 1), len(BANDS), 0.5)
CPOS = optimize.brentq(lambda c: sum(w_mix[j] * stats.chi2.sf(c, j) for j in range(1, len(BANDS) + 1)) - P, 1, 500)


def f_pos(s):
    u = s / n
    if not np.any(u > 0):
        return np.inf
    g = lambda f: np.median((np.maximum(f * u + Z, 0) ** 2).sum(1)) - CPOS
    return optimize.brentq(g, 1e-3, 1e4)


WZ7 = np.array([1 / x ** 2 if EDGES[b][0] >= 1.0 and not b.startswith(("f435", "f606", "f814")) else 0.0 for b, x in zip(BANDS, n)])
WLW = np.array([1 / x ** 2 if b in ("f277w", "f356w", "f444w") else 0.0 for b, x in zip(BANDS, n)])
SCHEMES = {"Best possible (oracle)": lambda s: f_stack(s, s / n ** 2),
           f"Max-matched (onecat, {len(BANK)} SEDs)": f_bank,
           "z = 7 stack (NIRCam opt)": lambda s: f_stack(s, WZ7),
           "Positive-only chi-mean": f_pos,
           "LW stack (release)": lambda s: f_stack(s, WLW),
           "Union of single bands": lambda s: required_flux(s, n, "union", sigma=SIGMA)}


def dmag(s):
    ref = f_chi(s)
    return {k: (2.5 * np.log10(ref / f(s)) if np.isfinite(f(s)) else None) for k, f in SCHEMES.items()}


# ---- the source classes
def lbg(z):
    lb = 0.1216 * (1 + z)
    return vec({b: np.clip((hi - lb) / (hi - lo), 0, 1) for b, (lo, hi) in EDGES.items()})


def line(lam):
    return vec({b: 1.0 / (hi - lo) for b, (lo, hi) in EDGES.items() if lo <= lam <= hi})


def eazy_classes():
    from eazy.filters import FilterFile
    from eazy.igm import Inoue14
    from make_shape_templates import band_values, eazy_shape
    import astropy.units as u
    from odyssey.agn.lrd import average_lrd
    ez = Path.home() / "Documents/Astro/SOFT/eazy-py/eazy-photoz"
    filt, igm = FilterFile(str(ez / "filters/FILTER.RES.latest")), Inoue14()
    sfhz = ez / "templates/sfhz"
    q = [vec(eazy_shape(sfhz / "corr_sfhz_13_bin3_av0.01.fits", z, filt, igm)[0]) for z in np.arange(1.0, 7.01, 0.5)]
    e = [vec(eazy_shape(sfhz / "corr_sfhz_13_bin0_av0.25.fits", z, filt, igm, ew_hb_oiii=1000.0)[0]) for z in np.arange(2.0, 10.01, 0.5)]
    lrd = average_lrd()
    wr = np.geomspace(500.0, 12000.0, 20000)
    fnu = np.asarray(lrd.fnu(wr * u.AA), float)
    red = [vec(band_values(wr * (1 + z), fnu * igm.full_IGM(z, wr * (1 + z)), filt)) for z in np.arange(4.0, 9.01, 0.5)]
    red += [vec(eazy_shape(sfhz / "corr_sfhz_13_bin2_av1.00.fits", z, filt, igm)[0]) for z in np.arange(1.0, 5.01, 0.5)]
    return q, e, red


def catalog(nsrc=400):
    from astropy.table import Table
    cat = Path.home() / "Astro/PROJECTS/MINERVA/data/UDS/n3.0_v1.2/ACS+WEBB_chi-mean/MINERVA-UDS_n3.0_v1.2_ACS+WEBB_Kf444w_SUPER_CATALOG.fits"
    t = Table.read(cat)
    ok = (np.asarray(t["flag_star"]) == 0) & (np.asarray(t["flag_artifact"]) == 0)
    for b in BANDS:
        e = np.asarray(t[f"e_{b}"], float)
        ok &= np.isfinite(e) & (e > 0) & (e < 1e5) & np.isfinite(np.asarray(t[f"f_{b}"], float))
    snr = np.asarray(t["f_f444w"], float) / np.asarray(t["e_f444w"], float)
    idx = np.flatnonzero(ok & (snr > 10) & (snr < 100))
    idx = rng.choice(idx, min(nsrc, len(idx)), replace=False)
    return [vec({b: float(t[f"f_{b}"][i]) for b in BANDS}) for i in idx]


def main():
    """Columns: the test SEDs of maxmatched_test v14 (v14/v14_seds.json), so this table and the measured one share them."""
    v14 = json.loads((HERE.parent / "runs" / "v14_seds.json").read_text())["seds"]
    label = {"flat_fnu": "flat f<sub>ν</sub>", "lrd_qso1": "LRD<br>A2744-QSO1", "quiescent_z3": "quiescent<br>z = 3",
             "continuum_z8": "continuum<br>z = 8", "catalog": "catalog<br>population", "line_f335m": "one line<br>(F335M, in F356W)",
             "two_lines": "two lines<br>([O III], Hα; z = 6.5)", "random": "random<br>SED"}
    classes = {label[k]: [vec(sd) for sd in v] for k, v in v14.items()}
    out = {"bands": BANDS, "k_eff_bank": round(KB, 2), "n_bank": len(BANK), "sigma": SIGMA, "classes": {}}
    for name, seds in classes.items():
        rows = [dmag(s) for s in seds if s.sum() > 0]
        out["classes"][name] = {"n": len(rows), **{k: (round(float(np.mean([r[k] for r in rows if r[k] is not None])), 3)
                                                     if all(r[k] is not None for r in rows) else None) for k in SCHEMES}}
        print(name.replace("<br>", " "), len(rows), {k[:14]: out["classes"][name][k] for k in SCHEMES}, flush=True)
    (Path(os.environ.get("DS_OUT", ".")) / "wren_table.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
