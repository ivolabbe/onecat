"""Prior weights of the default template bank from release catalogs with photometric redshifts
(writes src/onecat/data/bank_prior.json and, with --plot, a figure).

The prior weight w_k of template k is the fraction of real sources near the detection limit whose SED is closest to
that template: the sources that template k detects best. For every catalog source the S/N of each template follows
from its catalog fluxes f_b and errors e_b,

    S_k = sum_b t_kb f_b / e_b^2 / sqrt(sum_b t_kb^2 / e_b^2)

and the source is assigned to the template with the largest S_k (S_max). Noise moves faint sources between templates
(a flat source with one high band is taken for a line), which inflates the rare templates. The observed shares in a
bin of S_max are therefore corrected with a confusion matrix C[j, k] = P(assigned to j | SED of template k), simulated
with the error vectors and S_max of the sources in the bin: the weights w >= 0 that solve C w = observed shares
(non-negative least squares, normalized to sum 1).

Sample per field: use_phot = 1 and valid data (finite flux, positive error) in every band of the field's band list,
the bands (ACS F435W, F606W, F814W and NIRCam) with valid data for at least --min-coverage (0.4) of the use_phot
sources: on UDS and EGS the area with the medium bands.
Line templates of bands outside a field's list get no estimate from that field. Fields are pooled by source count.
The photometric redshifts (EAZY z_phot) describe what each template catches (their 16th, 50th and 84th percentiles,
and for a dropout template the fraction of its sources whose z_phot puts the Lyman break in or beyond the dropout
band); they do not enter the weights.

Usage: python make_bank_prior.py --field UDS <catalog.fits> <zout.fits> --field EGS <catalog.fits> <zout.fits>
                                  [--plot <out.png>] [--bin 7 10]
       python make_bank_prior.py --plot <out.png>        (the figure alone, from the stored bank_prior.json)
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import date
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.optimize import nnls

import onecat as oc
from onecat.templates import _SHAPES, HST_BANDS, SHAPE_TEMPLATES

log = logging.getLogger("make_bank_prior")
ACS_USED = ("f435w", "f606w", "f814w")
SNR_BINS = ((5.0, 7.0), (7.0, 10.0), (10.0, 20.0), (20.0, 50.0))
N_SIM = 20000


def field_bands(names: list[str]) -> list[str]:
    """Catalog bands onecat detects on: ACS F435W, F606W, F814W and every NIRCam band with a bandpass and SED values."""
    cat = [c[2:] for c in names if c.startswith("f_f")]
    shapes = next(iter(SHAPE_TEMPLATES.values()))
    return [b for b in cat if b in oc.BAND_EDGES and b in shapes and (b in ACS_USED or b not in HST_BANDS)]


def template_snr(f: np.ndarray, e: np.ndarray, w: np.ndarray) -> np.ndarray:
    """S_k (n, K) for fluxes f and errors e (n, B) and template weights w (K, B)."""
    iv = 1.0 / e ** 2
    return (f * iv) @ w.T / np.sqrt(iv @ (w ** 2).T)


def confusion(e: np.ndarray, smax: np.ndarray, w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """C[j, k]: probability that a source with the SED of template k, at its own S/N drawn from smax and with error
    vectors drawn from e, is assigned to template j."""
    k_t = len(w)
    c = np.zeros((k_t, k_t))
    pick = rng.integers(0, len(e), N_SIM)
    ee, ss = e[pick], smax[pick]
    for k in range(k_t):
        own = np.sqrt(((w[k] / ee) ** 2).sum(axis=1))             # S/N of template k per unit amplitude
        f = ss[:, None] / own[:, None] * w[k][None, :] + rng.standard_normal(ee.shape) * ee
        c[:, k] = np.bincount(template_snr(f, ee, w).argmax(axis=1), minlength=k_t) / N_SIM
    return c


def one_field(name: str, cat_file: str, zout_file: str, min_coverage: float, rng: np.random.Generator) -> dict:
    with fits.open(cat_file, memmap=True) as h:
        d = h[1].data
        use = np.asarray(d["use_phot"]) == 1
        bands = field_bands(list(h[1].columns.names))
        f = np.array([np.asarray(d[f"f_{b}"], np.float64)[use] for b in bands]).T
        e = np.array([np.asarray(d[f"e_{b}"], np.float64)[use] for b in bands]).T
    with fits.open(zout_file, memmap=True) as h:
        zphot = np.asarray(h[1].data["z_phot"], np.float64)[use]
    valid = np.isfinite(f) & np.isfinite(e) & (e > 0)
    keep = valid.mean(axis=0) >= min_coverage
    bands = [b for b, k in zip(bands, keep, strict=True) if k]
    full = valid[:, keep].all(axis=1)
    f, e, zphot = f[full][:, keep], e[full][:, keep], zphot[full]
    bank = oc.default_bank(bands)
    names = [t.name for t in bank]
    w = np.array([t.weights / t.weights.max() for t in bank])
    s = template_snr(f, e, w)
    win, smax = s.argmax(axis=1), s.max(axis=1)
    out = {"bands": bands, "templates": names, "n_sources": len(f), "bins": {}}
    for lo, hi in SNR_BINS:
        sel = (smax >= lo) & (smax < hi)
        obs = np.bincount(win[sel], minlength=len(names)) / max(sel.sum(), 1)
        c = confusion(e[sel], smax[sel], w, rng)
        sol, _ = nnls(c, obs)
        sol /= sol.sum()
        zinfo, lyman = {}, {}
        for k, nm in enumerate(names):
            zz = zphot[sel & (win == k)]
            zz = zz[np.isfinite(zz) & (zz > 0)]
            if len(zz) >= 5:
                zinfo[nm] = [round(float(q), 2) for q in np.percentile(zz, [16, 50, 84])]
                if nm.startswith("dropout_"):                    # z_phot puts the Lyman break in or beyond the band
                    lyman[nm] = round(float((zz >= oc.BAND_EDGES[nm[8:]][0] / 0.121567 - 1).mean()), 4)
        out["bins"][f"{lo:g}-{hi:g}"] = {"n": int(sel.sum()), "observed": dict(zip(names, obs.round(5).tolist(), strict=True)),
                                        "corrected": dict(zip(names, sol.round(5).tolist(), strict=True)),
                                        "flat_kept": round(float(c[names.index("flat"), names.index("flat")]), 4),
                                        "z_phot_16_50_84": zinfo, "lyman_break_fraction": lyman}
        log.info("%s S_max %g-%g: %d sources; flat source assigned to flat %.1f%%", name, lo, hi, sel.sum(),
                 100 * c[names.index("flat"), names.index("flat")])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", nargs=3, action="append", metavar=("NAME", "CATALOG", "ZOUT"))
    ap.add_argument("--min-coverage", type=float, default=0.4)
    ap.add_argument("--bin", nargs=2, type=float, default=(7.0, 10.0), help="S_max bin of the adopted prior")
    ap.add_argument("--plot")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    dest = Path(__file__).resolve().parents[1] / "src" / "onecat" / "data" / "bank_prior.json"
    if not a.field:                                              # figure only, from the stored result
        plot(json.loads(dest.read_text()), a.plot)
        return
    rng = np.random.default_rng(13)
    fields = {n: one_field(n, c, z, a.min_coverage, rng) for n, c, z in a.field}
    key = f"{a.bin[0]:g}-{a.bin[1]:g}"
    names = sorted({t for r in fields.values() for t in r["templates"]},
                   key=lambda t: (not t.startswith("line_"), t))
    pooled = {}
    for t in names:                                              # pooled over the fields that have the template
        num = sum(r["bins"][key]["corrected"][t] * r["bins"][key]["n"] for r in fields.values() if t in r["templates"])
        den = sum(r["bins"][key]["n"] for r in fields.values() if t in r["templates"])
        pooled[t] = num / den
    total = sum(pooled.values())
    pooled = {t: round(v / total, 5) for t, v in pooled.items()}
    lines = [v for t, v in pooled.items() if t.startswith("line_")]
    res = {"prior": pooled, "line_default": round(float(np.median(lines)), 5), "snr_bin": list(a.bin),
           "rule": "share of catalog sources assigned to each template (largest template S/N from the catalog fluxes "
                   "and errors), corrected for noise with a simulated confusion matrix, pooled over the fields by "
                   "source count; line_default (the median line weight) is for line templates without an estimate",
           "fields": fields, "catalogs": {n: [Path(c).name, Path(z).name] for n, c, z in a.field},
           "made_by": "scripts/make_bank_prior.py", "date": str(date.today())}
    dest.write_text(json.dumps(res, indent=1))
    log.info("wrote %s", dest)
    cont = {t: v for t, v in pooled.items() if not t.startswith("line_")}
    log.info("prior (S_max %s): %s; lines in total %.4f (median per line %.5f)", key, cont, sum(lines), res["line_default"])
    if a.plot:
        plot(res, a.plot)


def plot(res: dict, path: str) -> None:
    """Adopted prior per template (bars), with the observed (uncorrected) pooled shares as open markers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, mute, grid = "#191919", "#666666", "#e7e7e7"
    key = f"{res['snr_bin'][0]:g}-{res['snr_bin'][1]:g}"
    names = list(res["prior"])
    obs = {}
    for t in names:
        fl = [r for r in res["fields"].values() if t in r["templates"]]
        obs[t] = sum(r["bins"][key]["observed"][t] * r["bins"][key]["n"] for r in fl) / sum(r["bins"][key]["n"] for r in fl)
    label = lambda t: f"line in {t[5:].upper()}" if t.startswith("line_") else {
        "flat": "flat f$_\\nu$", "quiescent_z3": "quiescent, z = 3", "lrd_z6": "little red dot, z = 6"}.get(
        t, f"{t[8:].upper()} dropout, z = {_SHAPES[t]['z']:.1f}" if t in _SHAPES else t)
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.2, 0.3 * len(names) + 1.4))
    v = np.array([res["prior"][t] for t in names])
    ax.barh(y, np.maximum(v, 1e-5), height=0.62, color="#257de0", label="prior (corrected for noise)")
    ax.plot([obs[t] for t in names], y, "o", mfc="white", mec=ink, ms=6, label="observed share, before the correction")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1.0)
    ax.set_title("Prior weight of each template of the default bank", loc="left", color=ink, fontsize=11)
    ax.set_yticks(y, [label(t) for t in names], fontsize=9)
    ax.invert_yaxis()
    for yi, vi in zip(y, v, strict=True):
        ax.text(1.01, yi, f"{100 * vi:.2f}%" if vi < 0.1 else f"{100 * vi:.1f}%", va="center", fontsize=8, color=ink,
                transform=ax.get_yaxis_transform())
    ax.set_xlabel(f"share of sources at template S/N {key} (UDS + EGS)", color=mute)
    ax.grid(axis="x", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=mute, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", bbox_to_anchor=(0.99, 0.98))
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
