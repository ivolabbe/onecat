"""Static population mix for injections (writes src/onecat/data/population_mix.json).

The mix is a table of SED classes and their share of the sources per F444W AB magnitude bin, for drawing the SED of
an injected source at a given magnitude (onecat.inject.population). Run with an environment that has eazy-py, h5py and
matplotlib (e.g. ~/venvs/odyssey), from this folder:

    python make_population_mix.py <eazy-photoz dir> --spectra <root> --fractions <root> [<root> ...] [--plot out.png]

A <root> is the path of a DJA grizli catalog without its endings: <root>_phot_apcorr.fits, <root>.eazypy.zout.fits
and, for --spectra, <root>.eazypy.h5.

Classes: redshift bins Z_EDGES; below Z_COLOR_MAX every bin is split by the rest-frame U - V color of the EAZY fit
(UV_EDGES: blue, mid, red), above it a bin is one class. Sources: F444W total flux with S/N >= MIN_SNR, z_phot > 0.
    fractions  share of each class among the sources of the --fractions catalogs per magnitude bin (MAG_EDGES).
    SED        the median of the members' rest-frame best-fit spectra in the --spectra catalog (EAZY coefficients
               times templates, each spectrum normalized over NORM_WINDOW), placed at the class's median redshift,
               with the IGM of Inoue+14, averaged over the bands as in make_shape_templates.py and normalized to F444W.
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
from datetime import date
from pathlib import Path

import h5py
import numpy as np
from astropy.io import fits
from eazy.filters import FilterFile
from eazy.hdf5 import templates_from_hdf5
from eazy.igm import Inoue14
from make_shape_templates import FILTER_INDEX, band_values

log = logging.getLogger("make_population_mix")

Z_EDGES = (0.0, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0, 20.0)
Z_COLOR_MAX = 4.5                      # bins below this redshift are split by color
UV_EDGES = (0.3, 0.8)                  # rest-frame U - V (AB) limits of blue | mid | red
COLORS = ("blue", "mid", "red")
MAG_EDGES = tuple(np.arange(22.0, 29.01, 1.0))   # F444W AB (total)
MIN_SNR = 10.0                         # F444W total flux
NORM_WINDOW = (5100.0, 5800.0)         # rest-frame Angstrom, free of strong lines
MAX_SPECTRA = 1000                     # members per class in the median spectrum
ZP_UJY = 23.9
SEED = 1


def class_names() -> list[str]:
    """Class names in table order: z<lo>-<hi>_<color> below Z_COLOR_MAX, z<lo>-<hi> above."""
    out = []
    for lo, hi in itertools.pairwise(Z_EDGES):
        if hi <= Z_COLOR_MAX:
            out += [f"z{lo:g}-{hi:g}_{c}" for c in COLORS]
        else:
            out.append(f"z{lo:g}-{hi:g}")
    return out


def read_sources(root: str) -> dict[str, np.ndarray]:
    """F444W AB magnitude, S/N, z_phot and rest U - V of every row of a DJA catalog, and the selection `good`."""
    with fits.open(f"{root}.eazypy.zout.fits") as hz, fits.open(f"{root}_phot_apcorr.fits", memmap=True) as hp:
        z, p = hz[1].data, hp[1].data
        if not np.array_equal(z["id"], p["id"]):
            raise ValueError(f"{root}: the zout and photometry rows differ")
        flux, err = np.asarray(p["f444w_tot_1"], float), np.asarray(p["f444w_etot_1"], float)
        zphot = np.asarray(z["z_phot"], float)
        rest_u, rest_v = np.asarray(z["restU"], float), np.asarray(z["restV"], float)
    ok = np.isfinite(flux) & np.isfinite(err) & (flux > 0) & (err > 0)
    mag = np.where(ok, ZP_UJY - 2.5 * np.log10(np.where(ok, flux, 1.0)), np.nan)
    snr = np.where(ok, flux / np.where(ok, err, 1.0), 0.0)
    pos = (rest_u > 0) & (rest_v > 0)
    uv = np.where(pos, -2.5 * np.log10(np.where(pos, rest_u, 1.0) / np.where(pos, rest_v, 1.0)), np.nan)
    good = ok & (snr >= MIN_SNR) & (zphot > 0) & (zphot < Z_EDGES[-1]) & np.isfinite(uv)
    return {"mag": mag, "snr": snr, "z": zphot, "uv": uv, "good": good}


def class_index(z: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Index into class_names() for every source (z inside Z_EDGES)."""
    zi = np.clip(np.digitize(z, Z_EDGES) - 1, 0, len(Z_EDGES) - 2)
    n_color_bins = int(np.sum(np.array(Z_EDGES[1:]) <= Z_COLOR_MAX))
    ci = np.digitize(uv, UV_EDGES)
    return np.where(zi < n_color_bins, zi * len(COLORS) + ci, n_color_bins * len(COLORS) + zi - n_color_bins)


def fraction_table(sources: list[dict[str, np.ndarray]], n_class: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fractions [class, magnitude bin] of all catalogs together, sources per bin, fractions per catalog)."""
    counts = np.zeros((len(sources), n_class, len(MAG_EDGES) - 1))
    for i, s in enumerate(sources):
        g = s["good"]
        k, m = class_index(s["z"][g], s["uv"][g]), np.digitize(s["mag"][g], MAG_EDGES) - 1
        inside = (m >= 0) & (m < len(MAG_EDGES) - 1)
        np.add.at(counts[i], (k[inside], m[inside]), 1)
    total = counts.sum(axis=0)
    per_field = counts / counts.sum(axis=1, keepdims=True)
    return total / total.sum(axis=0), total.sum(axis=0), per_field


def rest_spectra(root: str, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rest-frame wavelength (A) and best-fit f_nu (no IGM) of the given rows: EAZY coefficients times the templates
    of the fit (each at its tabulated redshift nearest to z_best, on the wavelength grid of the first template)."""
    h5 = f"{root}.eazypy.h5"
    templates = templates_from_hdf5(h5)
    with h5py.File(h5, "r") as h:
        zbest = h["fit/zbest"][:][rows]
        coeffs = h["fit/coeffs_best"][:][rows] * h["fit/tempfilt_scale"][:]
    wave = np.asarray(templates[0].wave, float)
    grid = np.asarray(templates[0].redshifts, float)
    nearest = np.argmin(np.abs(zbest[:, None] - grid[None, :]), axis=1)
    out = np.zeros((len(rows), wave.size), np.float32)
    for j in np.unique(nearest):
        flux = np.array([np.interp(wave, t.wave, t.flux_fnu(z=float(grid[j]), redshift_type="nearest"), left=0, right=0)
                         for t in templates])
        sel = nearest == j
        out[sel] = coeffs[sel] @ flux
    return wave, out


def class_seds(root: str, src: dict[str, np.ndarray], z_class: np.ndarray, filters: FilterFile,
               rng: np.random.Generator) -> tuple[list[dict[str, float]], list[int]]:
    """Band values (relative to F444W) of every class's median spectrum, and the number of spectra in each median."""
    igm = Inoue14()
    k_all = np.where(src["good"], class_index(src["z"], np.nan_to_num(src["uv"])), -1)
    seds, n_used = [], []
    for k, zc in enumerate(z_class):
        rows = np.flatnonzero(k_all == k)
        if len(rows) > MAX_SPECTRA:
            rows = np.sort(rng.choice(rows, MAX_SPECTRA, replace=False))
        if len(rows) < 20:
            raise ValueError(f"class {class_names()[k]}: only {len(rows)} spectra; widen its bin")
        wave, spec = rest_spectra(root, rows)
        win = (wave >= NORM_WINDOW[0]) & (wave <= NORM_WINDOW[1])
        norm = spec[:, win].mean(axis=1)
        med = np.median(spec[norm > 0] / norm[norm > 0, None], axis=0).astype(float)
        obs = (wave > 300.0) & (wave * (1 + zc) < 8.0e4)
        wobs = wave[obs] * (1 + zc)
        seds.append(band_values(wobs, med[obs] * igm.full_IGM(zc, wobs), filters))
        n_used.append(int(np.sum(norm > 0)))
    return seds, n_used


def plot(path: Path, names: list[str], frac: np.ndarray, seds: list[dict[str, float]], z_class: np.ndarray,
         pivots: dict[str, float]) -> None:
    """Fractions against magnitude (stacked) and the class SEDs (f_nu relative to F444W against band pivot)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter

    centers = 0.5 * (np.array(MAG_EDGES[:-1]) + np.array(MAG_EDGES[1:]))
    colors = plt.get_cmap("turbo")(np.linspace(0.05, 0.95, len(names)))
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"right": 0.84, "left": 0.05, "wspace": 0.16})
    a.stackplot(centers, 100 * frac, colors=colors)
    a.set(xlabel="F444W (AB, total)", ylabel="share of sources (%)", xlim=(centers[0], centers[-1]), ylim=(0, 100),
          title="Share of each class (stacked, first class at the bottom)")
    bands = sorted(pivots, key=pivots.get)
    for name, sed, zc, c in zip(names, seds, z_class, colors, strict=True):
        b.plot([pivots[x] for x in bands], [max(sed[x], 1e-4) for x in bands], "-o", ms=2.5, lw=1, color=c,
               label=f"{name} (z = {zc:.2f})")
    b.set(xscale="log", yscale="log", xlabel="band pivot wavelength (micron)", ylabel="f_nu / f_nu(F444W)",
          ylim=(1e-3, 5), title="Class SEDs (band averages)")
    b.set_xticks([0.5, 1, 2, 3, 4, 5], labels=["0.5", "1", "2", "3", "4", "5"])
    b.xaxis.set_minor_formatter(NullFormatter())
    handles, labels = b.get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], fontsize=8, loc="center right", frameon=False, title="class (SED redshift)")
    fig.savefig(path, dpi=130)
    log.info("wrote %s", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("eazy_dir", help="eazy-photoz folder (filters/FILTER.RES.latest)")
    ap.add_argument("--spectra", required=True, help="catalog root with the EAZY h5 file, for the class SEDs")
    ap.add_argument("--fractions", required=True, nargs="+", help="catalog roots for the fractions")
    ap.add_argument("--plot", help="figure of the fractions and SEDs (png)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    names = class_names()
    fields = [read_sources(r) for r in args.fractions]
    frac, n_bin, per_field = fraction_table(fields, len(names))
    z_all = np.concatenate([f["z"][f["good"]] for f in fields])
    k_all = np.concatenate([class_index(f["z"][f["good"]], f["uv"][f["good"]]) for f in fields])
    z_class = np.array([np.median(z_all[k_all == k]) for k in range(len(names))])
    spread = float(np.nanmax(np.abs(per_field[0] - per_field[-1]))) if len(fields) > 1 else float("nan")

    filters = FilterFile(str(Path(args.eazy_dir) / "filters" / "FILTER.RES.latest"))
    seds, n_spec = class_seds(args.spectra, read_sources(args.spectra), z_class, filters, np.random.default_rng(SEED))

    head = "class".ljust(14) + "  z   " + " ".join(f"{a:.0f}-{b:.0f}".rjust(6) for a, b in itertools.pairwise(MAG_EDGES))
    log.info("share of sources (%%) per F444W AB bin\n%s", head)
    for name, zc, row in zip(names, z_class, frac, strict=True):
        log.info("%s %5.2f %s", name.ljust(14), zc, " ".join(f"{100 * x:6.2f}" for x in row))
    log.info("%s %s", "sources".ljust(20), " ".join(f"{int(n):6d}" for n in n_bin))
    log.info("largest difference between the first and last catalog: %.1f percentage points", 100 * spread)

    out = {
        "reference_band": "f444w",
        "mag_edges": [float(m) for m in MAG_EDGES],
        "n_sources": [int(n) for n in n_bin],
        "classes": {
            name: {"z": round(float(zc), 3), "fraction": [round(float(x), 5) for x in row], "bands": sed,
                   "n_spectra": n}
            for name, zc, row, sed, n in zip(names, z_class, frac, seds, n_spec, strict=True)
        },
        "provenance": {
            "definition": f"redshift bins {list(Z_EDGES)} (EAZY z_phot); below z = {Z_COLOR_MAX} split at rest-frame "
                          f"U - V = {list(UV_EDGES)} (AB, EAZY restU and restV) into {list(COLORS)}",
            "selection": f"F444W total flux (f444w_tot_1) S/N >= {MIN_SNR:g}, z_phot > 0; stars not removed",
            "fractions_from": [Path(r).name for r in args.fractions],
            "spectra_from": Path(args.spectra).name,
            "sed": f"median of up to {MAX_SPECTRA} rest-frame best-fit spectra per class (EAZY coefficients times "
                   f"templates, normalized over {NORM_WINDOW[0]:g}-{NORM_WINDOW[1]:g} A), at the class's median "
                   "redshift",
            "normalization": "f_nu per band / f_nu(F444W)",
            "igm": "Inoue+14 (eazy.igm)",
            "filters": "EAZY FILTER.RES.latest",
            "field_difference_pp": round(100 * spread, 1),
            "outside_mag_edges": "fractions of the first and last bin are held (extrapolation)",
            "made_by": "scripts/make_population_mix.py",
            "date": str(date.today()),
        },
    }
    dest = Path(__file__).resolve().parents[1] / "src" / "onecat" / "data" / "population_mix.json"
    dest.write_text(json.dumps(out, indent=1))
    log.info("wrote %s", dest)
    if args.plot:
        pivots = {b: float(filters[i].pivot) / 1e4 for b, i in FILTER_INDEX.items()}
        plot(Path(args.plot), names, frac, seds, z_class, pivots)


if __name__ == "__main__":
    main()
