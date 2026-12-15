"""A mock MINERVA-UDS cutout in the layout of the real one (data/), for the fast, data-free run of the example.

The ten bands of the cutout (F606W, F814W, F115W ... F444W with the medium bands F335M and F410M) on a 512 x 512 px
grid at 0.04"/px with a TAN WCS; Gaussian PSFs of each band's FWHM; white noise from the weight maps (a deeper disk
with twice the weight); 250 galaxies (Sersic x PSF, onecat.inject.render) from 20 to 32 AB in F444W with counts
dN/dm ~ 10^(0.2 m) and about 15 brighter than 26 AB (deep NIRCam counts, so the detection limit near 30.5 AB lies inside
the range and bright halos overlap as in real data), five SED classes (flat f_nu, red continuum, a line emitter in
F410M, LRD-like, quiescent) and four stars.

Writes, in the input directory (default ./mock_data), the files the real cutout has:
    uds_<band>_sci.fits, uds_<band>_wht.fits   science (10 nJy, AB zero point 28.9) and inverse variance
    psfs/<band>_psf.fits                       101 x 101 px PSF, unit sum
and truth.fits (the injected sources: position, r_e, n, q, class, flux per band in 10 nJy).
Usage: python make_mock.py [input_dir] [--size N]   (N x N px; galaxies and stars scale with the area: 512 px, the
default, has 250 and 4)
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from onecat.inject.render import render_source
from onecat.templates import SHAPE_TEMPLATES

log = logging.getLogger("make_mock")

BANDS = ("f606w", "f814w", "f115w", "f150w", "f200w", "f277w", "f335m", "f356w", "f410m", "f444w")
LAMBDA_UM = {"f606w": 0.59, "f814w": 0.80, "f115w": 1.15, "f150w": 1.50, "f200w": 1.99, "f277w": 2.76, "f335m": 3.36,
             "f356w": 3.57, "f410m": 4.08, "f444w": 4.40}
FWHM_ARCSEC = {"f606w": 0.085, "f814w": 0.095, "f115w": 0.040, "f150w": 0.050, "f200w": 0.066, "f277w": 0.092,
               "f335m": 0.111, "f356w": 0.116, "f410m": 0.137, "f444w": 0.145}
RMS = {"f606w": 0.030, "f814w": 0.034, "f115w": 0.024, "f150w": 0.022, "f200w": 0.020, "f277w": 0.016,
       "f335m": 0.026, "f356w": 0.016, "f410m": 0.028, "f444w": 0.018}      # per pixel, 10 nJy, shallow part
PIXEL = 0.04                     # arcsec / px
SIZE = 512
ZP = 28.9                        # 10 nJy
PSF_HALF = 50
CENTER = (34.40, -5.20)          # deg, UDS-like
N_GAL, N_STAR = 250, 4
MAG_RANGE, COUNT_SLOPE = (20.0, 32.0), 0.2      # F444W AB; dN/dm ~ 10^(COUNT_SLOPE m)
SEED = 2026


def sed(kind: str, rng: np.random.Generator) -> dict[str, float]:
    """Flux per band relative to F444W (f_nu)."""
    if kind == "flat":
        return dict.fromkeys(BANDS, 1.0)
    if kind == "red":                                       # f_nu ~ lambda^beta, beta 1-2.5
        beta = rng.uniform(1.0, 2.5)
        return {b: (LAMBDA_UM[b] / LAMBDA_UM["f444w"]) ** beta for b in BANDS}
    if kind == "line":                                      # flat continuum c plus a line in F410M, also inside F444W
        c = rng.uniform(0.2, 0.5)                           # (diluted by the bandwidth ratio 0.43); F444W = 1
        return dict.fromkeys(BANDS, c) | {"f410m": c + (1 - c) / 0.43, "f444w": 1.0}
    if kind in ("lrd_z6", "quiescent_z3"):
        return {b: float(SHAPE_TEMPLATES[kind][b]) for b in BANDS}
    raise ValueError(kind)


def gaussian(half: int, fwhm_pix: float) -> np.ndarray:
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    g = np.exp(-(x ** 2 + y ** 2) / (2 * (fwhm_pix / 2.3548) ** 2))
    return (g / g.sum()).astype(np.float32)


def wcs(size: int = SIZE) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = list(CENTER)
    w.wcs.crpix = [size / 2 + 0.5, size / 2 + 0.5]
    w.wcs.cdelt = [-PIXEL / 3600, PIXEL / 3600]
    return w


def main(out: Path, size: int = SIZE) -> None:
    rng = np.random.default_rng(SEED)
    n_gal, n_star = round(N_GAL * (size / SIZE) ** 2), round(N_STAR * (size / SIZE) ** 2)
    (out / "psfs").mkdir(parents=True, exist_ok=True)
    head = wcs(size).to_header()
    yy, xx = np.mgrid[:size, :size]
    deep = np.hypot(xx - 0.62 * size, yy - 0.45 * size) < 0.28 * size
    psfs = {b: gaussian(PSF_HALF, FWHM_ARCSEC[b] / PIXEL) for b in BANDS}
    for b in BANDS:
        fits.PrimaryHDU(psfs[b]).writeto(out / "psfs" / f"{b}_psf.fits", overwrite=True)

    # sources: magnitudes in F444W from dN/dm ~ 10^(0.2 m) (inverse CDF), sizes shrinking with magnitude
    kinds = rng.choice(["flat", "red", "line", "lrd_z6", "quiescent_z3"], n_gal, p=[0.4, 0.25, 0.15, 0.1, 0.1])
    span = 10 ** (COUNT_SLOPE * (MAG_RANGE[1] - MAG_RANGE[0])) - 1
    mag = MAG_RANGE[0] + np.log10(1 + rng.uniform(0, 1, n_gal) * span) / COUNT_SLOPE
    re_arcsec = np.clip(10 ** (np.log10(0.25) - 0.12 * (mag - 24) + rng.normal(0, 0.25, n_gal)), 0.02, 1.0)
    rows = []
    for i in range(n_gal + n_star):
        star = i >= n_gal
        k = "flat" if star else kinds[i]
        rows.append({"id": i + 1, "x": rng.uniform(10, size - 10), "y": rng.uniform(10, size - 10),
                     "mag_f444w": rng.uniform(19.5, 24.0) if star else mag[i], "kind": "star" if star else k,
                     "re_arcsec": 0.0 if star else re_arcsec[i],
                     "n": 1.0 if star else float(rng.choice([1.0, 1.0, 2.5, 4.0])),
                     "q": 1.0 if star else rng.uniform(0.35, 1), "theta": rng.uniform(0, np.pi), "sed": sed(k, rng)})
    sci = {b: np.zeros((size, size), np.float32) for b in BANDS}
    for r in rows:
        f444 = 10 ** (-0.4 * (r["mag_f444w"] - ZP))
        re_pix = r["re_arcsec"] / PIXEL
        half = int(min(120, max(25, 8 * re_pix + 3 * FWHM_ARCSEC["f444w"] / PIXEL)))
        ix, iy = round(r["x"]), round(r["y"])
        y0, y1, x0, x1 = max(0, iy - half), min(size, iy + half + 1), max(0, ix - half), min(size, ix + half + 1)
        for b in BANDS:
            stamp = render_source(psfs[b], (y1 - y0, x1 - x0), r["x"] - x0, r["y"] - y0, re_pix, r["n"], r["q"], r["theta"])
            sci[b][y0:y1, x0:x1] += (f444 * r["sed"][b] * stamp).astype(np.float32)
    for b in BANDS:
        rms = np.where(deep, RMS[b] / np.sqrt(2), RMS[b]).astype(np.float32)
        h = head.copy()
        h["BUNIT"], h["ZP"] = ("10nJy", "flux unit"), (ZP, "AB zero point")
        img = sci[b] + rng.normal(0, 1, (size, size)).astype(np.float32) * rms
        fits.PrimaryHDU(img.astype(np.float32), h).writeto(out / f"uds_{b}_sci.fits", overwrite=True)
        fits.PrimaryHDU((1 / rms ** 2).astype(np.float32), h).writeto(out / f"uds_{b}_wht.fits", overwrite=True)
    t = Table(rows=[{k: v for k, v in r.items() if k != "sed"} for r in rows])
    for b in BANDS:
        t[f"f_{b}"] = [10 ** (-0.4 * (r["mag_f444w"] - ZP)) * r["sed"][b] for r in rows]
    t.meta["UNIT"] = "10 nJy"
    t.write(out / "truth.fits", overwrite=True)
    log.info("mock cutout: %d galaxies, %d stars, %d bands, %d x %d px -> %s", n_gal, n_star, len(BANDS), size, size, out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", type=Path, default=Path(__file__).parent / "mock_data")
    ap.add_argument("--size", type=int, default=SIZE, help=f"side in px (default {SIZE})")
    args = ap.parse_args()
    main(args.out, args.size)
