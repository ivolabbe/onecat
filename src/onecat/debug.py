"""Intermediate images of a detection run, for analysis after the run (CatalogConfig.debug_products, --debug-products).

In <G>_debug/ next to G:

    g_negated.fits             G of the negated data (the image the purity threshold counts false detections on)
    g_blank_sky.fits           1 where G is blank sky (inside the data, away from the edges, below the source clip)
    <band>_snr.fits            the band's matched-filter S/N after the noise model (sky subtracted, rms rescaled)
    <band>_noise_factor.fits   the noise model's rms over the weight-map rms 1/sqrt(wht)
    <band>_sky.fits            the sky subtracted before detection (science units; absent without a sky model)

Each image is float32 (the mask uint8) with G's header; a band image takes 4 bytes per pixel of disk.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from astropy.io import fits

from onecat.bands import Bands
from onecat.detimage import EDGE, DetectionImage
from onecat.noise import background_map, blank_sky, footprint_inner, rescaled_rms
from onecat.noisecheck import smoothed_snr
from onecat.parallel import n_band_threads, thread_map

log = logging.getLogger(__name__)


def write_debug_products(bands: Bands, det: DetectionImage, out: str | Path,
                         header: fits.Header | None = None) -> list[Path]:
    """Write the intermediate images of `det` (exact filter) into `out`; returns their paths."""
    if det.kernels is None:
        raise ValueError("debug products need the exact filter's per-band kernels")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    head = fits.Header() if header is None else header.copy()

    def write(name: str, data: np.ndarray, what: str) -> Path:
        h = head.copy()
        h["ONC_DBG"] = (what[:60], "onecat debug product")
        path = out / name
        fits.PrimaryHDU(data, h).writeto(path, overwrite=True)
        return path

    paths = [write("g_negated.fits", DetectionImage.build(bands, det.bank, negate=True, like=det).g, "G of the negated data")]
    cov = np.zeros(bands.shape, bool)

    def band(i: int) -> tuple[list[Path], np.ndarray]:
        name = bands.names[i]
        sci, wht = bands.read_band(i)
        has = wht > 0
        reg = bands.region_window(i)
        nf = det.noise[i]
        rms = rescaled_rms(wht, nf, reg)
        sky = background_map(nf, reg, bands.shape, wht)
        snr = smoothed_snr(sci if sky is None else sci - sky, rms, det.kernels[i])
        with np.errstate(invalid="ignore", divide="ignore"):
            factor = np.where(has, rms * np.sqrt(np.where(has, wht, 0.0)), np.nan).astype(np.float32)
        written = [write(f"{name}_snr.fits", np.where(has, snr, np.nan).astype(np.float32), f"{name} matched-filter S/N"),
                   write(f"{name}_noise_factor.fits", factor, f"{name} rms / weight-map rms")]
        if sky is not None:
            written.append(write(f"{name}_sky.fits", np.where(has, sky, np.nan).astype(np.float32), f"{name} sky"))
        return written, has

    for written, has in thread_map(band, range(len(bands.names)), n_band_threads(bands.npix)):
        paths += written
        cov |= has
    blank = blank_sky(det.g, footprint_inner(cov, EDGE)).mask
    paths.append(write("g_blank_sky.fits", blank.astype(np.uint8), "1: G blank sky"))
    log.info("wrote %d debug products to %s (G blank sky: %.0f%% of the pixels)", len(paths), out, 100 * blank.mean())
    return paths
