"""The total-magnitude image: an inverse-variance flux stack of the bands, with its error, for ABC-Kron.

All bands share one PSF, so the flux stack F (onecat.stack) with weights t_b is a total-magnitude image of a source with
f_nu proportional to t_b. The default is the MINERVA compromise: every band whose lower edge lies redward of 1 micron
(all NIRCam medium and broad bands from 1 to 5 micron), flat f_nu. ABC-Kron reads it as its Kron image ([images] kron,
kron_err) and, as a linear S/N image F / err, as its detection image (detect_sci, detect_err).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from onecat.bands import BAND_EDGES, Bands
from onecat.detimage import DetectionImage, strips
from onecat.significance import gaussian_kernel
from onecat.stack import weighted_sums


def nircam_1_5um_weights(bands: list[str], micron: float = 1.0) -> np.ndarray:
    """1 for every band whose lower edge lies redward of `micron`, else 0."""
    return np.array([1.0 if BAND_EDGES[b][0] >= micron else 0.0 for b in bands])


def total_image(bands: Bands, det: DetectionImage, weights: np.ndarray | None = None,
                strip_rows: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """(F, error of F) for the band weights (default nircam_1_5um_weights), with the detection image's noise
    factors; float32, NaN without data."""
    w = nircam_1_5um_weights(det.bands) if weights is None else np.asarray(weights, float)
    flux = np.full(bands.shape, np.nan, np.float32)
    err = np.full(bands.shape, np.nan, np.float32)
    for out, inner, scis, rmss in strips(bands, det.noise, strip_rows, gaussian_kernel(det.kernel_fwhm), 1.0,
                                           subtract_sky=False):                  # photometry: science as it is
        num, den = weighted_sums([s[inner] for s in scis], [r[inner] for r in rmss], w)
        good = den > 0
        flux[out] = np.where(good, num / np.where(good, den, 1.0), np.nan)
        err[out] = np.where(good, 1.0 / np.sqrt(np.where(good, den, 1.0)), np.nan)
    return flux, err


def write_total_image(bands: Bands, det: DetectionImage, path: str | Path, weights: np.ndarray | None = None,
                      header: fits.Header | None = None) -> tuple[Path, Path]:
    """Write F at `path` and its error at <name>_err.fits; returns both paths."""
    w = nircam_1_5um_weights(det.bands) if weights is None else np.asarray(weights, float)
    flux, err = total_image(bands, det, w)
    head = fits.Header() if header is None else header.copy()
    head["TOTBANDS"] = (",".join(b for b, x in zip(det.bands, w) if x > 0), "bands in the flux stack")
    path = Path(path)
    epath = path.with_name(path.name.replace(".fits", "_err.fits"))
    fits.PrimaryHDU(flux, head).writeto(path, overwrite=True)
    fits.PrimaryHDU(err, head).writeto(epath, overwrite=True)
    return path, epath
