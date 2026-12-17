"""The F444W PSF (STDPSF, 4x oversampled detector pixels of 62.9 mas, 4" field) on a 40 mas grid: odd stamp, centroid
at its center, unit sum. Resampled by integrating the oversampled PSF over 40 mas pixels (bilinear interpolation of its
cumulative sum), so flux is conserved. The drizzled mosaic's PSF is somewhat broader (pixel convolution); not modelled."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

STDPSF = Path("/Users/ivo/Astro/PROJECTS/MOPHONGO/mophongo/mophongo/data/PSF/STDPSF_NRCA5_F444W_FOV4_GRID1_OS4.fits")
OS_SCALE = 0.0629 / 4          # arcsec per oversampled pixel
SCALE = 0.04


def psf40(half: int = 45, path: Path = STDPSF) -> np.ndarray:
    """(2 half + 1)^2 stamp at 40 mas, unit sum, centroid at the center."""
    d = np.asarray(fits.getdata(path), np.float64)
    d = d[0] if d.ndim == 3 else d
    d = np.clip(d, 0, None)
    cy, cx = ndimage.center_of_mass(d)
    n = d.shape[0]
    # cumulative sum on pixel edges, in arcsec relative to the centroid
    cum = np.zeros((n + 1, n + 1))
    cum[1:, 1:] = d.cumsum(0).cumsum(1)
    edges_y = (np.arange(n + 1) - 0.5 - cy) * OS_SCALE
    edges_x = (np.arange(n + 1) - 0.5 - cx) * OS_SCALE
    f = RegularGridInterpolator((edges_y, edges_x), cum, bounds_error=False, fill_value=None)
    e = (np.arange(-half, half + 2) - 0.5) * SCALE
    ey, ex = np.meshgrid(e, e, indexing="ij")
    c = f(np.stack([ey.clip(edges_y[0], edges_y[-1]), ex.clip(edges_x[0], edges_x[-1])], -1))
    out = c[1:, 1:] - c[:-1, 1:] - c[1:, :-1] + c[:-1, :-1]
    out = np.clip(out, 0, None)
    return out / out.sum()


def fwhm(p: np.ndarray) -> float:
    """FWHM (px) from the area above half the peak."""
    return float(2 * np.sqrt((p >= p.max() / 2).sum() / np.pi))


if __name__ == "__main__":
    p = psf40()
    r = np.hypot(*np.mgrid[:p.shape[0], :p.shape[1]] - p.shape[0] // 2)
    print(p.shape, f"FWHM {fwhm(p):.2f} px ({fwhm(p) * SCALE:.3f} arcsec)",
          "EE r<2,4,8,16,30 px:", [round(float(p[r <= x].sum()), 3) for x in (2, 4, 8, 16, 30)],
          "centroid", ndimage.center_of_mass(p))
