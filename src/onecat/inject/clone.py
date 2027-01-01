"""Clones of real galaxies: a cutout dimmed, shrunk and brought back to the field's PSF, in one of 8 orientations.

A galaxy dimmed by a factor f is shrunk by s = f**-size_slope at fixed flux, so that clones follow a size-luminosity
relation r ~ L**size_slope (Bouwens, Broadhurst & Silk 1998), then convolved with the kernel that takes the equally
shrunk PSF to the field's PSF. The pixel operations of ABC-Kron's design T (abckron.inject.templates) and of the
injections of the ABC deblender (abc-deblend).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import fftconvolve

MATCH_REG = 1e-4        # Tikhonov term of the matching kernel, relative to max |FFT(shrunk PSF)|^2
S_MIN = 0.45            # strongest shrinking of a clone: below it the shrunk PSF is undersampled


def orient(img: np.ndarray, k: int) -> np.ndarray:
    """Orientation k (0-7) of a square cutout: k % 4 quarter turns (numpy rot90), then a left-right flip if k >= 4."""
    out = np.rot90(img, k % 4)
    return np.ascontiguousarray(out[:, ::-1] if k >= 4 else out)


def orient_offset(dx: np.ndarray, dy: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Offset of a point from the cutout center after `orient` (x to the right, y down the rows)."""
    dx, dy, k = np.asarray(dx, float), np.asarray(dy, float), np.asarray(k, int)
    for _ in range(3):                       # rot90: (dx, dy) -> (dy, -dx), applied k % 4 times
        turn = (k % 4) > _
        dx, dy = np.where(turn, dy, dx), np.where(turn, -dx, dy)
    return np.where(k >= 4, -dx, dx), dy


def shrink(img: np.ndarray, s: float, cx: float, cy: float, shape: tuple[int, int], x: float, y: float
           ) -> np.ndarray:
    """Image shrunk by s (< 1) about (cx, cy) and placed with that point at (x, y) of an array of `shape`, at fixed
    flux: Gaussian anti-alias of sigma sqrt(1/s^2 - 1) / 2 input pixels, bilinear resampling, sum restored."""
    sm = gaussian_filter(img, np.sqrt(1 / s**2 - 1) / 2) if s < 1 else img
    h = int(np.ceil(max(img.shape) * s / 2)) + 2
    x0, y0 = int(round(x)) - h, int(round(y)) - h
    ys, xs = np.mgrid[y0:y0 + 2 * h + 1, x0:x0 + 2 * h + 1]
    vals = map_coordinates(sm, [cy + (ys - y) / s, cx + (xs - x) / s], order=1, mode="constant", cval=0.0)
    out = np.zeros(shape)
    oy, ox = slice(max(y0, 0), min(y0 + 2 * h + 1, shape[0])), slice(max(x0, 0), min(x0 + 2 * h + 1, shape[1]))
    out[oy, ox] = vals[oy.start - y0:oy.stop - y0, ox.start - x0:ox.stop - x0]
    tot = out.sum()
    return out * (img.sum() / tot) if tot != 0 else out


def matching_kernel(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Kernel K with source * K = target (same shape, both centered and of unit sum); Tikhonov-regularized
    Fourier division, K normalized to unit sum."""
    src = np.fft.fft2(np.fft.ifftshift(source / source.sum()))
    tgt = np.fft.fft2(np.fft.ifftshift(target / target.sum()))
    p = np.abs(src) ** 2
    k = np.real(np.fft.fftshift(np.fft.ifft2(tgt * np.conj(src) / (p + MATCH_REG * p.max()))))
    return k / k.sum()


def shrunk_psf(psf: np.ndarray, s: float) -> np.ndarray:
    """The PSF (centered) shrunk by s about its center, unit sum: what a shrunk image of a source looks like."""
    c = (psf.shape[0] - 1) / 2
    out = shrink(psf, s, c, c, psf.shape, c, c)
    return out / out.sum()


class Cloner:
    """Clones for one PSF (odd square, centered); the matching kernels are kept per shrink factor (0.01 steps)."""

    def __init__(self, psf: np.ndarray, size_slope: float = 0.25) -> None:
        psf = np.asarray(psf, np.float64)
        if psf.ndim != 2 or psf.shape[0] != psf.shape[1] or psf.shape[0] % 2 != 1:
            raise ValueError(f"psf must be an odd square array, not {psf.shape}")
        self.psf, self.size_slope = psf / psf.sum(), size_slope
        self._kernel = lru_cache(maxsize=None)(self._make_kernel)

    def _make_kernel(self, s: float) -> np.ndarray:
        return matching_kernel(shrunk_psf(self.psf, s), self.psf)

    def clone(self, img: np.ndarray, dim: float, x: float, y: float, k: int) -> np.ndarray:
        """`img` (square cutout with its peak at the center, neighbors zeroed) dimmed by `dim` in flux, orientation k,
        at (x, y) of an array of the same shape."""
        s = round(float(np.clip(dim**-self.size_slope, S_MIN, 1.0)), 2)
        c = (img.shape[0] - 1) / 2
        out = shrink(orient(img, k), s, c, c, img.shape, x, y)
        if s < 0.98:
            out = fftconvolve(out, self._kernel(s), mode="same")
        return out / dim

    def point(self, flux: float, x: float, y: float, shape: tuple[int, int]) -> np.ndarray:
        """A point source of this flux at (x, y): the PSF, cubic interpolation."""
        c = (self.psf.shape[0] - 1) / 2
        ys, xs = np.mgrid[: shape[0], : shape[1]]
        return flux * map_coordinates(self.psf, [c + ys - y, c + xs - x], order=3, mode="constant", cval=0.0)
