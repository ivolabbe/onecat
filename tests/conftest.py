"""Mock bands for the tests: white noise of a given rms per band, plus Gaussian sources (one PSF)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from onecat import Bands

BANDS = ("f606w", "f814w", "f090w", "f115w", "f150w", "f200w", "f277w", "f335m", "f356w", "f410m", "f444w")
PSF_SIGMA = 1.7     # px; FWHM 4.0 px, about the F444W PSF on a 0.04" grid


def gaussian_source(shape: tuple[int, int], x: float, y: float, sigma: float = PSF_SIGMA) -> np.ndarray:
    """Unit-total circular Gaussian centered at (x, y) (zero-based pixel centers)."""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    img = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
    return img / (2 * np.pi * sigma**2)


def mock_bands(rng: np.random.Generator, shape: tuple[int, int] = (300, 300), bands: Sequence[str] = BANDS,
               rms: Sequence[float] | None = None,
               sources: Sequence[tuple[float, float, Sequence[float]]] = ()) -> tuple[Bands, list[np.ndarray]]:
    """Bands with white noise (rms per band, default 1) and sources (x, y, total flux per band); returns the bands and
    the noise-free signal per band."""
    rms = [1.0] * len(bands) if rms is None else list(rms)
    signal = [np.zeros(shape, np.float32) for _ in bands]
    for x, y, fluxes in sources:
        prof = gaussian_source(shape, x, y)
        for i, f in enumerate(fluxes):
            signal[i] += (f * prof).astype(np.float32)
    scis = {b: (signal[i] + rng.normal(0, rms[i], shape)).astype(np.float32) for i, b in enumerate(bands)}
    whts = {b: np.full(shape, 1.0 / rms[i] ** 2, np.float32) for i, b in enumerate(bands)}
    return Bands.from_arrays(scis, whts=whts), signal
