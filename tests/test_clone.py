"""onecat.inject.clone: flux, placement and orientation of clones."""
from __future__ import annotations

import numpy as np
import pytest

from onecat.inject.clone import Cloner, orient, orient_offset, shrink, shrunk_psf


def gauss(n: int, sigma: float, x: float, y: float) -> np.ndarray:
    ys, xs = np.mgrid[:n, :n]
    g = np.exp(-0.5 * ((xs - x) ** 2 + (ys - y) ** 2) / sigma**2)
    return g / g.sum()


def centroid(a: np.ndarray) -> tuple[float, float]:
    ys, xs = np.mgrid[: a.shape[0], : a.shape[1]]
    return float((a * xs).sum() / a.sum()), float((a * ys).sum() / a.sum())


def test_shrink_keeps_flux_and_places_the_center() -> None:
    img = gauss(41, 4.0, 20, 20) * 7
    out = shrink(img, 0.6, 20, 20, (50, 60), 31.3, 22.7)
    assert out.shape == (50, 60)
    assert out.sum() == pytest.approx(7)
    assert centroid(out) == pytest.approx((31.3, 22.7), abs=0.02)


@pytest.mark.parametrize("k", range(8))
def test_orient_offset_follows_orient(k: int) -> None:
    img = np.zeros((21, 21))
    img[7, 14] = 1.0                                              # dx 4, dy -3 from the center
    y, x = np.argwhere(orient(img, k))[0]
    dx, dy = orient_offset(np.array(4.0), np.array(-3.0), np.array(k))
    assert (x - 10, y - 10) == (dx, dy)


def test_clone_is_dimmed_and_keeps_the_psf() -> None:
    psf = gauss(31, 2.0, 15, 15)
    cloner = Cloner(psf)
    out = cloner.clone(psf * 100, 4.0, 15.0, 15.0, 0)            # a point source: shrinking must not sharpen it
    assert out.sum() == pytest.approx(25, rel=1e-3)
    assert out.max() / out.sum() == pytest.approx(psf.max(), rel=0.05)
    assert shrunk_psf(psf, 0.7).sum() == pytest.approx(1)
