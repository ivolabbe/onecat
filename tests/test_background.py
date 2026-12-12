"""Background as a superposition of maps on a region map: steps at footprint edges are recovered where a low-order
polynomial fails, sources do not bias the fit, and the two designs agree where both apply."""
from __future__ import annotations

import numpy as np
import pytest

from onecat.background import exposure_design, fit_background, footprint_regions, region_design, subtract_background


def mosaic(seed: int = 0, n: int = 240, n_exp: int = 9):
    """Overlapping rectangular exposures with one pedestal each; the mosaic holds their weighted mean."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    foot, t = [], rng.uniform(0.5, 2.0, n_exp)                    # exposure times
    for _ in range(n_exp):
        x0, y0 = rng.integers(-40, n - 80, 2)
        foot.append((xx >= x0) & (xx < x0 + 120) & (yy >= y0) & (yy < y0 + 120))
    foot = np.array(foot)
    ped = rng.normal(0, 1.0, n_exp)
    wsum = (foot * t[:, None, None]).sum(0)
    truth = np.where(wsum > 0, (foot * (t * ped)[:, None, None]).sum(0) / np.where(wsum > 0, wsum, 1), 0.0)
    return foot, t, truth, wsum


def test_footprint_regions_name_the_exposure_sets():
    foot, _, _, wsum = mosaic()
    regions, members = footprint_regions(foot)
    assert ((regions >= 0) == (wsum > 0)).all()
    for r in (0, len(members) // 2, len(members) - 1):            # every pixel of a region has exactly its members
        m = regions == r
        assert all(foot[e][m].all() for e in members[r])
        assert not any(foot[e][m].any() for e in range(len(foot)) if e not in members[r])
    assert len({tuple(m) for m in members}) == len(members)       # no two regions with the same exposure set


def test_noise_free_steps_are_recovered_exactly():
    foot, t, truth, wsum = mosaic()
    regions, members = footprint_regions(foot)
    fit = fit_background(truth, exposure_design(regions, members, t), clip=0)
    assert np.abs(fit.model - truth)[wsum > 0].max() < 1e-5
    fit_r = fit_background(truth, region_design(regions), clip=0)
    assert np.abs(fit_r.model - truth)[wsum > 0].max() < 1e-5
    yy, xx = (v / truth.shape[0] - 0.5 for v in np.mgrid[:truth.shape[0], :truth.shape[1]])
    basis = np.array([np.ones_like(xx), xx, yy, xx * yy, xx ** 2, yy ** 2])[:, wsum > 0].T
    poly = basis @ np.linalg.lstsq(basis, truth[wsum > 0], rcond=None)[0]
    assert np.std(poly - truth[wsum > 0]) > 0.2                   # a quadratic surface misses the steps


def test_sources_do_not_bias_the_fit():
    foot, t, truth, wsum = mosaic(seed=3)
    rng = np.random.default_rng(1)
    sigma = 0.5
    image = truth + rng.normal(0, sigma, truth.shape)
    yy, xx = np.mgrid[:truth.shape[0], :truth.shape[1]]
    detected = np.zeros(truth.shape, bool)
    for k in range(60):                                           # bright sources: masked; faint ones: left to the clipping
        x, y = rng.integers(0, truth.shape[0], 2)
        r2 = (xx - x) ** 2 + (yy - y) ** 2
        image += (30.0 if k < 30 else 3.0) * np.exp(-r2 / (2 * 2.0 ** 2))
        if k < 30:
            detected |= r2 < 10 ** 2
    regions, members = footprint_regions(foot)
    design = exposure_design(regions, members, t)
    wht = np.where(wsum > 0, 1 / sigma ** 2, 0.0)
    fit = fit_background(image, design, weight=wht, mask=detected, clip=3.0)       # the mask misses the faint sources
    err = (fit.model - truth)[wsum > 0]
    assert abs(np.median(err)) < 0.01 and np.std(err) < 0.03      # noise 0.5 per pixel; steps of order 1
    assert fit.sigma == pytest.approx(1.0, abs=0.05)              # residuals at the noise of the weight map
    unmasked = fit_background(image, design, weight=wht, clip=0)
    assert np.median((unmasked.model - truth)[wsum > 0]) > 3 * abs(np.median(err))     # without mask and clipping: biased up
    sub, _ = subtract_background(image, design, weight=wht, mask=detected, clip=3.0)
    blank = (wsum > 0) & ~detected
    assert abs(np.median(sub[blank])) < 0.02


def test_dense_map_is_fitted_with_the_region_maps():
    foot, t, truth, wsum = mosaic(seed=5)
    xx = np.mgrid[:truth.shape[0], :truth.shape[1]][1]
    gradient = (xx / truth.shape[1] - 0.5) * (wsum > 0)           # e.g. a scattered-light template
    regions, members = footprint_regions(foot)
    fit = fit_background(truth + 0.7 * gradient, exposure_design(regions, members, t), dense_maps=[gradient], clip=0)
    assert fit.coeffs[-1] == pytest.approx(0.7, abs=1e-4)
    assert np.abs(fit.model - truth - 0.7 * gradient)[wsum > 0].max() < 1e-4


def test_pixels_without_region_stay_out():
    foot, t, truth, wsum = mosaic()
    regions, members = footprint_regions(foot)
    image = np.where(wsum > 0, truth, 99.0)                       # garbage outside the coverage
    fit = fit_background(image, exposure_design(regions, members, t), clip=0)
    assert (fit.model[wsum == 0] == 0).all()
    assert np.abs(fit.model - truth)[wsum > 0].max() < 1e-5


def test_prior_keeps_unconstrained_pedestals_at_the_mean():
    """Two exposures that always occur together except in a sliver of 6 pixels: without a prior the sliver's noise
    sets their difference; with a prior on the scatter of the pedestals the difference stays near zero."""
    rng = np.random.default_rng(2)
    n = 200
    a = np.ones((n, n), bool)
    b = np.ones((n, n), bool)
    b[0, :6] = False                                             # exposure b misses 6 pixels
    regions, members = footprint_regions([a, b])
    design = exposure_design(regions, members)
    image = 1.0 + rng.normal(0, 1.0, (n, n))                     # flat background of 1, unit noise
    image[0, :6] = 4.0                                           # the sliver is 3 sigma high by chance
    free = fit_background(image, design, clip=0)
    prior = fit_background(image, design, clip=0, prior_sigma=0.05)
    assert abs(free.coeffs[0] - free.coeffs[1]) > 3              # the sliver sets a large difference
    assert abs(prior.coeffs[0] - prior.coeffs[1]) < 0.1
    assert prior.model[5, 5] == pytest.approx(1.0, abs=0.02)     # the common level is not shrunk
