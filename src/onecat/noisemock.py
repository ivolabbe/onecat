"""A mock of a drizzled noise image with known truth, for testing noise estimators, masks and clipping.

The mock has three layers of native pixels (float32), each in units of the native pixel noise:

- noise: white Gaussian noise correlated by a Gaussian of `corr_sigma` px, which mimics drizzle. The default 0.57 px
  gives a pixel noise of 0.55 x the large-scale noise and kappa = 1.8, as on UDS LW at 40 mas (F356W, F444W).
- sources: Gaussian blobs, widths uniform in `source_sigma` px, peak amplitudes from dN/dA ~ A^-2 in `source_amp`
  (faint sources dominate; most stay below any detection threshold).
- bad: single bad negative pixels on `bad_fraction` of the pixels, depths log-uniform in `bad_depth`.

`smoothed` filters with the detection kernel and divides by the noise of the smoothed noise layer alone, so the true
width of the smoothed noise is 1 and its true center 0. A good estimator recovers these whatever sources and bad pixels
are added.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SOURCE_DENSITY = 14000 / 2048**2  # sources per px^2: smoothed sources above 1 sigma on 11% of the pixels


def source_field(shape: tuple[int, int], density: float, sigma: tuple[float, float], amp: tuple[float, float],
                 rng: np.random.Generator) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Gaussian blobs at random positions: widths uniform in `sigma` (px), peak amplitudes from dN/dA ~ A^-2 in `amp`.

    Returns:
        (image (float32), {"x", "y", "amp", "sigma"} of every blob, x and y zero-based px).
    """
    ny, nx = shape
    half = 15
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    image = np.zeros(shape, np.float32)
    a0, a1 = amp
    n_src = round(density * ny * nx)
    cat = {k: np.zeros(n_src) for k in ("x", "y", "amp", "sigma")}
    for i in range(n_src):
        s = rng.uniform(*sigma)
        a = a0 / (1 - rng.uniform() * (1 - a0 / a1))
        y, x = rng.integers(half + 1, np.array([ny, nx]) - half - 1)          # one draw of two, as before
        image[y - half:y + half + 1, x - half:x + half + 1] += a * np.exp(-(xx**2 + yy**2) / (2 * s * s))
        cat["x"][i], cat["y"][i], cat["amp"][i], cat["sigma"][i] = x, y, a, s
    return image, cat


@dataclass
class NoiseMock:
    """The layers of the mock and what is needed to smooth them.

    Attributes:
        noise: Correlated noise, native pixels, unit standard deviation.
        sources: Source signal, native pixels.
        bad: Bad-pixel signal (zero or negative), native pixels.
        kernel: Detection kernel (unit sum).
        inner: Pixels farther than the edge from the border, where statistics are measured.
        norm: Standard deviation of kernel * noise on `inner`.
    """

    noise: np.ndarray
    sources: np.ndarray
    bad: np.ndarray
    kernel: np.ndarray
    inner: np.ndarray
    norm: float

    def native(self, sources: bool = True, bad: bool = True) -> np.ndarray:
        """Noise plus the chosen layers, native pixels."""
        out = self.noise.copy()
        if sources:
            out += self.sources
        if bad:
            out += self.bad
        return out

    def smoothed(self, image: np.ndarray) -> np.ndarray:
        """kernel * image / norm: unit width for the noise layer alone."""
        from scipy.signal import fftconvolve

        return (fftconvolve(image, self.kernel, mode="same") / self.norm).astype(np.float32)

    @property
    def kappa(self) -> float:
        """Smoothed noise over the white-noise prediction from the native pixel noise."""
        return float(self.norm / (self.noise[self.inner].std() * np.sqrt((self.kernel.astype(float) ** 2).sum())))


def make_noise_mock(n: int = 2048, corr_sigma: float = 0.57, kernel_fwhm: float = 4.0,
                    source_density: float = SOURCE_DENSITY, source_sigma: tuple[float, float] = (0.5, 3.5),
                    source_amp: tuple[float, float] = (0.3, 200.0), bad_fraction: float = 0.003,
                    bad_depth: tuple[float, float] = (5.0, 100.0), edge: int = 20, seed: int = 1) -> NoiseMock:
    """Make a noise mock of n x n px.

    Args:
        n: Size in px.
        corr_sigma: Sigma (px) of the Gaussian that correlates the native noise.
        kernel_fwhm: FWHM (px) of the Gaussian detection kernel.
        source_density: Sources per px^2.
        source_sigma: Range of the source widths (px).
        source_amp: Range of the source peak amplitudes (native noise units), dN/dA ~ A^-2.
        bad_fraction: Fraction of the pixels that are bad.
        bad_depth: Range of the bad-pixel depths (native noise units), log-uniform.
        edge: Border (px) left out of `inner`.
        seed: Random seed; noise, sources and bad pixels use independent streams of it.

    Returns:
        The mock.
    """
    from scipy import ndimage
    from scipy.signal import fftconvolve

    from onecat.significance import gaussian_kernel

    rng_noise, rng_src, rng_bad = (np.random.default_rng([seed, i]) for i in range(3))
    noise = ndimage.gaussian_filter(rng_noise.normal(size=(n, n)).astype(np.float32), corr_sigma)
    noise /= noise.std()

    sources, _ = source_field((n, n), source_density, source_sigma, source_amp, rng_src)

    bad = np.zeros((n, n), np.float32)
    n_bad = round(bad_fraction * n * n)
    idx = rng_bad.choice(n * n, size=n_bad, replace=False)
    bad.flat[idx] = -np.exp(rng_bad.uniform(np.log(bad_depth[0]), np.log(bad_depth[1]), n_bad))

    kernel = gaussian_kernel(kernel_fwhm).astype(np.float32)
    inner = np.zeros((n, n), bool)
    inner[edge:n - edge, edge:n - edge] = True
    norm = float(fftconvolve(noise, kernel, mode="same")[inner].std())
    return NoiseMock(noise=noise, sources=sources, bad=bad, kernel=kernel, inner=inner, norm=norm)


# ---------------------------------------------------------------------------------------------------------------------
# A survey mock learned from data: the noise of every band as in a real section, with sources of known position.
# ---------------------------------------------------------------------------------------------------------------------
def kappa_of_corr(corr_sigma: float, kernel: np.ndarray) -> float:
    """Kernel-scale noise over the white-noise prediction from the pixel noise, for white noise correlated by a
    Gaussian of corr_sigma px: sqrt(sum (K * h)^2 / (sum h^2 sum K^2)), h the correlating filter (exact, no draws)."""
    from scipy import ndimage
    from scipy.signal import fftconvolve

    if corr_sigma <= 0:
        return 1.0
    half = int(np.ceil(5 * corr_sigma)) + kernel.shape[0]
    delta = np.zeros((2 * half + 1, 2 * half + 1))
    delta[half, half] = 1.0
    h = ndimage.gaussian_filter(delta, corr_sigma)
    kh = fftconvolve(h, kernel, mode="full")
    return float(np.sqrt(np.sum(kh**2) / (np.sum(h**2) * np.sum(np.asarray(kernel, float) ** 2))))


def corr_sigma_for_kappa(kappa: float, kernel: np.ndarray) -> float:
    """The corr_sigma (px) whose kappa_of_corr is kappa (bisection; 0 for kappa <= 1)."""
    if kappa <= 1.0:
        return 0.0
    lo, hi = 0.0, 5.0
    if kappa_of_corr(hi, kernel) < kappa:
        raise ValueError(f"kappa {kappa:.3f} needs a correlation wider than {hi} px")
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if kappa_of_corr(mid, kernel) < kappa else (lo, mid)
    return 0.5 * (lo + hi)


@dataclass
class BandNoiseModel:
    """The noise of one band as measured on data (learn_band_noise): the recipe of a mock band.

    Attributes:
        name: Band name.
        wht: Weight map of the data (0 without data).
        regions: Exposure region map (-1 outside every region).
        pixel_factors: (R,) native pixel noise over 1 / sqrt(wht) in each region.
        kernel_factors: (R,) noise of the kernel's matched-filter S/N over 1 / sqrt(wht) in each region.
        sky: (R,) sky of each region in science units (RegionNoise.sky at the kernel scale).
        corr_sigma: Sigma (px) of the Gaussian that correlates white noise to the median kernel_factors /
            pixel_factors of the band (corr_sigma_for_kappa); not used with drizzle.
        bad_fraction: Fraction of the pixels with data that are bad (onecat.noise.bad_pixel_cut).
        drizzle: (scale ratio, pixfrac): the noise is drizzle-correlated (onecat.layout.drizzle_acf) instead.
        extra: (R,) with drizzle: fraction of the variance in each region that is correlated at the PSF scale.
        psf_sigma: Sigma (px) of that extra correlation.
        texp: Exposure-time map (s) of a layout band (onecat.layout); None for a band learned from data.
    """

    name: str
    wht: np.ndarray
    regions: np.ndarray
    pixel_factors: np.ndarray
    kernel_factors: np.ndarray
    sky: np.ndarray
    corr_sigma: float
    bad_fraction: float
    drizzle: tuple[float, float] | None = None
    extra: np.ndarray | None = None
    psf_sigma: float = 0.0
    texp: np.ndarray | None = None

    @property
    def kappa(self) -> float:
        return float(np.median(self.kernel_factors / self.pixel_factors))


def learn_band_noise(name: str, sci: np.ndarray, wht: np.ndarray, regions: np.ndarray, kernel: np.ndarray,
                     min_pixels: int = 40000, edge: int = 20) -> BandNoiseModel:
    """The noise of a band of real data, per exposure region: pixel and kernel-scale factors and sky on its blank sky
    (onecat.noise.blank_sky of its matched-filter S/N), the pixel correlation and the bad-pixel fraction.

    Args:
        name: Band name.
        sci, wht: Science and weight images.
        regions: Exposure region map.
        kernel: Detection kernel (unit sum).
        min_pixels: Blank pixels a region needs for its own values (fewer: those of its nearest measured region).
        edge: Border (px) of the data that is not measured.
    """
    from onecat.noise import bad_pixel_cut, blank_sky, footprint_inner, matched_snr, region_noise_factors

    cov = (wht > 0) & np.isfinite(wht) & np.isfinite(sci)
    bad = cov & (np.where(cov, sci, 0) * np.sqrt(np.where(cov, wht, 0)) < bad_pixel_cut(sci, wht))
    w = np.where(bad, 0, wht).astype(np.float32)
    bs = blank_sky(matched_snr(sci, w, kernel), footprint_inner(w > 0, edge))
    kw = {"mask": ~bs.mask, "min_pixels": min_pixels, "edge": edge}
    pix = region_noise_factors(sci, w, regions, kernel=None, **kw)
    ker = region_noise_factors(sci, w, regions, kernel=kernel, **kw)
    model = BandNoiseModel(name=name, wht=np.where(cov, wht, 0).astype(np.float32), regions=np.asarray(regions),
                           pixel_factors=pix.factors, kernel_factors=ker.factors, sky=ker.sky(), corr_sigma=0.0,
                           bad_fraction=float(bad.sum() / max(1, cov.sum())))
    model.corr_sigma = corr_sigma_for_kappa(model.kappa, kernel)
    return model


@dataclass
class SurveyMock:
    """Mock bands with the noise of real ones (survey_mock) and sources of known position.

    Attributes:
        names: Band names.
        scis: {band: noise + sources + bad pixels, with the zero of a background-subtracted mosaic, plus the data's sky
            per exposure region}.
        sources: The noiseless source image (science units; the same in every band).
        whts, regions: {band: weight map, exposure region map} of the data each band was learned from.
        texp: {band: exposure-time map} of the layout bands (empty for bands learned from data).
        truth: {"x", "y", "amp", "sigma"} of the sources (amp: peak in science units, the same in every band).
        zero: {band: the blank-sky median subtracted to set the zero (science units)}.
        models: The noise model of each band.
    """

    names: list[str]
    scis: dict[str, np.ndarray]
    sources: np.ndarray
    whts: dict[str, np.ndarray]
    regions: dict[str, np.ndarray]
    truth: dict[str, np.ndarray]
    zero: dict[str, float]
    models: list[BandNoiseModel]
    texp: dict[str, np.ndarray] | None = None

    def bands(self):
        """The mock as onecat Bands, with region maps (bad pixels still in; Bands.remove_bad_pixels)."""
        from onecat.bands import Bands

        return Bands.from_arrays(self.scis, whts=self.whts, regions=self.regions, texp=self.texp or None)

    def snr_map(self, kernel: np.ndarray) -> np.ndarray:
        """Noiseless S/N of the sources over the bands, sqrt(sum_b z_b^2): z_b the matched-filter S/N of the source
        image for the band's true kernel-scale noise (kernel_factors per exposure region); float32."""
        from onecat.noise import matched_snr

        total = np.zeros(self.sources.shape, np.float64)
        for name, m in zip(self.names, self.models, strict=True):
            f = np.where(m.regions >= 0, m.kernel_factors[np.clip(m.regions, 0, len(m.kernel_factors) - 1)],
                         np.median(m.kernel_factors))
            total += (matched_snr(self.sources, self.whts[name], kernel) / f) ** 2
        return np.sqrt(total).astype(np.float32)

    def source_snr(self, kernel: np.ndarray, snr_map: np.ndarray | None = None) -> np.ndarray:
        """(N,) snr_map at the pixel of every source."""
        s = self.snr_map(kernel) if snr_map is None else snr_map
        return s[self.truth["y"].astype(int), self.truth["x"].astype(int)]


def _layout_noise(m: BandNoiseModel, shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Unit-variance noise with drizzle correlation, plus in each region the fraction m.extra of the variance
    correlated by a Gaussian of m.psf_sigma (onecat.layout)."""
    from onecat.layout import acf_filter, correlated_field, drizzle_acf

    z = correlated_field(rng, shape, acf_filter(drizzle_acf(*m.drizzle)))
    if m.extra is None or not np.any(m.extra > 0) or m.psf_sigma <= 0:
        return z
    half = int(np.ceil(4 * m.psf_sigma))
    x = np.arange(-half, half + 1)
    g = np.exp(-(x[:, None] ** 2 + x[None, :] ** 2) / (2 * m.psf_sigma**2))
    e = np.where(m.regions >= 0, m.extra[np.clip(m.regions, 0, len(m.extra) - 1)], np.median(m.extra))
    return (np.sqrt(1 - e) * z + np.sqrt(e) * correlated_field(rng, shape, g)).astype(np.float32)


def survey_mock(models: list[BandNoiseModel], kernel: np.ndarray, names: list[str] | None = None, sky: bool = True,
                seed: int = 1, source_density: float = SOURCE_DENSITY, source_sigma: tuple[float, float] = (0.5, 3.5),
                source_amp: tuple[float, float] = (0.3, 200.0), bad_depth: tuple[float, float] = (5.0, 100.0),
                edge: int = 20) -> SurveyMock:
    """Mock bands with the noise of real ones.

    Per band: in every exposure region the noise of the data (pixel factor times 1 / sqrt(wht), white noise
    correlated by a Gaussian of the band's corr_sigma), one set of sources (flat f_nu: the same science-unit peak in
    every band), and bad pixels at the band's fraction. The faint sources raise the blank sky; a mosaic's background
    subtraction takes that out, so the blank-sky median at the kernel scale (noise.blank_sky of the matched-filter
    S/N, matched_flux) is subtracted, and then the sky the data show in each region (BandNoiseModel.sky) is added.

    Args:
        models: Noise models of the bands (learn_band_noise); with more names than models they repeat.
        kernel: Detection kernel (unit sum) of the blank-sky zero.
        names: Band names of the mock (default the models' names).
        sky: Add the data's sky per region; False: blank-sky median 0 everywhere.
        seed: Random seed: every band draws its own noise and bad pixels from it.
        source_density, source_sigma: Sources per px^2 and their width range (px).
        source_amp: Peak amplitudes, in units of the median pixel noise over the bands, dN/dA ~ A^-2.
        bad_depth: Bad-pixel depths in units of the local pixel noise, log-uniform.
        edge: Border (px) left out of the blank sky.
    """
    from scipy import ndimage

    from onecat.noise import blank_sky, footprint_inner, matched_flux, matched_snr

    names = [m.name for m in models] if names is None else list(names)
    ref = []
    for m in models:
        has = m.wht > 0
        ref.append(np.median(m.pixel_factors[np.clip(m.regions[has], 0, None)] / np.sqrt(m.wht[has])))
    ref = float(np.median(ref))
    shape = models[0].wht.shape
    src, truth = source_field(shape, source_density, source_sigma, source_amp, np.random.default_rng([seed, 0]))
    src *= ref
    truth["amp"] = truth["amp"] * ref
    scis, whts, regions, zero, used, texps = {}, {}, {}, {}, [], {}
    for i, name in enumerate(names):
        m = models[i % len(models)]
        rng = np.random.default_rng([seed, 1, i])
        has = m.wht > 0
        inside = m.regions >= 0
        reg = np.clip(m.regions, 0, len(m.pixel_factors) - 1)
        factor = np.where(inside, m.pixel_factors[reg], np.median(m.pixel_factors))
        sigma = np.where(has, factor / np.sqrt(np.where(has, m.wht, 1.0)), 0.0).astype(np.float32)
        if m.drizzle is not None:
            z = _layout_noise(m, shape, rng)
        else:
            z = rng.normal(size=shape).astype(np.float32)
            if m.corr_sigma > 0:
                z = ndimage.gaussian_filter(z, m.corr_sigma)
                z /= z.std()
        img = z * sigma + src
        n_bad = round(m.bad_fraction * has.sum())
        idx = rng.choice(np.flatnonzero(has), size=n_bad, replace=False)
        img.flat[idx] -= sigma.flat[idx] * np.exp(rng.uniform(np.log(bad_depth[0]), np.log(bad_depth[1]), n_bad))
        img = np.where(has, img, 0.0).astype(np.float32)
        good = has.copy()
        good.flat[idx] = False
        w = np.where(good, m.wht, 0.0).astype(np.float32)
        bs = blank_sky(matched_snr(img, w, kernel), footprint_inner(w > 0, edge))
        zero[name] = float(np.median(matched_flux(img, w, kernel)[bs.mask]))
        img -= zero[name]
        if sky:
            img += np.where(inside, m.sky[reg], 0.0).astype(np.float32)
        scis[name] = np.where(has, img, 0.0).astype(np.float32)
        whts[name], regions[name] = m.wht, m.regions
        if m.texp is not None:
            texps[name] = m.texp
        used.append(m)
    return SurveyMock(names=names, scis=scis, sources=src, whts=whts, regions=regions, truth=truth, zero=zero,
                      models=used, texp=texps)
