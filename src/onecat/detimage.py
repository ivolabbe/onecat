"""The max-matched detection image: G, the winning template and the flag map, built in strips.

Noise comes from the weight maps (rms = 1/sqrt(wht)), never from the data: each D_k then has unit variance, so
sigma_k = ||K||_2 for every template, and K_eff follows from the template correlations at the weight maps' inverse
variances, sampled on a fixed global grid of pixels. (Noise measured on the data counts faint sources below the limit as
noise, and more so for broad templates; on MINERVA-UDS that cost max-matched 0.37 mag on continuum sources.) The build
then makes S_k for every template in strips of rows S_k for every template in strips of rows (each read with a margin of the kernel half-width, so the
smoothing is exact), and keeps S_max, the winning template and the flag bits (bit k where S_k >= the single-template
threshold).

A negated build (negate=True) or a build on injected or simulated images (like=<data image>) reuses the
sigma_k, K_eff and thresholds of the data image: the same detection experiment with other science pixels.

With DetectConfig(filter="exact") the image is built from per-band matched-filter maps instead (onecat.matched): every
band correlated with its own kernel (kernels=, default the one Gaussian), weighted by its inverse variance, then
combined per template (union, weighted union or Bayesian mixture; DetectConfig.combine), and G is the statistic's
significance on Gaussian noise (DetectConfig.null). The same strips, flag map and like= rules apply; the flag map
holds bit k where template k's own term reaches the threshold on the statistic, and smax holds the S/N of the winning
template (det_snr in the catalog).
"""
from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from onecat.bands import Bands
from onecat.config import DetectConfig
from onecat.logs import check, check_range, step
from onecat.matched import (
    NullTable,
    band_maps,
    correlate,
    effective_templates_vectors,
    flux_scales,
    gaussian_kernels,
    null_table,
    statistic,
    template_snr,
)
from onecat.noise import (
    ACF_SIZE,
    BlankSky,
    NoiseFactors,
    RegionNoise,
    aperpy_factors,
    background_corrected,
    blank_sky,
    central,
    correlation_factor,
    footprint_inner,
    matched_snr,
    pixel_autocorrelation,
    region_noise_factors,
    rescaled_rms,
    weight_classes,
)
from onecat.parallel import n_band_threads, thread_map, threads_for
from onecat.significance import (
    effective_templates_weights,
    flag_threshold,
    gaussian_kernel,
    gaussianize,
    kernel_norm,
    smooth,
)
from onecat.stack import matched_stack
from onecat.templates import Template, log_priors

log = logging.getLogger(__name__)

EDGE = 20            # px: noise "regions" measures no pixel nearer the edge of the data
G_CENTER_LIMIT = 0.02  # sigma: |median of G on blank sky| above this warns (noise "regions")


@dataclass
class DetectionImage:
    """A max-matched detection image and everything needed to repeat the experiment.

    Attributes:
        g: unit-normal significance of S_max (float32; 0 without data).
        kmax: index of the winning template (int16; -1 without data).
        bits: flag map, bit k where S_k >= thresh_flag (int32 for up to 32 templates, int64 up to 64).
        bank: the templates, in the order of the indices and bits.
        bands: band names, in the order of the template weights.
        noise: noise factors per band.
        sigmas: smoothed noise of each template (units of D_k).
        k_eff: effective number of independent templates.
        thresh_sigma: catalog threshold on g.
        thresh_flag: single-template threshold on S_k (exact filter: the threshold on the statistic, which template k
            alone reaches where its term does).
        kernel_fwhm: FWHM (px) of the smoothing kernel (exact filter: of the default Gaussian kernels).
        filter: "stack" or "exact" (DetectConfig.filter).
        combine: union, weighted or bayes (exact filter).
        kernels: per-band kernels of the exact filter.
        corr: band correlation matrix of the exact filter (None: independent bands).
        null: G as a function of the statistic (exact filter with null "mc"; None: K_eff).
        flux_scale: F0_k of the Bayesian flux prior (bayes).
        smax: S/N of the winning template (exact filter; float32, -inf without data).
        null_union: the union's G table (exact filter, "mc" null; `null` itself for the union). The flag bits are
            set at its threshold on the S/N, so that a bit means the same under every combination.
    """

    g: np.ndarray
    kmax: np.ndarray
    bits: np.ndarray
    bank: list[Template]
    bands: list[str]
    noise: list[NoiseFactors]
    sigmas: np.ndarray
    k_eff: float
    thresh_sigma: float
    thresh_flag: float
    kernel_fwhm: float
    filter: str = "stack"
    combine: str = "union"
    kernels: list[np.ndarray] | None = None
    corr: np.ndarray | None = None
    null: NullTable | None = None
    flux_scale: np.ndarray | None = None
    smax: np.ndarray | None = None
    null_union: NullTable | None = None

    @property
    def names(self) -> list[str]:
        """Template names, in the order of the indices and bits."""
        return [t.name for t in self.bank]

    @classmethod
    def build(cls, bands: Bands, bank: Sequence[Template], cfg: DetectConfig = DetectConfig(), negate: bool = False,
              like: DetectionImage | None = None, kernels: Sequence[np.ndarray] | None = None,
              corr: np.ndarray | None = None) -> DetectionImage:
        """Build the detection image of `bands` with the template `bank`.

        Args:
            bands: the bands (one grid; one PSF unless cfg.filter is "exact").
            bank: SED templates with one weight per band, in the order of bands.names.
            cfg: kernel, threshold, strips, sampling grid and filter.
            negate: build from the negated science images (purity test).
            like: reuse the noise factors, sigma_k, K_eff and thresholds of this image (negated, injected or simulated
                images), and for the exact filter its kernels, band correlations, null table and flux prior. Required
                with negate=True.
            kernels: exact filter: one odd-sized kernel per band (matched.gaussian_kernels or profile_kernels);
                default the Gaussian of cfg.kernel_fwhm for every band.
            corr: exact filter: band correlation matrix of the smoothed noise (matched.band_correlation); None:
                independent bands.
        """
        bank = list(bank)
        if any(len(t.weights) != len(bands.names) for t in bank):
            raise ValueError("every template needs one weight per band")
        if len(bank) > 64:
            raise ValueError("the flag map holds at most 64 templates")
        if negate and like is None:
            raise ValueError("a negated build reuses the data image's meta: pass like=<data DetectionImage>")
        if like is not None and (like.bands != bands.names or like.names != [t.name for t in bank]):
            raise ValueError("like= must have the same bands and templates")
        if (cfg.filter if like is None else like.filter) == "exact":
            return cls._build_exact(bands, bank, cfg, negate, like, kernels, corr)
        if like is None and (cfg.filter != "stack" or cfg.combine != "union" or cfg.null != "keff"):
            raise ValueError("the stack filter supports combine='union' and null='keff' only; use filter='exact'")
        kernel = gaussian_kernel(cfg.kernel_fwhm if like is None else like.kernel_fwhm)
        if like is None:
            noise = [NoiseFactors(thresholds=np.array([]), factors=np.array([1.0])) for _ in bands.names]   # weight maps
            sigmas, k_eff = _sigmas_and_k_eff(bands, bank, noise, kernel, cfg)
            thresh_sigma = cfg.thresh_sigma
        else:
            noise, sigmas, k_eff, thresh_sigma = like.noise, like.sigmas, like.k_eff, like.thresh_sigma
        thresh_flag = flag_threshold(thresh_sigma, k_eff)
        ny, nx = bands.shape
        smax = np.full((ny, nx), -np.inf, np.float32)
        kmax = np.full((ny, nx), -1, np.int16)
        bits = np.zeros((ny, nx), np.int32 if len(bank) <= 32 else np.int64)
        weights = np.array([t.weights for t in bank], float)
        for out, inner, scis, rmss in strips(bands, noise, cfg.strip_rows, kernel, -1.0 if negate else 1.0):
            smax[out], kmax[out], bits[out] = smoothed_max(scis, rmss, weights, kernel, sigmas, thresh_flag, inner)
        (log.info if like is None else log.debug)("detection image %s: K_eff %.2f of %d templates, threshold %.3f sigma, single-template %.3f",
                 "(negated)" if negate else "", k_eff, len(bank), thresh_sigma, thresh_flag)
        return cls(g=gaussianize(smax, k_eff), kmax=kmax, bits=bits, bank=bank, bands=list(bands.names), noise=noise,
                   sigmas=np.asarray(sigmas, float), k_eff=float(k_eff), thresh_sigma=float(thresh_sigma),
                   thresh_flag=thresh_flag, kernel_fwhm=float(cfg.kernel_fwhm if like is None else like.kernel_fwhm))

    def pixel_noise(self, bands: Bands) -> tuple[list[NoiseFactors], list[np.ndarray | None], np.ndarray]:
        """Pixel-scale noise of every band, for mock noise and PSF matching: (factors, rho, kappa).

        rho_b is the pixel autocorrelation of sci / rms_b on the blank sky of G (noise.blank_sky; central ACF_SIZE px,
        lags up to 6 px), the coloring of mock noise (noise.coloring_kernel); kappa_b the factor these correlations
        give for the band's kernel (noise.correlation_factor). The pixel factors are this image's factors (the noise
        at the kernel scale) over kappa_b, so that white noise of the pixel rms colored with rho_b has this image's
        noise at the kernel scale. A band with less than 5% blank sky in the central part keeps kappa 1, rho None.
        """
        if self.filter != "exact" or self.kernels is None:
            raise ValueError("pixel noise needs an exact-filter detection image (its kernels)")
        foot = np.zeros(bands.shape, bool)
        for has in thread_map(lambda i: bands.read_band(i)[1] > 0, range(len(bands.names)), n_band_threads(bands.npix)):
            foot |= has
        blank = blank_sky(self.g, footprint_inner(foot, EDGE)).mask
        sl = central(bands.shape, ACF_SIZE)
        pixel, rhos, kappa = [], [], []
        for i, (name, nf, kern) in enumerate(zip(bands.names, self.noise, self.kernels, strict=True)):
            sci, wht = bands.read_band(i)
            rms = rescaled_rms(wht, nf, bands.region_window(i))[sl]
            ok = np.isfinite(rms) & blank[sl]
            k, rho = 1.0, None
            if ok.mean() >= 0.05:
                rho = pixel_autocorrelation(np.where(ok, sci[sl] / np.where(ok, rms, 1.0), 0.0), ok, size=ACF_SIZE)
                k = correlation_factor(kern, rho)
            else:
                log.warning("%s: %.1f%% blank sky with data in the central %d px, kappa set to 1", name,
                            100 * ok.mean(), ACF_SIZE)
            check_range(log, f"{name}: kappa", k, 1.0, 2.5, why="drizzled pixels correlate over a few pixels")
            pixel.append(NoiseFactors(nf.thresholds, nf.factors / k,
                                      None if nf.region_factors is None else np.asarray(nf.region_factors) / k,
                                      nf.region_sky))
            rhos.append(rho)
            kappa.append(k)
        log.info("pixel noise: kappa per band %s", {b: round(k, 3) for b, k in zip(bands.names, kappa, strict=True)})
        return pixel, rhos, np.array(kappa)

    def template_image(self, bands: Bands, name: str, negate: bool = False, strip_rows: int = 1024) -> np.ndarray:
        """S_X, the smoothed, noise-normalized image of one template (post-hoc selection on X; -inf without data)."""
        k = self.names.index(name)
        if self.filter == "exact":
            out_img = np.full(bands.shape, -np.inf, np.float32)
            for out, inner, scis, rmss in strips(bands, self.noise, strip_rows, _largest(self.kernels),
                                                 -1.0 if negate else 1.0):
                nm, wm, om = band_maps(scis, rmss, self.kernels)
                out_img[out] = template_snr([m[inner] for m in nm], [m[inner] for m in wm], [m[inner] for m in om],
                                            self.bank[k].weights, self.corr)[0]
            return out_img
        kernel = gaussian_kernel(self.kernel_fwhm)
        out_img = np.full(bands.shape, -np.inf, np.float32)
        for out, inner, scis, rmss in strips(bands, self.noise, strip_rows, kernel, -1.0 if negate else 1.0):
            out_img[out] = smooth(matched_stack(scis, rmss, self.bank[k].weights), kernel)[inner] / self.sigmas[k]
        return out_img

    @classmethod
    def _build_exact(cls, bands: Bands, bank: Sequence[Template], cfg: DetectConfig, negate: bool,
                     like: DetectionImage | None, kernels: Sequence[np.ndarray] | None,
                     corr: np.ndarray | None) -> DetectionImage:
        """The exact-filter build (onecat.matched): sample pass for the null and the flux prior, then the strips."""
        weights = np.array([t.weights for t in bank], float)
        logw = log_priors(bank)
        if like is None:
            if cfg.combine not in ("union", "weighted", "bayes"):
                raise ValueError(f"combine must be union, weighted or bayes, not {cfg.combine!r}")
            if cfg.null == "keff" and cfg.combine != "union":
                raise ValueError("null='keff' holds for combine='union' only; use null='mc'")
            n_b = len(bands.names)
            kern = (gaussian_kernels(n_b, cfg.kernel_fwhm) if kernels is None
                    else [np.asarray(k, float) / np.sum(k) for k in kernels])
            if len(kern) != n_b:
                raise ValueError(f"{len(kern)} kernels for {n_b} bands")
            with step(log, "noise of the bands (first pass, overlap regions)"):
                noise = band_noise_factors(bands, bank, kern, cfg)
            combine, thresh_sigma, fwhm = cfg.combine, cfg.thresh_sigma, cfg.kernel_fwhm
            with step(log, "sample pass and null table"):
                a = _sample_vectors(bands, weights, noise, kern, cfg)
                fscale = flux_scales(a, corr, cfg.flux_snr) if combine == "bayes" else None
                null_union = None
                if cfg.null == "mc":
                    null, k_eff = null_table(a, combine, logw, fscale, corr, cfg.null_draws), float("nan")
                    null_union = (null if combine == "union"
                                  else null_table(a, "union", logw, None, corr, cfg.null_draws))
                else:
                    null, k_eff = None, effective_templates_vectors(a, corr)
        else:
            kern, corr, null, fscale = like.kernels, like.corr, like.null, like.flux_scale
            noise, k_eff, combine, thresh_sigma, fwhm = (like.noise, like.k_eff, like.combine, like.thresh_sigma,
                                                         like.kernel_fwhm)
            null_union = like.null_union
        # the flag bits: S_k >= the union's threshold on the S/N at thresh_sigma, whichever combination detects
        thresh = null_union.from_sigma(thresh_sigma) if null_union is not None else flag_threshold(thresh_sigma, k_eff)
        ny, nx = bands.shape
        g = np.zeros((ny, nx), np.float32)
        kmax = np.full((ny, nx), -1, np.int16)
        smax = np.full((ny, nx), -np.inf, np.float32)
        bits = np.zeros((ny, nx), np.int32 if len(bank) <= 32 else np.int64)
        t_read = t_maps = t_stat = 0.0                  # the strip pass: reading and rescaling, matched filters, templates
        t = time.perf_counter()
        for out, inner, scis, rmss in strips(bands, noise, cfg.strip_rows, _largest(kern), -1.0 if negate else 1.0):
            t_read += time.perf_counter() - t
            t = time.perf_counter()
            nm, wm, om = band_maps(scis, rmss, kern)
            t_maps += time.perf_counter() - t
            t = time.perf_counter()
            st, kmax[out], smax[out], bits[out] = statistic(nm, wm, om, weights, combine, logw, fscale, corr, thresh,
                                                             inner)
            g[out] = null.to_sigma(st) if null is not None else gaussianize(st.astype(np.float32), k_eff)
            t_stat += time.perf_counter() - t
            t = time.perf_counter()
        log.info("strip pass%s: done in %.1f s (reading and noise %.1f s, matched filters %.1f s, %d templates %.1f s)",
                 " (negated)" if negate else "", t_read + t_maps + t_stat, t_read, t_maps, len(bank), t_stat)
        (log.info if like is None else log.debug)(
            "detection image %s(exact filter, %s): %d templates, threshold %.3f sigma, flag bits at S_k >= %.3f",
            "(negated) " if negate else "", combine, len(bank), thresh_sigma, thresh)
        if like is None and not negate and cfg.noise in MEASURED:
            with step(log, "center check of G"):
                _check_center(g, bands, cfg.subtract_sky)
        return cls(g=g, kmax=kmax, bits=bits, bank=list(bank), bands=list(bands.names), noise=noise,
                   sigmas=np.ones(len(bank)), k_eff=float(k_eff), thresh_sigma=float(thresh_sigma),
                   thresh_flag=float(thresh), kernel_fwhm=float(fwhm), filter="exact", combine=combine,
                   kernels=list(kern), corr=corr, null=null, flux_scale=fscale, smax=smax,
                   null_union=null_union)


def _check_center(g: np.ndarray, bands: Bands, subtract_sky: bool) -> float:
    """Median of G on its blank sky (noise.blank_sky inside the coverage); warns above G_CENTER_LIMIT. A sky that the
    bands share adds up in G (n bands with offset e each: about e sqrt(n) for a flat template), and the false
    detections counted on the negated image then miss the false detections of the data image."""
    foot = np.zeros(g.shape, bool)
    for has in thread_map(lambda i: bands.read_band(i)[1] > 0, range(len(bands.names)), n_band_threads(bands.npix)):
        foot |= has
    valid = footprint_inner(foot, EDGE)
    bs = blank_sky(g, valid)
    check(log, abs(bs.median) <= G_CENTER_LIMIT,
          "G: median %+.3f sigma on blank sky (expected within %.2f with the sky subtracted per band%s): the negated image "
          "then misses false detections of the data image", bs.median, G_CENTER_LIMIT,
          "" if subtract_sky else "; DetectConfig.subtract_sky is off")
    log.info("G: median %+.4f sigma, width %.4f on %.0f%% blank sky", bs.median, bs.width,
             100 * bs.mask.sum() / max(1, valid.sum()))
    return bs.median


def strips(bands: Bands, noise: Sequence[NoiseFactors], strip_rows: int, kernel: np.ndarray,
           sign: float, subtract_sky: bool = True) -> Iterator[tuple[slice, slice, list[np.ndarray], list[np.ndarray]]]:
    """Strips of rows with a margin of the kernel half-width: per strip (rows of the output, the same rows within
    the read block, science times sign and rescaled rms of the read block). The science has the sky of the noise
    factors (region_sky) subtracted, for detection; subtract_sky=False: as it is (photometry)."""
    ny, nx = bands.shape
    margin = kernel.shape[0] // 2
    for y0 in range(0, ny, strip_rows):
        y1 = min(ny, y0 + strip_rows)
        r0, r1 = max(0, y0 - margin), min(ny, y1 + margin)

        def band_strip(i: int, r0: int = r0, r1: int = r1) -> tuple[np.ndarray, np.ndarray]:
            (s,), (w,) = bands.read_window(r0, r1, 0, nx, [i])
            reg = bands.region_window(i, r0, r1)
            if subtract_sky:
                s = background_corrected(s, noise[i], reg, w)
            return sign * s, rescaled_rms(w, noise[i], reg)

        scis, rmss = zip(*thread_map(band_strip, range(len(noise)), threads_for((r1 - r0, nx))), strict=True)
        yield slice(y0, y1), slice(y0 - r0, y1 - r0), list(scis), list(rmss)


def smoothed_max(scis: Sequence[np.ndarray], rmss: Sequence[np.ndarray], weights: np.ndarray, kernel: np.ndarray,
                 sigmas: Sequence[float], thresh_flag: float | None = None,
                 inner: tuple[slice, slice] | slice = slice(None)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """S_max, the winning template and the flag bits of in-memory bands (one PSF): S_k = (kernel * D_k) / sigma_k.

    The array-level core of DetectionImage.build, for sections, stamps and simulations. A bank of one template gives
    its matched stack (NIRCam opt stack, oracle); the identity bank gives the union of single bands.

    Args:
        scis, rmss: N science and rescaled rms images (rms inf without data).
        weights: (K, N) template weights.
        kernel: smoothing kernel (gaussian_kernel).
        sigmas: smoothed noise sigma_k of each template (units of D_k).
        thresh_flag: single-template threshold on S_k for the flag bits; None: no bits (all zero).
        inner: the part of the smoothed images to return (strips drop their margins).

    Returns:
        (smax, kmax, bits): float32 (-inf without data), int16 (-1 without data), int32 (int64 above 32 templates).
    """
    weights = np.atleast_2d(np.asarray(weights, float))
    if len(weights) > 64:
        raise ValueError("the flag map holds at most 64 templates")
    smax = kmax = bits = None
    dtype = np.int32 if len(weights) <= 32 else np.int64
    for k, w in enumerate(weights):
        sk = smooth(matched_stack(scis, rmss, w), kernel)[inner] / sigmas[k]
        if smax is None:
            smax = np.full(sk.shape, -np.inf, np.float32)
            kmax = np.full(sk.shape, -1, np.int16)
            bits = np.zeros(sk.shape, dtype)
        better = sk > smax
        smax = np.where(better, sk, smax).astype(np.float32)
        kmax = np.where(better, k, kmax).astype(np.int16)
        if thresh_flag is not None:
            bits |= (sk >= thresh_flag).astype(dtype) << dtype(k)
    return smax, kmax, bits


def _sigmas_and_k_eff(bands: Bands, bank: Sequence[Template], noise: Sequence[NoiseFactors], kernel: np.ndarray,
                      cfg: DetectConfig) -> tuple[np.ndarray, float]:
    """sigma_k = ||K||_2 for every template (D_k has unit variance with the weight-map rms) and K_eff from the template
    correlations at the weight maps' inverse variances, sampled on a fixed global grid (every step-th row and column)."""
    ny, nx = bands.shape
    step = max(3, int(np.sqrt(ny * nx / cfg.grid_pixels)))
    ivars = []
    for out, inner, _, rmss in strips(bands, noise, cfg.strip_rows, kernel, 1.0):
        rows = np.arange(out.start, out.stop) % step == 0
        iv = np.array([np.where(np.isfinite(r), 1.0 / np.where(np.isfinite(r), r, 1.0) ** 2, 0.0)[inner][rows, ::step].ravel()
                       for r in rmss])
        ivars.append(iv.T)
    ivar = np.concatenate(ivars)
    ivar = ivar[ivar.sum(axis=1) > 0]
    pick = np.random.default_rng(0).choice(len(ivar), size=min(len(ivar), 4000), replace=False)
    weights = np.array([t.weights for t in bank], float)
    return np.full(len(bank), kernel_norm(kernel)), effective_templates_weights(weights, ivar[pick])


def _largest(kernels: Sequence[np.ndarray]) -> np.ndarray:
    """The kernel with the largest half-width (sets the strip margin)."""
    return max(kernels, key=lambda k: max(k.shape))


def _sample_vectors(bands: Bands, weights: np.ndarray, noise: Sequence[NoiseFactors], kernels: Sequence[np.ndarray],
                    cfg: DetectConfig, n_pix: int = 4000) -> np.ndarray:
    """a = t_k sqrt(W_b) (P, K, N) at up to n_pix pixels of a fixed global grid (every step-th row and column) where
    some band has data: the depths that set the template correlations, the null and the flux prior."""
    ny, nx = bands.shape
    step = max(3, int(np.sqrt(ny * nx / cfg.grid_pixels)))
    rows = []
    for out, inner, _, rmss in strips(bands, noise, cfg.strip_rows, _largest(kernels), 1.0):
        sel = np.arange(out.start, out.stop) % step == 0

        def band_w(i: int, rmss: Sequence[np.ndarray] = rmss, inner: slice = inner,
                   sel: np.ndarray = sel) -> np.ndarray:
            ok = np.isfinite(rmss[i])
            iv = np.where(ok, 1.0 / np.where(ok, rmss[i], 1.0) ** 2, 0.0).astype(np.float32)
            return np.maximum(correlate(iv, np.square(kernels[i])), 0.0)[inner][sel, ::step].ravel()

        rows.append(np.array(list(thread_map(band_w, range(len(rmss)), threads_for(rmss[0].shape)))).T)
    wpix = np.concatenate(rows)
    wpix = wpix[wpix.sum(axis=1) > 0]
    pick = np.random.default_rng(0).choice(len(wpix), size=min(len(wpix), n_pix), replace=False)
    return weights[None, :, :] * np.sqrt(wpix[pick])[:, None, :]


@dataclass
class BandRegionNoise:
    """The noise of one band as measure_region_noise found it.

    Attributes:
        noise: The band's NoiseFactors for detection (a factor and sky per overlap region or weight class).
        kernel: The kernel-scale RegionNoise (None: noise_scale "pixel", or the band kept its first-pass factor).
        pixel: The pixel-scale RegionNoise on the same blank sky (noise_scale "pixel" or pixel=True; None otherwise
            or as for kernel).
        labels: The ids of the regions or classes present in the band (a band without a map: [0]); not the map, which
            is full-mosaic sized.
    """

    noise: NoiseFactors
    kernel: RegionNoise | None = None
    pixel: RegionNoise | None = None
    labels: np.ndarray | None = None


MEASURED = ("overlap_regions", "classes")    # noise measured on blank sky (measure_region_noise)


def band_noise_factors(bands: Bands, bank: Sequence[Template], kernels: Sequence[np.ndarray],
                       cfg: DetectConfig) -> list[NoiseFactors]:
    """The NoiseFactors of every band for DetectConfig.noise: measure_region_noise (overlap_regions, classes),
    1 / sqrt(wht) as it is (weight) or aperpy's renormalization (aperpy: noise.aperpy_factors on all pixels with data,
    as aperpy)."""
    if cfg.noise in MEASURED:
        return [r.noise for r in measure_region_noise(bands, bank, kernels, cfg)]
    if cfg.noise == "weight":
        return [NoiseFactors(thresholds=np.array([]), factors=np.array([1.0])) for _ in bands.names]
    if cfg.noise == "aperpy":
        out = []
        for i, name in enumerate(bands.names):
            sci, wht = bands.read_band(i)
            nf = aperpy_factors(sci, wht, cfg.noise_classes)
            log.info("%s: aperpy noise factors %s at weight thresholds %s (pixel scale)", name,
                     np.round(nf.factors, 4).tolist(), np.round(nf.thresholds, 3).tolist())
            out.append(nf)
        return out
    raise ValueError(f"unknown noise {cfg.noise!r}")


def measure_region_noise(bands: Bands, bank: Sequence[Template], kernels: Sequence[np.ndarray], cfg: DetectConfig,
                         pixel: bool = False) -> list[BandRegionNoise]:
    """Noise "overlap_regions" or "classes": per band one factor (and sky) per overlap region or per weight class, at the scale of cfg.noise_scale; no absolute scale of the weights enters.

    Bad native pixels are removed before, on the bands (Bands.remove_bad_pixels), so that every build leaves out the
    same pixels.
    1. Per band, the matched-filter S/N z of its kernel for rms = 1 / sqrt(wht) (matched_snr); the width of z on its
       blank sky (blank_sky: no mask first, then clips at -5 and +3.5 x the width grown 3 px, repeated) is one factor
       for the band. A weight map off by any constant factor gives the same result.
    2. A first G (union) with those factors; its blank sky (blank_sky on G) masks every source detected in the union,
       also those faint in one band.
    3. Per band, the factor and sky of every overlap region (the band's region map; a band without one is one region,
       warning) or weight class (noise.weight_classes, cfg.noise_classes) on the blank sky of both G and the band's
       own z (region_noise_factors): on the matched-filter S/N of the band's kernel (noise_scale "kernel", which
       includes the pixel correlations at that kernel) or on single pixels (noise_scale "pixel").
    With pixel=True also the pixel-scale factors on the same blank sky (onecat.noisemaps).
    """
    if cfg.noise not in MEASURED:
        raise ValueError(f"measure_region_noise measures noise {MEASURED}, not {cfg.noise!r}")
    classes = cfg.noise == "classes"
    on_kernel = cfg.noise_scale == "kernel"
    if bands.bad is None:
        log.info("noise regions: no bad pixels removed from the bands (Bands.remove_bad_pixels)")
    weights = np.array([t.weights for t in bank], float)
    first, band_blank, usable = [], [], []
    foot_any = np.zeros(bands.shape, bool)

    def band_first(i: int) -> tuple[np.ndarray, BlankSky | None]:
        """(data, blank sky of the band's own matched-filter S/N or None) of band i."""
        name = bands.names[i]
        sci, wht = bands.read_band(i)
        good = wht > 0
        valid = footprint_inner(good, EDGE)
        if valid.sum() < 1000:
            log.warning("%s: %d pixels with data away from the edges, the weight-map rms is used as it is", name,
                        int(valid.sum()))
            return good, None
        bs = blank_sky(matched_snr(sci, wht, kernels[i]), valid)
        frac = float(bs.mask.sum() / valid.sum())
        log.info("%s: matched-filter S/N width %.4f x 1/sqrt(wht), median %+.4f, on %.0f%% blank sky (%d passes)", name,
                 bs.width, bs.median, 100 * frac, bs.n_pass)
        check_range(log, f"{name}: blank-sky fraction", frac, 0.5, 1.0,
                    why="sources grown by 3 px cover up to 30% of deep JWST fields")
        return good, bs

    for good, bs in thread_map(band_first, range(len(bands.names)), n_band_threads(bands.npix)):
        foot_any |= good
        first.append(NoiseFactors(thresholds=np.array([]), factors=np.array([1.0 if bs is None else bs.width])))
        band_blank.append(None if bs is None else np.packbits(bs.mask))   # 1 bit per pixel until the second loop
        usable.append(bs is not None)
    a = _sample_vectors(bands, weights, first, kernels, cfg)
    k_eff = effective_templates_vectors(a)
    g = np.zeros(bands.shape, np.float32)
    for out, inner, scis, rmss in strips(bands, first, cfg.strip_rows, _largest(kernels), 1.0):
        st = statistic(*band_maps(scis, rmss, kernels), weights, inner=inner)[0]
        g[out] = gaussianize(st.astype(np.float32), k_eff)
    valid = footprint_inner(foot_any, EDGE)
    bg = blank_sky(g, valid)
    frac = float(bg.mask.sum() / max(1, valid.sum()))
    check_range(log, "first-pass G: width on blank sky", bg.width, 0.9, 1.15,
                why="its bands are normalized at the kernel scale; faint sources widen it by a few percent")
    check_range(log, "first-pass G: blank-sky fraction", frac, 0.5, 1.0,
                why="sources grown by 3 px cover up to 30% of deep JWST fields")
    log.info("first-pass G: width %.4f, median %+.4f on %.0f%% blank sky (%d passes)", bg.width, bg.median, 100 * frac,
             bg.n_pass)

    def band_regions(i: int) -> BandRegionNoise:
        """The factor and sky per overlap region or weight class of band i, on the blank sky of G and its own z."""
        name, kern = bands.names[i], kernels[i]
        if not usable[i]:
            return BandRegionNoise(first[i])
        sci, wht = bands.read_band(i)
        reg = bands.region_window(i)
        if classes:
            thresholds, labels = weight_classes(wht, cfg.noise_classes)
            what = f"{len(thresholds) + 1} weight classes"
        else:
            check(log, reg is not None, "%s: no overlap region map (Bands(regions=...)): one noise factor for the band, "
                  "which misses the noise steps between exposure sets", name)
            thresholds, labels = np.array([]), np.where(wht > 0, 0, -1) if reg is None else reg
            what = "overlap regions"
        own = np.unpackbits(band_blank[i], count=bg.mask.size).reshape(bg.mask.shape).view(bool)
        sources = ~bg.mask | ~own                         # the union's sources and the band's own clipped pixels
        try:
            rn = region_noise_factors(sci, wht, labels, mask=sources, kernel=kern if on_kernel else None,
                                      min_pixels=cfg.region_min_pixels, edge=EDGE)
        except ValueError as e:                            # too few blank pixels: keep the band factor
            log.warning("%s: %s; the band factor %.4f is used", name, e, float(first[i].factors[0]))
            return BandRegionNoise(first[i])
        m = rn.factors[rn.measured]
        sky = rn.sky() if cfg.subtract_sky else None
        if classes:
            nf = NoiseFactors(thresholds=thresholds, factors=rn.factors, region_sky=sky)
        else:
            nf = NoiseFactors(thresholds=np.array([]), factors=np.array([rn.fallback]), region_sky=sky,
                              region_factors=None if reg is None else rn.factors)
        pix = rn if not on_kernel else None
        if pixel and on_kernel:
            pix = region_noise_factors(sci, wht, labels, mask=sources, kernel=None, min_pixels=cfg.region_min_pixels,
                                       edge=EDGE)
        ids = np.unique(labels[labels >= 0])
        present = np.zeros(len(rn.measured), bool)
        present[ids] = True
        borrowed = present & ~rn.measured & (rn.neighbor >= 0)
        if sky is not None:
            log.info("%s: sky subtracted in %d %s (%d with the factor and sky of their nearest measured region): "
                     "%+.3f sigma at the %s scale over all blank pixels, per region scatter %.3f sigma",
                     name, int(present.sum()), what, int(borrowed.sum()), rn.offset_all, cfg.noise_scale,
                     float(np.std(rn.offsets[rn.measured])) if rn.measured.any() else 0.0)
        off = rn.offsets[rn.measured]
        n_present = len(ids)                                 # map ids are global: most are outside a section
        log.info("%s: noise factors of %d of %d %s at the %s scale: median %.4f, scatter %.1f%% "
                 "(band factor of the first pass at the kernel scale %.4f); background offset %+.3f sigma, per region "
                 "scatter %.3f, max |offset| %.3f", name, len(m), n_present, what, cfg.noise_scale,
                 float(np.median(m)) if len(m) else rn.fallback,
                 100 * float(np.std(m / np.median(m))) if len(m) else 0.0, float(first[i].factors[0]), rn.offset_all,
                 float(np.std(off)) if len(off) else 0.0, float(np.abs(off).max()) if len(off) else 0.0)
        return BandRegionNoise(nf, rn if on_kernel else None, pix, ids)

    return list(thread_map(band_regions, range(len(bands.names)), n_band_threads(bands.npix)))
