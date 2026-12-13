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
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from onecat.bands import Bands
from onecat.config import DetectConfig
from onecat.logs import check, check_range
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
    NoiseFactors,
    central,
    correlation_factor,
    noise_factors,
    pixel_autocorrelation,
    region_noise_factors,
    rescaled_rms,
)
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

ACF_SIZE = 2048      # px: central part of the image on which the pixel autocorrelation is measured
MASK_SIGMA = 5.0     # threshold on the first-pass G above which pixels are not blank sky (grown by 5 px). 3 masked 78%
                     # of a deep 2k UDS section (the first-pass G is wide) and biased the noise factors 4-7% low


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
        kappa: per band, the factor of the pixel correlations for the band's kernel (exact filter with the "rms_corr"
            noise; it is already part of the noise factors).
        rho: per band, the pixel autocorrelation of the blank sky that kappa comes from (None for a band without
            enough blank sky; "rms_corr" noise).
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
    kappa: np.ndarray | None = None
    null_union: NullTable | None = None
    rho: list[np.ndarray] | None = None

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
            noise = [NoiseFactors(thresholds=np.array([]), factors=np.array([1.0])) for _ in bands.names]
            kappa = rho = None
            if cfg.noise in ("rms_corr", "regions"):
                noise, kappa, rho = _corrected_noise(bands, bank, kern, cfg)
            elif cfg.noise != "weight":
                raise ValueError(f"noise must be 'rms_corr', 'regions' or 'weight', not {cfg.noise!r}")
            a = _sample_vectors(bands, weights, noise, kern, cfg)
            combine, thresh_sigma, fwhm = cfg.combine, cfg.thresh_sigma, cfg.kernel_fwhm
            fscale = flux_scales(a, corr, cfg.flux_snr) if combine == "bayes" else None
            null_union = None
            if cfg.null == "mc":
                null, k_eff = null_table(a, combine, logw, fscale, corr, cfg.null_draws), float("nan")
                null_union = null if combine == "union" else null_table(a, "union", logw, None, corr, cfg.null_draws)
            else:
                null, k_eff = None, effective_templates_vectors(a, corr)
        else:
            kern, corr, null, fscale, kappa = like.kernels, like.corr, like.null, like.flux_scale, like.kappa
            noise, k_eff, combine, thresh_sigma, fwhm = (like.noise, like.k_eff, like.combine, like.thresh_sigma,
                                                         like.kernel_fwhm)
            null_union, rho = like.null_union, like.rho
        # the flag bits: S_k >= the union's threshold on the S/N at thresh_sigma, whichever combination detects
        thresh = null_union.from_sigma(thresh_sigma) if null_union is not None else flag_threshold(thresh_sigma, k_eff)
        ny, nx = bands.shape
        g = np.zeros((ny, nx), np.float32)
        kmax = np.full((ny, nx), -1, np.int16)
        smax = np.full((ny, nx), -np.inf, np.float32)
        bits = np.zeros((ny, nx), np.int32 if len(bank) <= 32 else np.int64)
        for out, inner, scis, rmss in strips(bands, noise, cfg.strip_rows, _largest(kern), -1.0 if negate else 1.0):
            nm, wm, om = band_maps(scis, rmss, kern)
            st, kmax[out], smax[out], bits[out] = statistic(nm, wm, om, weights, combine, logw, fscale, corr, thresh,
                                                             inner)
            g[out] = null.to_sigma(st) if null is not None else gaussianize(st.astype(np.float32), k_eff)
        (log.info if like is None else log.debug)(
            "detection image %s(exact filter, %s): %d templates, threshold %.3f sigma, flag bits at S_k >= %.3f",
            "(negated) " if negate else "", combine, len(bank), thresh_sigma, thresh)
        return cls(g=g, kmax=kmax, bits=bits, bank=list(bank), bands=list(bands.names), noise=noise,
                   sigmas=np.ones(len(bank)), k_eff=float(k_eff), thresh_sigma=float(thresh_sigma),
                   thresh_flag=float(thresh), kernel_fwhm=float(fwhm), filter="exact", combine=combine,
                   kernels=list(kern), corr=corr, null=null, flux_scale=fscale, smax=smax, kappa=kappa,
                   null_union=null_union, rho=rho)


def strips(bands: Bands, noise: Sequence[NoiseFactors], strip_rows: int, kernel: np.ndarray,
            sign: float) -> Iterator[tuple[slice, slice, list[np.ndarray], list[np.ndarray]]]:
    """Strips of rows with a margin of the kernel half-width: per strip (rows of the output, the same rows within
    the read block, science times sign and rescaled rms of the read block)."""
    ny = bands.shape[0]
    margin = kernel.shape[0] // 2
    for y0 in range(0, ny, strip_rows):
        y1 = min(ny, y0 + strip_rows)
        r0, r1 = max(0, y0 - margin), min(ny, y1 + margin)
        scis, whts = bands.read_rows(r0, r1)
        rmss = [rescaled_rms(w, nf, bands.region_window(i, r0, r1)) for i, (w, nf) in enumerate(zip(whts, noise))]
        yield slice(y0, y1), slice(y0 - r0, y1 - r0), [sign * s for s in scis], rmss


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
        w = []
        for r, k in zip(rmss, kernels, strict=True):
            ok = np.isfinite(r)
            iv = np.where(ok, 1.0 / np.where(ok, r, 1.0) ** 2, 0.0).astype(np.float32)
            w.append(np.maximum(correlate(iv, np.square(k)), 0.0)[inner][sel, ::step].ravel())
        rows.append(np.array(w).T)
    wpix = np.concatenate(rows)
    wpix = wpix[wpix.sum(axis=1) > 0]
    pick = np.random.default_rng(0).choice(len(wpix), size=min(len(wpix), n_pix), replace=False)
    return weights[None, :, :] * np.sqrt(wpix[pick])[:, None, :]


def _corrected_noise(bands: Bands, bank: Sequence[Template], kernels: Sequence[np.ndarray],
                     cfg: DetectConfig) -> tuple[list[NoiseFactors], np.ndarray, list[np.ndarray | None]]:
    """The "rms_corr" noise of the exact filter: per band the empty-sky factors of its weight regions times kappa.

    1. Empty-sky factors per band (noise_factors: the negative half of the pixel histogram per weight region).
    2. A first detection pass with those factors (union, K_eff) gives the blank sky of the central ACF_SIZE px:
       outside its segments at MASK_SIGMA, grown by 5 px.
    3. Per band, the autocorrelation of sci / rms on that blank sky and kappa for the band's kernel. A band with less
       than 5% blank sky with data there keeps kappa = 1.
    4. noise "regions": every band with an exposure region map (Bands.regions) instead gets one factor per region,
       measured at the scale of its kernel on the blank sky of the whole image (first-pass G below MASK_SIGMA, grown
       by 5 px): region_noise_factors. It replaces the weight-region factor times kappa, which leaves the noise
       steps between sets of exposures of the same weight (UDS F250M: +-15%) and misses the correlations beyond the
       6 px of the autocorrelation (the absolute level 2-5% high; studies/background/noise_model_compare.py).
       Bands without a map keep the weight-region factor times kappa.
    """
    from scipy.ndimage import binary_dilation

    from onecat.segment import segment

    factors = []
    for i, name in enumerate(bands.names):
        sci, wht = bands.read_band(i)
        good = (wht > 0) & np.isfinite(wht) & np.isfinite(sci)
        if good.sum() < 1000:
            log.warning("%s: %d pixels with data, the weight-map rms is used as it is", name, int(good.sum()))
            factors.append(NoiseFactors(thresholds=np.array([]), factors=np.array([1.0])))
        else:
            factors.append(noise_factors(sci, wht, cfg.n_regions))
    weights = np.array([t.weights for t in bank], float)
    a = _sample_vectors(bands, weights, factors, kernels, cfg)
    k_eff = effective_templates_vectors(a)
    g = np.zeros(bands.shape, np.float32)
    for out, inner, scis, rmss in strips(bands, factors, cfg.strip_rows, _largest(kernels), 1.0):
        st = statistic(*band_maps(scis, rmss, kernels), weights, inner=inner)[0]
        g[out] = gaussianize(st.astype(np.float32), k_eff)
    sl = central(bands.shape, ACF_SIZE)
    blank = ~binary_dilation(segment(g[sl], MASK_SIGMA).segmap > 0, iterations=5)
    kappa, out_factors, rhos = [], [], []
    for i, (name, nf, kern) in enumerate(zip(bands.names, factors, kernels, strict=True)):
        sci, wht = bands.read_band(i)
        sci, rms = sci[sl], rescaled_rms(wht[sl], nf)
        ok = np.isfinite(rms) & np.isfinite(sci) & blank
        k, rho = 1.0, None
        if ok.mean() >= 0.05:
            z = np.where(ok, sci / np.where(ok, rms, 1.0), 0.0)
            rho = pixel_autocorrelation(z, ok, size=ACF_SIZE)
            k = correlation_factor(kern, rho)
        else:
            log.warning("%s: %.1f%% blank sky with data in the central %d px, kappa set to 1", name, 100 * ok.mean(),
                        ACF_SIZE)
        check_range(log, f"{name}: kappa", k, 1.0, 2.5, why="drizzled pixels correlate over a few pixels")
        kappa.append(k)
        rhos.append(rho)
        out_factors.append(NoiseFactors(thresholds=nf.thresholds, factors=nf.factors * k))
    log.info("noise (rms x corr): kappa per band %s", {b: round(k, 3) for b, k in zip(bands.names, kappa, strict=True)})
    if cfg.noise == "regions":
        lacking = [b for i, b in enumerate(bands.names) if bands.region_window(i, 0, 1) is None]
        check(log, not lacking, "noise 'regions': no exposure region map for %s (Bands(regions=...)); these bands "
              "take the weight-region factors x kappa, which miss the noise steps between exposure sets", lacking)
    if cfg.noise == "regions" and len(lacking) < len(bands.names):
        blank_all = ~binary_dilation(g > MASK_SIGMA, iterations=5)
        check_range(log, "blank-sky fraction of the first pass", float(blank_all[np.isfinite(g)].mean()), 0.5, 1.0,
                    why=f"G above {MASK_SIGMA} sigma grown by 5 px covers 10-20% of deep JWST fields")
        for i, (name, kern) in enumerate(zip(bands.names, kernels, strict=True)):
            reg = bands.region_window(i)
            if reg is None:
                continue
            sci, wht = bands.read_band(i)
            rn = region_noise_factors(sci, wht, reg, mask=~blank_all, kernel=kern, min_pixels=cfg.region_min_pixels)
            out_factors[i] = NoiseFactors(thresholds=np.array([]), factors=np.array([rn.fallback]),
                                          region_factors=rn.factors)
            m = rn.factors[rn.measured]
            med = float(np.median(m)) if len(m) else rn.fallback
            off = rn.offsets[rn.measured]
            n_present = len(np.unique(reg[reg >= 0]))       # map ids are global: most are outside a section
            log.info("%s: noise factors of %d of %d exposure regions at the kernel scale: median %.3f, scatter %.1f%% "
                     "(weight regions x kappa: %s); background offset %+.3f sigma, per region scatter %.3f, "
                     "max |offset| %.3f", name, len(m), n_present, med,
                     100 * float(np.std(m / np.median(m))) if len(m) else 0.0,
                     np.round(factors[i].factors * kappa[i], 3).tolist(), rn.offset_all,
                     float(np.std(off)) if len(off) else 0.0, float(np.abs(off).max()) if len(off) else 0.0)
            check_range(log, f"{name}: median region factor / (weight-region factor x kappa)",
                        med / float(np.median(factors[i].factors * kappa[i])), 0.8, 1.25,
                        why="both measure the noise at the kernel scale; UDS differs by 2-5%")
    return out_factors, np.array(kappa), rhos
