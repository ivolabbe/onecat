"""The max-matched detection image: G, the winning template and the flag map, built in strips.

Pass 1 measures each band's noise factors (one band at a time, whole image). Pass 2 measures the smoothed noise sigma_k
of every template and K_eff on a fixed global grid of pixels, so the result does not depend on the strip size.
Pass 3 builds S_k for every template in strips of rows (each read with a margin of the kernel half-width, so the
smoothing is exact), and keeps S_max, the winning template and the flag bits (bit k where S_k >= the single-template
threshold).

A negated build (negate=True) or a build on injected or simulated images (like=<data image>) reuses the noise
factors, sigma_k, K_eff and thresholds of the data image: the same detection experiment with other science pixels.
"""
from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from onecat.bands import Bands
from onecat.config import DetectConfig
from onecat.noise import NoiseFactors, noise_factors, rescaled_rms
from onecat.significance import effective_templates, flag_threshold, gaussian_kernel, gaussianize, robust_sigma, smooth
from onecat.stack import matched_stack
from onecat.templates import Template

log = logging.getLogger(__name__)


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
        thresh_flag: single-template threshold on S_k.
        kernel_fwhm: FWHM (px) of the smoothing kernel.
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

    @property
    def names(self) -> list[str]:
        """Template names, in the order of the indices and bits."""
        return [t.name for t in self.bank]

    @classmethod
    def build(cls, bands: Bands, bank: Sequence[Template], cfg: DetectConfig = DetectConfig(), negate: bool = False,
              like: DetectionImage | None = None) -> DetectionImage:
        """Build the detection image of `bands` with the template `bank`.

        Args:
            bands: the bands (one PSF, one grid).
            bank: SED templates with one weight per band, in the order of bands.names.
            cfg: kernel, threshold, strips and sampling grid.
            negate: build from the negated science images (purity test).
            like: reuse the noise factors, sigma_k, K_eff and thresholds of this image (negated, injected or simulated
                images). Required with negate=True.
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
        kernel = gaussian_kernel(cfg.kernel_fwhm if like is None else like.kernel_fwhm)
        if like is None:
            noise = [_band_noise(bands, i, cfg.n_regions) for i in range(len(bands.names))]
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
        kernel = gaussian_kernel(self.kernel_fwhm)
        out_img = np.full(bands.shape, -np.inf, np.float32)
        for out, inner, scis, rmss in strips(bands, self.noise, strip_rows, kernel, -1.0 if negate else 1.0):
            out_img[out] = smooth(matched_stack(scis, rmss, self.bank[k].weights), kernel)[inner] / self.sigmas[k]
        return out_img


def _band_noise(bands: Bands, i: int, n_regions: int, min_pixels: int = 1000) -> NoiseFactors:
    sci, wht = bands.read_band(i)
    n_good = int(np.count_nonzero(wht > 0))
    if n_good < min_pixels:
        log.warning("%s: %d pixels with data, too few to measure the noise: factor 1 (the band adds nothing here)",
                    bands.names[i], n_good)
        return NoiseFactors(thresholds=np.array([]), factors=np.array([1.0]))
    nf = noise_factors(sci, wht, n_regions)
    log.info("%s: noise factors %s", bands.names[i], np.round(nf.factors, 3).tolist())
    return nf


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
        rmss = [rescaled_rms(w, nf) for w, nf in zip(whts, noise)]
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
    """sigma_k of every template and K_eff, on a fixed global grid (every step-th row and column)."""
    ny, nx = bands.shape
    step = max(3, int(np.sqrt(ny * nx / cfg.grid_pixels)))
    samples: list[list[np.ndarray]] = [[] for _ in bank]
    for out, inner, scis, rmss in strips(bands, noise, cfg.strip_rows, kernel, 1.0):
        rows = np.arange(out.start, out.stop) % step == 0
        for k, t in enumerate(bank):
            samples[k].append(smooth(matched_stack(scis, rmss, t.weights), kernel)[inner][rows, ::step].ravel())
    grid = np.array([np.concatenate(v) for v in samples])           # (K, grid pixels); -inf without data
    sigmas = np.array([robust_sigma(v) for v in grid])
    negated = np.max(np.where(np.isfinite(grid), -grid / sigmas[:, None], -np.inf), axis=0)
    return sigmas, effective_templates(negated[np.isfinite(negated)])
