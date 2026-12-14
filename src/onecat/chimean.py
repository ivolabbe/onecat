"""The chi-mean detection image with the smoothing done first, by default from the positive S/N only.

    y_b  = K * (sci_b / rms_b)             every band's S/N image smoothed with the one Gaussian kernel K
    z_b  = y_b / s_b                       s_b: noise of y_b, measured once on the data image (negative half)
    chi2 = sum_b max(z_b, 0)^2             positive=False: sum_b z_b^2 (the sign-blind chi-mean, smoothed first)
    C    = (sqrt(chi2) - mu_n) / sd_n      mu_n, sd_n: mean and scatter of sqrt(chi2) on noise, for the n bands with
                                           data at the pixel

C has zero mean and unit scatter on noise wherever n bands have data, with a chi-like (not Gaussian) upper tail: its
threshold comes from the purity on the negated data, not from a number of sigma. With scale="exact", C is instead the
unit-normal significance of chi2 under its exact noise distribution (Lang & Hogg 2026, Eq. 41, for the positive sum:
a binomial mixture of chi-squared distributions with k = 1..n degrees of freedom, weights C(n, k) / 2^n, and an atom at
zero of weight 1 / 2^n; for the sign-blind sum the chi-squared distribution with n degrees of freedom): on independent
unit-variance bands its upper tail is Gaussian, so a threshold on C is a false-alarm probability. SEP runs on it without a filter. With
positive=True a negative fluctuation adds nothing, so the image keeps the sign of the data and the negated data give
its false detections (onecat.purity).

C is not linear in the data: no flux can be measured on it, and a source cannot be added to it. Injections add the
source to every band and rebuild C in a window with the noise factors, s_b and kernel of the data image
(`ChiMeanImage.window`, or `build(..., like=)`). Every y_b is linear, so the rebuild is exact away from the window
edge, and the source's own term can be added to the y_b of the data: smoothed_snr(sci + src) = smoothed_snr(sci) +
smoothed_snr(src).
"""
from __future__ import annotations

import functools
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.special import logsumexp
from scipy.stats import binom
from scipy.stats import chi as chi_dist
from scipy.stats import chi2 as chi2_dist

from onecat.bands import Bands
from onecat.config import DetectConfig
from onecat.detimage import strips
from onecat.io import sibling
from onecat.matched import _inverse_survival
from onecat.noise import NoiseFactors, _negative_half_sigma, background_corrected, rescaled_rms
from onecat.significance import gaussian_kernel, kernel_norm, smooth

log = logging.getLogger(__name__)

MIN_SIGMA_PIXELS = 1000        # fewer sampled pixels with data: the band's s_b is the white-noise value ||K||


@functools.cache
def chi_moments(n: int, positive: bool = True) -> tuple[float, float]:
    """(E[chi], E[chi^2]) of chi = sqrt(sum of n squared unit normals); positive: of sqrt(sum of max(z, 0)^2), a
    binomial mixture over the number of positive terms."""
    if not positive:
        return float(chi_dist.mean(n)), float(n)
    w = binom.pmf(np.arange(1, n + 1), n, 0.5)
    return float(sum(wj * chi_dist.mean(j) for j, wj in enumerate(w, start=1))), n / 2.0


def smoothed_snr(scis: Sequence[np.ndarray], rmss: Sequence[np.ndarray], kernel: np.ndarray) -> list[np.ndarray]:
    """y_b = kernel * (sci_b / rms_b) for every band (float32; -inf without data, rms not finite)."""
    out = []
    for s, r in zip(scis, rmss, strict=True):
        ok = np.isfinite(r)
        out.append(smooth(np.where(ok, s / np.where(ok, r, 1.0), -np.inf), kernel, separable=True))
    return out


def chi2_significance(chi2: np.ndarray, n: int, positive: bool = True) -> np.ndarray:
    """Unit-normal significance of chi2 for n bands on independent unit-normal noise: Phi^-1 of its exact noise
    distribution (positive: Lang & Hogg 2026 Eq. 41; an all-negative pixel, chi2 = 0, gets the mid-point of the atom)."""
    x = np.asarray(chi2, np.float64)
    if positive:
        k = np.arange(1, n + 1)
        logw = np.log(binom.pmf(k, n, 0.5))
        log_sf = logsumexp(logw[:, None] + chi2_dist.logsf(x.ravel()[None, :], k[:, None]), axis=0).reshape(x.shape)
        log_sf = np.where(x > 0, log_sf, np.log1p(-0.5 ** (n + 1)))
    else:
        log_sf = chi2_dist.logsf(x, n)
    return _inverse_survival(log_sf)


def chi_mean(z: Sequence[np.ndarray], positive: bool = True, scale: str = "moments") -> tuple[np.ndarray, np.ndarray]:
    """C of the normalized smoothed S/N images z_b (-inf or NaN without data), and the number of bands with data.
    scale: "moments" ((sqrt(chi2) - mu_n) / sd_n) or "exact" (chi2_significance).

    Returns:
        (C, n): float32 (0 where no band has data) and int16.
    """
    chi2 = np.zeros(np.shape(z[0]), np.float64)
    n = np.zeros(np.shape(z[0]), np.int16)
    for zb in z:
        ok = np.isfinite(zb)
        v = np.where(ok, np.maximum(zb, 0.0) if positive else zb, 0.0)
        chi2 += v * v
        n += ok
    if scale == "exact":
        c = np.zeros(chi2.shape, np.float64)
        for k in np.unique(n[n > 0]):
            c[n == k] = chi2_significance(chi2[n == k], int(k), positive)
        return c.astype(np.float32), n
    if scale != "moments":
        raise ValueError(f"scale must be 'moments' or 'exact', not {scale!r}")
    mu, sd = np.zeros(chi2.shape), np.ones(chi2.shape)
    for k in np.unique(n[n > 0]):
        m1, m2 = chi_moments(int(k), positive)
        mu[n == k], sd[n == k] = m1, np.sqrt(m2 - m1 ** 2)
    return np.where(n > 0, (np.sqrt(chi2) - mu) / sd, 0.0).astype(np.float32), n


def band_sigmas(bands: Bands, noise: Sequence[NoiseFactors], kernel: np.ndarray, cfg: DetectConfig) -> np.ndarray:
    """s_b of every band: the width of a zero-mean Gaussian fitted to the negative half of the histogram of y_b
    (sources are positive), on a grid of every step-th pixel with data. Pixel correlations (drizzling, PSF matching)
    make it larger than the white-noise value ||K||, which is used for a band with too few pixels."""
    ny, nx = bands.shape
    step = max(3, int(np.sqrt(ny * nx / cfg.grid_pixels)))
    samples: list[list[np.ndarray]] = [[] for _ in bands.names]
    for out, inner, scis, rmss in strips(bands, noise, cfg.strip_rows, kernel, 1.0):
        rows = np.arange(out.start, out.stop) % step == 0
        for i, y in enumerate(smoothed_snr(scis, rmss, kernel)):
            v = y[inner][rows, ::step]
            samples[i].append(v[np.isfinite(v)])
    white = kernel_norm(kernel)
    sigmas = []
    for b, parts in zip(bands.names, samples, strict=True):
        v = np.concatenate(parts)
        if v.size < MIN_SIGMA_PIXELS:
            log.warning("%s: %d sampled pixels with data, s_b set to the white-noise value %.4f", b, v.size, white)
            sigmas.append(white)
        else:
            sigmas.append(_negative_half_sigma(v))
    return np.array(sigmas)


@dataclass
class ChiMeanImage:
    """A chi-mean detection image and what is needed to rebuild it on other pixels of the same bands.

    Attributes:
        image: C (float32; 0 without data).
        bands: band names.
        noise: noise factors per band (weight-map rms times a factor per weight region).
        sigmas: s_b, the noise of each band's smoothed S/N image.
        kernel_fwhm: FWHM (px) of the smoothing kernel.
        thresh: SEP threshold on C (no filter).
        positive: only positive S/N counts.
        scale: "moments" (zero mean, unit scatter) or "exact" (significance under the exact noise distribution).
    """

    image: np.ndarray
    bands: list[str]
    noise: list[NoiseFactors]
    sigmas: np.ndarray
    kernel_fwhm: float
    thresh: float
    positive: bool = True
    scale: str = "moments"

    @classmethod
    def build(cls, bands: Bands, cfg: DetectConfig = DetectConfig(), positive: bool = True, negate: bool = False,
              like: ChiMeanImage | None = None, noise: Sequence[NoiseFactors] | None = None,
              scale: str = "moments") -> ChiMeanImage:
        """Build C from `bands` (one grid; smoothing first, so the bands need not share a PSF).

        Args:
            cfg: kernel FWHM, threshold (thresh_sigma, on C), strips and sampling grid.
            positive: only positive S/N counts (default); False: the sign-blind chi-mean.
            negate: build from the negated science images (purity test; needs like=).
            like: reuse the noise factors, s_b, kernel, threshold and `positive` of this image (negated, injected or
                simulated images).
            noise: noise factors per band (e.g. DetectionImage.noise); default: the weight-map rms as it is.
            scale: "moments" or "exact" (see chi_mean); like= reuses its scale.
        """
        if negate and like is None:
            raise ValueError("a negated build reuses the data image's s_b: pass like=<data ChiMeanImage>")
        if like is not None:
            if like.bands != bands.names:
                raise ValueError("like= must have the same bands")
            noise, sigmas, fwhm, thresh, positive = like.noise, like.sigmas, like.kernel_fwhm, like.thresh, like.positive
            scale = like.scale
            kernel = gaussian_kernel(fwhm)
        else:
            noise = list(noise) if noise is not None else [NoiseFactors(np.array([]), np.array([1.0])) for _ in bands.names]
            fwhm, thresh = float(cfg.kernel_fwhm), float(cfg.thresh_sigma)
            kernel = gaussian_kernel(fwhm)
            sigmas = band_sigmas(bands, noise, kernel, cfg)
            log.info("chi-mean (%s): s_b / ||K|| per band %s", "positive" if positive else "sign-blind",
                     {b: round(float(s / kernel_norm(kernel)), 3) for b, s in zip(bands.names, sigmas, strict=True)})
        image = np.zeros(bands.shape, np.float32)
        for out, inner, scis, rmss in strips(bands, noise, cfg.strip_rows, kernel, -1.0 if negate else 1.0):
            z = [y[inner] / s for y, s in zip(smoothed_snr(scis, rmss, kernel), sigmas, strict=True)]
            image[out] = chi_mean(z, positive, scale)[0]
        return cls(image=image, bands=list(bands.names), noise=list(noise), sigmas=np.asarray(sigmas, float),
                   kernel_fwhm=fwhm, thresh=thresh, positive=positive, scale=scale)

    def rms(self, whts: Sequence[np.ndarray], regions: Sequence[np.ndarray | None] | None = None) -> list[np.ndarray]:
        """Per-pixel rms of every band from its weights, with this image's noise factors (inf without data); noise
        factors per exposure region need each band's region map on the same pixels (`regions`)."""
        regions = [None] * len(whts) if regions is None else regions
        return [rescaled_rms(w, nf, r) for w, nf, r in zip(whts, self.noise, regions, strict=True)]

    def window(self, scis: Sequence[np.ndarray], whts: Sequence[np.ndarray],
               regions: Sequence[np.ndarray | None] | None = None) -> np.ndarray:
        """C of in-memory science and weight arrays of the same bands (a window of the data, with or without an added
        source); equal to the full image farther than the kernel half-width from the window edge."""
        kernel = gaussian_kernel(self.kernel_fwhm)
        regions = [None] * len(whts) if regions is None else regions
        scis = [background_corrected(s, nf, r, w) for s, nf, r, w in zip(scis, self.noise, regions, whts, strict=True)]
        y = smoothed_snr(scis, self.rms(whts, regions), kernel)
        return chi_mean([yb / s for yb, s in zip(y, self.sigmas, strict=True)], self.positive, self.scale)[0]

    def write(self, path: str | Path, header: fits.Header | None = None) -> None:
        """Write C at `path` (.fits) and <name>_meta.json next to it; `header` (e.g. the WCS) is copied in."""
        from onecat import __version__

        head = fits.Header() if header is None else header.copy()
        head["ONECAT"] = (__version__, "onecat version")
        head["DETTHR"] = (round(self.thresh, 4), "SEP threshold on this image (no filter)")
        head["KERNFWHM"] = (self.kernel_fwhm, "Gaussian smoothing FWHM (px), every band")
        head["CHIPOS"] = (self.positive, "only positive S/N counts")
        fits.PrimaryHDU(self.image, head).writeto(path, overwrite=True)
        meta = {"onecat": __version__, "kind": "chi_mean", "positive": self.positive, "scale": self.scale,
                "bands": self.bands,
                "kernel_fwhm": self.kernel_fwhm, "thresh": self.thresh, "sigmas": [float(s) for s in self.sigmas],
                "noise": [{"thresholds": nf.thresholds.tolist(), "factors": nf.factors.tolist()} for nf in self.noise]}
        sibling(path, "_meta.json").write_text(json.dumps(meta, indent=1))

    @classmethod
    def read(cls, path: str | Path, memmap: bool = True) -> ChiMeanImage:
        """The image written by `write`."""
        meta = json.loads(sibling(path, "_meta.json").read_text())
        if meta.get("kind") != "chi_mean":
            raise ValueError(f"{path}: its meta file does not describe a chi-mean image")
        return cls(image=fits.getdata(path, memmap=memmap), bands=meta["bands"],
                   noise=[NoiseFactors(np.array(n["thresholds"]), np.array(n["factors"])) for n in meta["noise"]],
                   sigmas=np.array(meta["sigmas"]), kernel_fwhm=meta["kernel_fwhm"], thresh=meta["thresh"],
                   positive=meta["positive"], scale=meta.get("scale", "moments"))
