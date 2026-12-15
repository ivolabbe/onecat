"""Matched-filter detection maps per band, combined over SED templates (Lang & Hogg 2026, AJ 171, 231).

Each band b is correlated with its own unit-sum kernel K_b, the expected profile of a source in that band (the PSF of
the band convolved with the source, or one Gaussian for every band), with every pixel weighted by its inverse variance:

    N_b = K_b * (sci_b / rms_b^2)          W_b = K_b^2 * (1 / rms_b^2)

N_b / W_b is the maximum-likelihood flux of a source with that profile centered on the pixel and 1 / sqrt(W_b) its
error (Lang & Hogg Eqs. 2 and 5, here with a noise that varies from pixel to pixel). For an SED template t (relative
flux per band) the bands combine into one flux and its S/N (Eqs. 26 and 27):

    A = sum_b t_b N_b        B = sum_b t_b^2 W_b        F = A / B        S = A / sqrt(V)

with V = B for independent bands, or V = sum_bc t_b t_c R_bc sqrt(W_b W_c) with R the correlation matrix of the
smoothed band noise (band_correlation). S has unit variance at every pixel, depth steps, gaps and image edges included,
and is linear in the science images, so an injected source can be added band by band. Each band keeps its own PSF:
bands of very different resolution (NIRCam, MIRI) combine without PSF matching.

The templates combine per pixel through one term per template and a statistic over the bank:

    union      term_k = S_k                          statistic: max_k term_k
    weighted   term_k = ln w_k + S_k |S_k| / 2       statistic: max_k term_k
    bayes      term_k = ln w_k + ln BF_k             statistic: ln sum_k exp(term_k)

w_k are the prior weights of the templates (Template.prior, normalized to sum 1). "weighted" is the union with a
threshold per template that rises with its prior rarity: template k alone passes the statistic threshold T at
S_k = sqrt(2 (T - ln w_k)). BF_k is the Bayes factor of a source with SED k against noise, marginalized over its flux
with the exponential prior p(F) = exp(-F / F0_k) / F0_k (Eq. 38, written in the S/N of the template):

    ln BF_k = ln beta_k + ln Phi(S_k - beta_k) - ln phi(S_k - beta_k)        beta_k = sigma_F,k / F0_k

sigma_F,k = sqrt(V_k) / B_k is the flux error of the template at the pixel. F0_k is flux_snr times the median of
sigma_F,k over the image: the prior expects every template at the same S/N at the median depth, whatever the
normalization of its weights (the scale problem of Lang & Hogg Fig. 4).

The statistic is mapped to a unit-normal significance G = Phi^-1(F_0(statistic)), with F_0 its distribution on
Gaussian noise pooled over the pixels of the image (NullTable): a Monte Carlo of the band noise at sampled pixels for the
body, and beyond a survival of 1e-3 the union bound sum_k P(term_k > statistic), scaled to the Monte Carlo at that
point. On noise G is unit normal over the image; the catalog at a threshold on G does not depend on this mapping,
which is monotonic, but SEP's deblending and the meaning of the threshold in sigma do.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import oaconvolve
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri

from onecat.parallel import thread_map, threads_for
from onecat.significance import gaussian_kernel, separable_factor

log = logging.getLogger(__name__)

COMBINES = ("union", "weighted", "bayes")
HALF_LOG_2PI = 0.5 * np.log(2.0 * np.pi)


FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


def correlate(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """The image correlated with the kernel, zero outside the image, same shape (float32).

    A kernel that factors into outer(k1, k1) (a circular Gaussian) is applied as two 1-D passes; any other kernel by
    overlap-add FFT convolution with the flipped kernel. Kernels must have odd sizes (centered)."""
    k = np.asarray(kernel, np.float64)
    if k.ndim != 2 or k.shape[0] % 2 == 0 or k.shape[1] % 2 == 0:
        raise ValueError(f"kernel shape {k.shape}: need a 2-D kernel with odd sizes")
    img = np.asarray(image, np.float32)
    k1 = separable_factor(k)
    if k1 is not None:
        k1 = k1[::-1].astype(np.float32)
        return convolve1d(convolve1d(img, k1, axis=0, mode="constant"), k1, axis=1, mode="constant")
    return oaconvolve(img, k[::-1, ::-1].astype(np.float32), mode="same").astype(np.float32)


def band_maps(scis: Sequence[np.ndarray], rmss: Sequence[np.ndarray], kernels: Sequence[np.ndarray]
              ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """(N_b, W_b, ok_b) for every band: the correlated inverse-variance-weighted science, the correlated inverse
    variance with the squared kernel, and where the band has data (rms finite). float32; zero without data. Bands in
    threads (onecat.parallel) from THREAD_PIXELS pixels up."""
    if not (len(scis) == len(rmss) == len(kernels)):
        raise ValueError("scis, rmss and kernels must have the same length")

    def one(i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s, r, k = scis[i], rmss[i], kernels[i]
        ok = np.isfinite(r) & np.isfinite(s)
        iv = np.where(ok, 1.0 / np.where(ok, r, 1.0) ** 2, 0.0).astype(np.float32)
        return correlate(np.where(ok, s, 0.0) * iv, k), np.maximum(correlate(iv, np.square(k)), 0.0), ok

    out = list(thread_map(one, range(len(scis)), threads_for(np.shape(scis[0]))))
    return [m[0] for m in out], [m[1] for m in out], [m[2] for m in out]


def template_snr(n_maps: Sequence[np.ndarray], w_maps: Sequence[np.ndarray], oks: Sequence[np.ndarray],
                 t: np.ndarray, corr: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(S, F, sigma_F) of one template: its S/N (-inf where no band of the template has data at the pixel), its
    maximum-likelihood flux and the flux error (NaN there), float32. corr: band correlation matrix R or None."""
    t = np.asarray(t, np.float32)
    a = np.zeros(np.shape(n_maps[0]), np.float32)
    b = np.zeros_like(a)
    has = np.zeros(a.shape, bool)
    use = np.flatnonzero(t != 0)
    for i in use:
        a += t[i] * n_maps[i]
        b += t[i] * t[i] * w_maps[i]
        has |= oks[i]
    v = b.copy()
    if corr is not None:
        for ii, i in enumerate(use):
            for j in use[ii + 1:]:
                if corr[i, j] != 0:
                    v += np.float32(2.0 * t[i] * t[j] * corr[i, j]) * np.sqrt(w_maps[i] * w_maps[j])
    good = has & (v > 0) & (b > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(good, a / np.sqrt(np.where(good, v, 1.0)), -np.inf)
        f = np.where(good, a / np.where(good, b, 1.0), np.nan)
        sig = np.where(good, np.sqrt(np.where(good, v, 1.0)) / np.where(good, b, 1.0), np.nan)
    return s, f, sig


def log_bayes_factor(s: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """ln BF of a source against noise at template S/N s, with the exponential flux prior of scale sigma_F / beta:
    ln beta + ln Phi(s - beta) - ln phi(s - beta). -inf where s is -inf."""
    s = np.asarray(s, np.float64)
    beta = np.asarray(beta, np.float64)
    fin = np.isfinite(s) & np.isfinite(beta) & (beta > 0)
    x = np.where(fin, s - np.where(fin, beta, 1.0), 0.0)
    out = np.log(np.where(fin, beta, 1.0)) + log_ndtr(x) + 0.5 * x * x + HALF_LOG_2PI
    return np.where(fin, out, -np.inf)


def template_term(s: np.ndarray, combine: str, logw: float | np.ndarray = 0.0,
                  beta: np.ndarray | None = None) -> np.ndarray:
    """term_k of one template (see the module docstring); -inf where s is -inf. union: s as given; weighted and
    bayes: float64."""
    if combine == "union":
        return np.asarray(s)
    s = np.asarray(s, np.float64)
    fin = np.isfinite(s)
    if combine == "weighted":
        sf = np.where(fin, s, 0.0)
        return np.where(fin, logw + 0.5 * sf * np.abs(sf), -np.inf)
    if combine == "bayes":
        return logw + log_bayes_factor(s, beta)
    raise ValueError(f"combine must be one of {COMBINES}, not {combine!r}")


def invert_term(lam: float, combine: str, logw: np.ndarray, beta: np.ndarray | None = None,
                n_iter: int = 12) -> np.ndarray:
    """The S/N at which term_k reaches lam, for arrays of ln w_k (and beta_k): the per-template threshold."""
    logw = np.asarray(logw, np.float64)
    if combine == "union":
        return np.full(np.broadcast(logw, beta if beta is not None else 0.0).shape, float(lam))
    if combine == "weighted":
        u = lam - logw
        return np.sign(u) * np.sqrt(2.0 * np.abs(u))
    beta = np.asarray(beta, np.float64)
    c = lam - logw - np.log(beta) - HALF_LOG_2PI                 # asymptote: (s - beta)^2 / 2 = c for large s
    s = beta + np.where(c > 0, np.sqrt(2.0 * np.maximum(c, 0.0)), 0.0)
    for _ in range(n_iter):                                       # Newton on ln w + ln BF(s) - lam (increasing in s)
        x = s - beta
        f = logw + log_bayes_factor(s, beta) - lam
        mills = np.exp(-0.5 * x * x - HALF_LOG_2PI - log_ndtr(x))
        s = s - np.clip(f / (x + mills), -5.0, 5.0)
    return s


@dataclass(frozen=True)
class NullTable:
    """G as a monotonic function of the statistic: G = Phi^-1(F_0(statistic)) on a grid (stat increasing)."""

    stat: np.ndarray
    g: np.ndarray

    def to_sigma(self, x: np.ndarray | float) -> np.ndarray:
        """G of statistic values (float32; 0 where the statistic is not finite, i.e. without data). Linear in the
        statistic beyond the grid with the slope of its last step."""
        x = np.asarray(x, np.float64)
        fin = np.isfinite(x)
        xf = np.where(fin, x, self.stat[0])
        g = np.interp(xf, self.stat, self.g)
        slope = (self.g[-1] - self.g[-2]) / (self.stat[-1] - self.stat[-2])
        g = np.where(xf > self.stat[-1], self.g[-1] + slope * (xf - self.stat[-1]), g)
        return np.where(fin, g, 0.0).astype(np.float32)

    def from_sigma(self, g: float) -> float:
        """The statistic at significance g (the threshold on the statistic for a threshold on G)."""
        if g > self.g[-1]:
            slope = (self.g[-1] - self.g[-2]) / (self.stat[-1] - self.stat[-2])
            return float(self.stat[-1] + (g - self.g[-1]) / slope)
        return float(np.interp(g, self.g, self.stat))


def _inverse_survival(log_sf: np.ndarray) -> np.ndarray:
    """G with P(Z > G) = exp(log_sf), for log survivals down to any depth (asymptotic form below exp underflow)."""
    log_sf = np.asarray(log_sf, np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        g = -ndtri(np.exp(np.maximum(log_sf, -700.0)))
        y = np.maximum(-log_sf, 10.0)
        far = np.sqrt(2.0 * y - np.log(4.0 * np.pi * y))
    return np.where(log_sf < -700.0, far, g)


def unit_vectors(a: np.ndarray, corr: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For template vectors a = t sqrt(W) at sample pixels (P, K, N): the unit rows u = a / sqrt(V), V = a R a, and the
    flux error sigma_F = sqrt(V) / B (P, K; NaN without data)."""
    r = np.eye(a.shape[2]) if corr is None else np.asarray(corr, float)
    v = np.einsum("pkn,nm,pkm->pk", a, r, a)
    b = (a * a).sum(axis=2)
    good = (v > 0) & (b > 0)
    u = np.where(good[:, :, None], a / np.sqrt(np.where(good, v, 1.0))[:, :, None], 0.0)
    sig = np.where(good, np.sqrt(np.where(good, v, 1.0)) / np.where(good, b, 1.0), np.nan)
    return u, sig, good


def null_table(a: np.ndarray, combine: str, logw: np.ndarray, flux_scale: np.ndarray | None = None,
               corr: np.ndarray | None = None, n_draws: int = 500, junction: float = 1e-3, seed: int = 0,
               chunk: int = 64) -> NullTable:
    """The distribution of the statistic on Gaussian noise, pooled over sample pixels, as a G table.

    Args:
        a: (P, K, N) template vectors t_k sqrt(W_b) at P sample pixels (0 where a band has no data).
        combine: union, weighted or bayes.
        logw: (K,) ln of the normalized prior weights.
        flux_scale: (K,) F0_k (bayes).
        corr: band correlation matrix (N, N) of the smoothed noise, or None (independent bands).
        n_draws: noise draws per pixel (P * n_draws samples; the junction needs at least ~1000 above it).
        junction: survival below which the scaled union bound replaces the Monte Carlo.
    """
    rng = np.random.default_rng(seed)
    u, sig, good = unit_vectors(np.asarray(a, np.float64), corr)
    keep = good.any(axis=1)
    u, sig, good = u[keep], sig[keep], good[keep]
    n_pix, _, nb = u.shape
    logw = np.asarray(logw, np.float64)
    beta = None if combine != "bayes" else np.where(good, sig, 1.0) / np.asarray(flux_scale, float)[None, :]
    chol = np.linalg.cholesky(np.eye(nb) if corr is None else np.asarray(corr, float) + 1e-9 * np.eye(nb))
    stats = []
    for p0 in range(0, n_pix, chunk):
        sl = slice(p0, p0 + chunk)
        y = rng.standard_normal((u[sl].shape[0], n_draws, nb)) @ chol.T
        s = np.einsum("pkn,pmn->pmk", u[sl], y)
        s = np.where(good[sl][:, None, :], s, -np.inf)
        t = template_term(s, combine, logw[None, None, :], None if beta is None else beta[sl][:, None, :])
        stats.append((logsumexp(t, axis=2) if combine == "bayes" else t.max(axis=2)).ravel())
    st = np.sort(np.concatenate(stats))
    st = st[np.isfinite(st)]
    n = st.size
    if n * junction < 200:
        raise ValueError(f"{n} noise samples: too few for a junction at survival {junction}")
    g_body = np.linspace(max(-5.0, float(ndtri(5.0 / n))), float(-ndtri(junction)), 400)
    s_body = np.quantile(st, ndtr(g_body))
    lam_j = s_body[-1]

    tail = rng.choice(n_pix, size=min(n_pix, 1000), replace=False)       # the union bound on a subset of pixels
    good_t, beta_t = good[tail], None if beta is None else beta[tail]

    def log_tail(lam: float) -> float:
        thr = invert_term(lam, combine, logw[None, :], beta_t)
        lsf = np.where(good_t, log_ndtr(-thr), -np.inf)
        return float(logsumexp(lsf) - np.log(len(tail)))

    log_c = np.log(junction) - log_tail(lam_j)
    ref = int(np.argmax(logw))
    beta_ref = None if beta is None else float(np.median(beta[good[:, ref], ref]))
    s_j = float(invert_term(lam_j, combine, np.array([logw[ref]]), None if beta is None else np.array([beta_ref]))[0])
    s_grid = np.geomspace(max(s_j, 0.5), 1e4, 240)[1:]
    lam_grid = template_term(s_grid, combine, logw[ref], None if beta is None else np.full(s_grid.shape, beta_ref))
    lam_grid = lam_grid[lam_grid > lam_j]
    g_tail = _inverse_survival(np.array([log_c + log_tail(x) for x in lam_grid]))
    stat = np.concatenate([s_body, lam_grid])
    g = np.concatenate([g_body, g_tail])
    stat, idx = np.unique(stat, return_index=True)               # strictly increasing statistic
    g = np.maximum.accumulate(g[idx])
    g = g + 1e-9 * np.arange(g.size)                             # strictly increasing G (from_sigma)
    log.debug("null table (%s): %d samples over %d pixels, junction at statistic %.3f, union-bound scale %.3f",
              combine, n, n_pix, lam_j, np.exp(log_c))
    return NullTable(stat=stat, g=g)


def statistic(n_maps: Sequence[np.ndarray], w_maps: Sequence[np.ndarray], oks: Sequence[np.ndarray],
              weights: np.ndarray, combine: str = "union", logw: np.ndarray | None = None,
              flux_scale: np.ndarray | None = None, corr: np.ndarray | None = None, thresh: float | None = None,
              inner: tuple[slice, slice] | slice = slice(None)
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The statistic over the bank, the winning template (largest term), its S/N and the flag bits.

    Args:
        n_maps, w_maps, oks: band_maps of the bands.
        weights: (K, N) template weights.
        combine: union, weighted or bayes.
        logw: (K,) ln prior weights (normalized); default equal weights.
        flux_scale: (K,) F0_k (bayes).
        corr: band correlation matrix or None.
        thresh: threshold on the S/N for the flag bits (bit k where S_k >= thresh, whichever combination: a bit
            means the same in every run); None: no bits.
        inner: the part of the maps to return (strips drop their margins).

    Returns:
        (stat float32 for union, float64 otherwise (-inf without data), kmax int16 (-1), smax float32 (-inf), bits
        int32 or int64).
    """
    weights = np.atleast_2d(np.asarray(weights, float))
    n_t = len(weights)
    if n_t > 64:
        raise ValueError("the flag map holds at most 64 templates")
    if combine not in COMBINES:
        raise ValueError(f"combine must be one of {COMBINES}, not {combine!r}")
    logw = np.full(n_t, -np.log(n_t)) if logw is None else np.asarray(logw, float)
    nm = [m[inner] for m in n_maps]
    wm = [m[inner] for m in w_maps]
    om = [m[inner] for m in oks]
    shape = nm[0].shape
    stat = np.full(shape, -np.inf, np.float32)          # union: float32; weighted, bayes: float64 from their terms
    best = np.full(shape, -np.inf, np.float32)
    kmax = np.full(shape, -1, np.int16)
    smax = np.full(shape, -np.inf, np.float32)
    dtype = np.int32 if n_t <= 32 else np.int64
    bits = np.zeros(shape, dtype)
    snrs = thread_map(lambda t: template_snr(nm, wm, om, t, corr), weights, threads_for(shape))  # reduced in order
    for k, (s, _, sig) in enumerate(snrs):
        beta = None if combine != "bayes" else sig / flux_scale[k]
        term = template_term(s, combine, logw[k], beta)
        better = term > best
        best = np.where(better, term, best)
        kmax = np.where(better, k, kmax).astype(np.int16)
        smax = np.where(better, s, smax).astype(np.float32)
        stat = np.logaddexp(stat, term) if combine == "bayes" else best
        if thresh is not None:
            bits |= (s >= thresh).astype(dtype) << dtype(k)
    return stat, kmax, smax, bits


def band_correlation(n_maps: Sequence[np.ndarray], w_maps: Sequence[np.ndarray], oks: Sequence[np.ndarray],
                     mask: np.ndarray | None = None, clip: float = 4.0, step: int = 2) -> np.ndarray:
    """R: the correlation matrix of the smoothed unit-variance band maps y_b = N_b / sqrt(W_b) on blank sky.

    Args:
        mask: True on blank sky (e.g. outside a grown segmentation map); None: every pixel. Sources raise the
            correlation of every band pair: mask them.
        clip: pixels where any band has |y_b| above clip are left out (residual sources and artifacts).
        step: every step-th row and column (the smoothed maps are correlated over the kernel width).

    Returns:
        (N, N) correlation matrix; pairs with fewer than 1000 common pixels get 0 (1 on the diagonal).
    """
    nb = len(n_maps)
    sel = (slice(None, None, step), slice(None, None, step))
    ys = []
    for nmap, wmap, ok in zip(n_maps, w_maps, oks, strict=True):
        w = wmap[sel]
        good = ok[sel] & (w > 0)
        ys.append(np.where(good, nmap[sel] / np.sqrt(np.where(good, w, 1.0)), np.nan))
    y = np.array(ys).reshape(nb, -1)
    keep = np.ones(y.shape[1], bool) if mask is None else np.asarray(mask)[sel].ravel()
    return correlation_matrix(y[:, keep], clip)


def correlation_matrix(y: np.ndarray, clip: float = 4.0, min_pixels: int = 1000) -> np.ndarray:
    """Correlation matrix of unit-variance band samples y (N, M; NaN without data), leaving out samples where any band
    exceeds clip in absolute value; pairs with fewer than min_pixels common samples get 0 (1 on the diagonal)."""
    y = np.asarray(y, np.float64)
    nb = len(y)
    y = y[:, ~np.any(np.abs(y) > clip, axis=0, where=np.isfinite(y))]
    r = np.eye(nb)
    for i in range(nb):
        for j in range(i + 1, nb):
            both = np.isfinite(y[i]) & np.isfinite(y[j])
            if both.sum() < min_pixels:
                continue
            r[i, j] = r[j, i] = float(np.corrcoef(y[i, both], y[j, both])[0, 1])
    return r


def flux_scales(a: np.ndarray, corr: np.ndarray | None, flux_snr: float) -> np.ndarray:
    """F0_k = flux_snr x the median flux error sigma_F,k over the sample pixels (bayes flux prior), (K,)."""
    _, sig, good = unit_vectors(np.asarray(a, np.float64), corr)
    return flux_snr * np.nanmedian(np.where(good, sig, np.nan), axis=0)


def effective_templates_vectors(a: np.ndarray, corr: np.ndarray | None = None, n_draws: int = 64, seed: int = 0
                                ) -> float:
    """K_eff (onecat.significance) for the exact filter: the median maximum of the template S/N on noise drawn with
    the band correlations, at the sample pixels' template vectors a = t sqrt(W) (P, K, N)."""
    from onecat.significance import effective_templates

    rng = np.random.default_rng(seed)
    u, _, good = unit_vectors(np.asarray(a, np.float64), corr)
    nb = u.shape[2]
    chol = np.linalg.cholesky(np.eye(nb) if corr is None else np.asarray(corr, float) + 1e-9 * np.eye(nb))
    y = rng.standard_normal((u.shape[0], n_draws, nb)) @ chol.T
    s = np.where(good[:, None, :], np.einsum("pkn,pmn->pmk", u, y), -np.inf)
    smax = s.max(axis=2)
    return effective_templates(smax[np.isfinite(smax)])


def gaussian_kernels(n_bands: int, fwhm: float) -> list[np.ndarray]:
    """One unit-sum Gaussian of the given FWHM (px) for every band (PSF differences ignored)."""
    k = gaussian_kernel(fwhm).astype(np.float64)
    return [k / k.sum()] * n_bands


def profile_kernels(psfs: Sequence[np.ndarray], profile: np.ndarray | None = None, size: int | None = None
                    ) -> list[np.ndarray]:
    """K_b = PSF_b convolved with the source profile (None: point sources), unit sum, cut to size x size px (odd;
    default the PSF size)."""
    from scipy.signal import fftconvolve

    out = []
    for p in psfs:
        k = np.asarray(p, np.float64)
        if profile is not None:
            k = fftconvolve(k, np.asarray(profile, np.float64), mode="same")
        n = size or k.shape[0]
        if n % 2 == 0:
            n -= 1
        cy, cx = k.shape[0] // 2, k.shape[1] // 2
        h = n // 2
        k = k[cy - h:cy + h + 1, cx - h:cx + h + 1]
        out.append(k / k.sum())
    return out


def source_kernels(psfs: Sequence[np.ndarray], re_pix: float, n: float = 1.0, size: int | None = None
                   ) -> list[np.ndarray]:
    """K_b = PSF_b convolved with a circular Sersic source of half-light radius re_pix and index n (re_pix = 0: the
    PSF), rendered with the pixel integration of the injections (inject.render_source); unit sum, size x size px
    (odd; default the PSF size). The matched filter of that source in band b."""
    from onecat.inject.render import render_source

    out = []
    for p in psfs:
        p = np.asarray(p, np.float64)
        c = p.shape[0] // 2
        out.append(render_source(p, p.shape, c, c, re_pix, n))
    return profile_kernels(out, None, size)


def effective_fwhm(kernel: np.ndarray) -> tuple[float, float]:
    """(FWHM in px, overlap) of the circular Gaussian closest to the kernel: the one with the largest overlap

        sum(K g) / (|K| |g|)

    which is the S/N a source of profile K keeps in white noise when the Gaussian is the filter in place of K."""
    from scipy.optimize import minimize_scalar

    k = np.asarray(kernel, np.float64)
    yy, xx = np.indices(k.shape)
    r2 = (yy - k.shape[0] // 2) ** 2 + (xx - k.shape[1] // 2) ** 2
    norm = np.sqrt((k ** 2).sum())

    def loss(fwhm: float) -> float:
        g = np.exp(-r2 / (2 * (fwhm / FWHM_PER_SIGMA) ** 2))
        return -float((k * g).sum() / (norm * np.sqrt((g ** 2).sum())))

    res = minimize_scalar(loss, bounds=(0.5, k.shape[0] / 2), method="bounded", options={"xatol": 1e-4})
    return float(res.x), float(-res.fun)


def gaussian_overlap(kernel: np.ndarray, fwhm: float) -> float:
    """Overlap of the kernel with the circular Gaussian of the given FWHM (px); see effective_fwhm."""
    k = np.asarray(kernel, np.float64)
    yy, xx = np.indices(k.shape)
    g = np.exp(-((yy - k.shape[0] // 2) ** 2 + (xx - k.shape[1] // 2) ** 2) / (2 * (fwhm / FWHM_PER_SIGMA) ** 2))
    return float((k * g).sum() / np.sqrt((k ** 2).sum() * (g ** 2).sum()))
