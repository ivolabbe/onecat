"""Loss of the release chi-mean (square the unsmoothed pixels, then SEP's filter) against the ideal chi-mean (smooth
each band, then square), per pixel, for N bands at a one-sided `t` sigma false-alarm rate. A source of total matched
S/N lam has per-pixel S/N lam p(x)/||p|| in quadrature over the bands (p: the PSF-convolved profile, unit sum), so the
release image's mean at the source is sum_x K(x) E[chi_norm(x)] / ||K|| (K: SEP's filter kernel; chi_norm: the
noncentral chi of N dof, rescaled to zero mean and unit variance in noise). Its noise is close to Gaussian after the
filter; the threshold carries a Cornish-Fisher skewness correction. SED-independent for a common PSF.
Usage: python release_chi.py  (prints the loss for UDS: 21 bands, 5 sigma, PSF FWHM 4 px + r_e 1.75 px exponential)."""
import numpy as np
from scipy import integrate, optimize, stats
from scipy.signal import fftconvolve


def gauss(n, fwhm):
    y, x = np.mgrid[:n, :n] - n // 2
    g = np.exp(-(x ** 2 + y ** 2) / (2 * (fwhm / 2.355) ** 2))
    return g / g.sum()


def profile(n=41, psf_fwhm=4.0, re=1.75):
    y, x = np.mgrid[:n, :n] - n // 2
    r = np.hypot(x, y)
    e = np.exp(-1.678 * r / re) if re > 0 else (r == 0).astype(float)
    p = fftconvolve(e / e.sum(), gauss(n, psf_fwhm), mode="same")
    return p / p.sum()


def chi_moments(n):
    return float(stats.chi.mean(n)), float(stats.chi.std(n)), float(stats.chi.stats(n, moments="s"))


def mean_chi(n, lam_pix):
    """E[sqrt(noncentral chi2(n, lam_pix^2))]."""
    if lam_pix < 1e-6:
        return stats.chi.mean(n)
    f = lambda x: np.sqrt(x) * stats.ncx2.pdf(x, n, lam_pix ** 2)
    hi = n + lam_pix ** 2 + 20 * np.sqrt(2 * (n + 2 * lam_pix ** 2))
    return integrate.quad(f, 0, hi, limit=200)[0]


def release_loss(n=21, t=5.0, psf_fwhm=4.0, re=1.75, kfwhm=3.5):
    p = profile(psf_fwhm=psf_fwhm, re=re)
    k = gauss(p.shape[0], kfwhm)
    mu, sd, skew = chi_moments(n)
    kn = np.sqrt((k ** 2).sum())
    g = skew * (k ** 3).sum() / kn ** 3                               # skewness of the filtered noise
    tf = t + (t ** 2 - 1) * g / 6                                       # Cornish-Fisher threshold
    c = p.shape[0] // 2
    w = k / kn
    pn = p / np.sqrt((p ** 2).sum())
    sel = w > 1e-4 * w.max()
    def filt_mean(lam):
        vals = np.array([(mean_chi(n, lam * pp) - mu) / sd for pp in pn[sel]])
        return float((w[sel] * vals).sum())
    lam_rel = optimize.brentq(lambda L: filt_mean(L) - tf, 0.5, 60)
    c2 = stats.chi2.isf(stats.norm.sf(t), n)
    lam_ideal = np.sqrt(optimize.brentq(lambda nc: stats.ncx2.median(n, nc) - c2, 1e-3, 3000))
    return lam_rel, lam_ideal, 2.5 * np.log10(lam_rel / lam_ideal), tf


if __name__ == "__main__":
    for re in (1.75, 0.0):
        for psf in (2.0, 4.0):
            lr, li, loss, tf = release_loss(psf_fwhm=psf, re=re)
            print(f"r_e {re} px, PSF FWHM {psf} px: release needs S/N {lr:.2f}, ideal {li:.2f}, loss {loss:.3f} mag (filtered threshold {tf:.2f})")
