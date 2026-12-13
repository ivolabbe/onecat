"""v22: exact-filter detection maps (onecat.matched; Lang & Hogg 2026, AJ 171, 231) in the injection driver.

Every method works on the native bands (no PSF matching) with the native per-pixel rms of the driver (v21 "rms x corr":
rms_b times kappa_n,b, MN["rms"]), the v19 bank, and G from the Monte Carlo null of its statistic:

    lang_union        one Gaussian (FWHM 3.5 px, the release kernel) for every band; union (maximum S/N) over the bank
    lang_weighted     the same maps; union with a threshold per template from its prior weight
    lang_bayes        the same maps; Bayesian mixture over the bank with an exponential flux prior (flux_snr = 1: scale
                      of one median flux error per template)
    lang_union_prof   kernels = the injected source profile in each band (the band's PSF convolved with the exponential
                      of r_e = MM_RE_ARCSEC), cut to 25 x 25 px: the matched filter of the injected sources; union
    lang_union_corr   lang_union with the band correlation matrix of the smoothed noise, measured on blank sky of the
                      data (outside the max-matched segmentation grown by 5 px)

Prior weights (weighted, bayes): the population mix (onecat PopulationMix, shares at 28 AB in F444W) assigned class by
class to the continuum template of the bank closest to the class SED (cosine of the template vectors t sqrt(W) at
the median depth), at least 1% each, scaled to 95% in total; the line templates share the other 5% equally (Lang &
Hogg 2026 gave their single-band filter 1-2%).
"""
from __future__ import annotations

import logging

import numpy as np

from onecat.inject.population import PopulationMix
from onecat.matched import (
    band_maps,
    correlate,
    correlation_matrix,
    flux_scales,
    gaussian_kernels,
    null_table,
    statistic,
)

log = logging.getLogger("inject")
METHODS = ("lang_union", "lang_weighted", "lang_bayes", "lang_union_prof", "lang_union_corr")
LABELS = {"lang_union": "SED union, exact filter", "lang_weighted": "Weighted SED union, exact filter",
          "lang_bayes": "SED Bayes, exact filter", "lang_union_prof": "SED union, exact filter, source-profile kernels",
          "lang_union_corr": "SED union, exact filter, band correlations"}
STRIP = 1024
LINE_SHARE, FLOOR, PRIOR_MAG = 0.05, 0.01, 28.0


def _trim(k: np.ndarray, size: int = 25) -> np.ndarray:
    c, h = k.shape[0] // 2, size // 2
    k = np.asarray(k, np.float64)[c - h:c + h + 1, c - h:c + h + 1]
    return k / k.sum()


def _strips(n_rows: int, margin: int):
    for y0 in range(0, n_rows, STRIP):
        y1 = min(n_rows, y0 + STRIP)
        r0, r1 = max(0, y0 - margin), min(n_rows, y1 + margin)
        yield slice(y0, y1), slice(r0, r1), slice(y0 - r0, y1 - r0)


def _sample_w(rms: list[np.ndarray], kernels: list[np.ndarray], n_pix: int = 4000) -> np.ndarray:
    """W_b (P, N) at up to n_pix pixels of a grid of every step-th pixel (about 1e6 grid pixels, as onecat) where some
    band has data."""
    step = max(3, int(np.sqrt(rms[0].size / 1e6)))
    w = []
    for r, k in zip(rms, kernels, strict=True):
        ok = np.isfinite(r)
        iv = np.where(ok, 1.0 / np.where(ok, r, 1.0) ** 2, 0.0).astype(np.float32)
        w.append(np.maximum(correlate(iv, np.square(k)), 0.0)[::step, ::step].ravel())
    w = np.array(w).T
    w = w[w.sum(axis=1) > 0]
    return w[np.random.default_rng(0).choice(len(w), size=min(len(w), n_pix), replace=False)]


def priors(weights: np.ndarray, names: list[str], bands: list[str], w_samples: np.ndarray) -> np.ndarray:
    """Prior weights of the bank from the population mix (module docstring), normalized to sum 1."""
    mix = PopulationMix.load()
    shares = mix.fractions(PRIOR_MAG)
    seds = mix.seds(bands)                                       # (classes, bands)
    w_med = np.median(w_samples, axis=0)                         # median W_b
    unit = lambda v: v / np.linalg.norm(v)
    cont = [i for i, n in enumerate(names) if not n.startswith("line_")]
    tvec = [unit(weights[i] * np.sqrt(w_med)) for i in cont]
    p = np.zeros(len(names))
    for share, sed in zip(shares, seds, strict=True):
        cos = [float(unit(sed * np.sqrt(w_med)) @ t) for t in tvec]
        p[cont[int(np.argmax(cos))]] += share * (1 - LINE_SHARE)
    p[cont] = np.maximum(p[cont], FLOOR)
    p[cont] *= (1 - LINE_SHARE) / p[cont].sum()
    lines = [i for i, n in enumerate(names) if n.startswith("line_")]
    p[lines] = LINE_SHARE / max(len(lines), 1)
    return p / p.sum()


def setup(scis: list[np.ndarray], rms: list[np.ndarray], weights: np.ndarray, names: list[str], bands: list[str],
          prof: dict[str, np.ndarray], sky: np.ndarray | None, draws: int = 500,
          prior: list[float] | None = None) -> dict:
    """Kernels, prior weights, flux prior, band correlations and null tables of the five methods, from the data.
    prior: the templates' prior weights from the bank file (v23: the measured prior, onecat.with_priors); None: the
    population-mix rule of v22 (priors)."""
    nb = len(bands)
    kern_g = gaussian_kernels(nb, 3.5)
    kern_p = [_trim(prof[b]) for b in bands]
    w_g, w_p = _sample_w(rms, kern_g), _sample_w(rms, kern_p)
    a_g = weights[None, :, :] * np.sqrt(w_g)[:, None, :]
    a_p = weights[None, :, :] * np.sqrt(w_p)[:, None, :]
    prior_rule = "bank file" if prior is not None else "population mix"
    prior = priors(weights, names, bands, w_g) if prior is None else np.asarray(prior, float) / np.sum(prior)
    logw = np.log(prior)
    eq = np.full(len(names), -np.log(len(names)))
    ys = []                                                      # blank-sky smoothed S/N samples for the correlations
    margin = max(k.shape[0] for k in kern_g) // 2
    for out, read, inner in _strips(rms[0].shape[0], margin):
        nm, wm, om = band_maps([s[read] for s in scis], [r[read] for r in rms], kern_g)
        sub = (slice(None, None, 4), slice(None, None, 4))
        blank = np.ones(nm[0][inner].shape, bool) if sky is None else sky[out]
        y = []
        for n_, w_, o_ in zip(nm, wm, om, strict=True):
            n_, w_, o_ = n_[inner], w_[inner], o_[inner]
            good = o_ & (w_ > 0) & blank
            y.append(np.where(good, n_ / np.sqrt(np.where(good, w_, 1.0)), np.nan)[sub].ravel())
        ys.append(np.array(y))
    corr = correlation_matrix(np.concatenate(ys, axis=1))
    fs = flux_scales(a_g, None, 1.0)
    lg = {"kern_g": kern_g, "kern_p": kern_p, "logw": logw, "eq": eq, "corr": corr, "flux_scale": fs,
          "weights": weights, "prior": prior, "names": names, "bands": bands, "prior_rule": prior_rule}
    lg["null"] = {"lang_union": null_table(a_g, "union", eq, n_draws=draws),
                  "lang_weighted": null_table(a_g, "weighted", logw, n_draws=draws),
                  "lang_bayes": null_table(a_g, "bayes", logw, fs, n_draws=draws),
                  "lang_union_prof": null_table(a_p, "union", eq, n_draws=draws),
                  "lang_union_corr": null_table(a_g, "union", eq, corr=corr, n_draws=draws)}
    log.info("v22 exact filter: priors %s; band correlations above 0.03: %s",
             {n: round(float(p), 4) for n, p in zip(names, prior, strict=True)},
             {f"{bands[i]}-{bands[j]}": round(float(corr[i, j]), 3) for i in range(nb) for j in range(i + 1, nb)
              if abs(corr[i, j]) > 0.03})
    return lg


def images(scis: list[np.ndarray], rms: list[np.ndarray], lg: dict) -> dict[str, np.ndarray]:
    """G of the five methods for science images scis (data, negated, noise or a window) at the rms maps."""
    shape = scis[0].shape
    out = {m: np.zeros(shape, np.float32) for m in METHODS}
    margin = max(k.shape[0] for k in (*lg["kern_g"], *lg["kern_p"])) // 2
    w = lg["weights"]
    for o, read, inner in _strips(shape[0], margin):
        sc = [s[read] for s in scis]
        rr = [r[read] for r in rms]
        maps = band_maps(sc, rr, lg["kern_g"])
        for m, comb, logw, corr in (("lang_union", "union", lg["eq"], None),
                                    ("lang_weighted", "weighted", lg["logw"], None),
                                    ("lang_bayes", "bayes", lg["logw"], None),
                                    ("lang_union_corr", "union", lg["eq"], lg["corr"])):
            st = statistic(*maps, w, comb, logw, lg["flux_scale"], corr, None, inner)[0]
            out[m][o] = lg["null"][m].to_sigma(st)
        maps = band_maps(sc, rr, lg["kern_p"])
        st = statistic(*maps, w, "union", lg["eq"], None, None, None, inner)[0]
        out["lang_union_prof"][o] = lg["null"]["lang_union_prof"].to_sigma(st)
    return out


def summary(lg: dict) -> dict:
    """For results.json: prior weights, flux prior scales, band correlations above 0.03, kernels."""
    b = lg["bands"]
    nb = len(b)
    return {"methods": {m: LABELS[m] for m in METHODS}, "prior": {n: round(float(p), 5) for n, p in zip(lg["names"], lg["prior"], strict=True)},
            "prior_rule": (f"population mix at {PRIOR_MAG} AB to the nearest continuum template; lines {LINE_SHARE} "
                           f"in total; floor {FLOOR}") if lg.get("prior_rule") != "bank file"
            else "from the bank file (measured prior, onecat.with_priors)", "flux_snr": 1.0,
            "flux_scale": [round(float(x), 6) for x in lg["flux_scale"]],
            "band_correlation_above_0.03": {f"{b[i]}-{b[j]}": round(float(lg["corr"][i, j]), 4) for i in range(nb)
                                            for j in range(i + 1, nb) if abs(lg["corr"][i, j]) > 0.03},
            "kernels": "Gaussian FWHM 3.5 px for every band; lang_union_prof: injected profile per band, 25 x 25 px"}
