"""Lang & Hogg (2026) two-band figures with onecat's statistics: decision boundaries (their Figs. 2-6), detection rate
against color (Fig. 7) and colors of false detections (Fig. 8).

Two bands g and r, per-band S/N y_g, y_r of a point source on Gaussian noise. Methods:
    chi-squared    y_g^2 + y_r^2
    chi-positive   max(y_g, 0)^2 + max(y_r, 0)^2
    SED union      max_k S_k over the SEDs red (g = r + 1 mag), flat (g = r) and r only (onecat.matched, union)
    SED Bayes      ln sum_k w_k BF_k, weights 0.49, 0.49, 0.02, flux prior of one flux error (onecat.matched, bayes)
Every method at the same false-positive rate on noise, that of a 4 sigma Gaussian (3.2e-5), from 4e6 noise draws.
Panel b: the r band twice as sensitive (noise half of g's).

Usage: python two_band.py <out dir>
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, ndtr

from onecat.matched import template_term

log = logging.getLogger("two_band")
SEDS = {"red": np.array([10 ** -0.4, 1.0]), "flat": np.array([1.0, 1.0]), "r only": np.array([0.0, 1.0])}
W = np.log(np.array([0.49, 0.49, 0.02]))
FP = float(ndtr(-4.0))
METHODS = ("chi-squared", "chi-positive", "SED union", "SED Bayes")
COLORS = {"chi-squared": "#257de0", "chi-positive": "#8fbbe8", "SED union": "#e67e22", "SED Bayes": "#f5b971"}


def statistic(method: str, yg: np.ndarray, yr: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """The detection statistic at per-band S/N (yg, yr) with band noise sig = (sigma_g, sigma_r)."""
    if method == "chi-squared":
        return yg ** 2 + yr ** 2
    if method == "chi-positive":
        return np.maximum(yg, 0) ** 2 + np.maximum(yr, 0) ** 2
    terms = []
    for k, t in enumerate(SEDS.values()):
        u = t / sig                                               # S_k = sum (t_b / sigma_b) y_b / |t / sigma|
        s = (u[0] * yg + u[1] * yr) / np.linalg.norm(u)
        terms.append(template_term(s, "union" if method == "SED union" else "bayes", W[k], np.ones_like(s)))
    terms = np.array(terms)
    return terms.max(axis=0) if method == "SED union" else logsumexp(terms, axis=0)


def thresholds(sig: np.ndarray, rng: np.random.Generator, n: int = 4_000_000) -> dict[str, float]:
    yg, yr = rng.standard_normal((2, n))
    return {m: float(np.quantile(statistic(m, yg, yr, sig), 1 - FP)) for m in METHODS}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(3)
    cases = {"equal noise": np.array([1.0, 1.0]), "r band twice as sensitive": np.array([1.0, 0.5])}
    thr = {c: thresholds(sig, rng) for c, sig in cases.items()}
    log.info("thresholds: %s", thr)
    fig = plt.figure(figsize=(11.5, 10.5))
    gs = fig.add_gridspec(2, 2)
    axes = np.array([[fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])], [fig.add_subplot(gs[1, 0]), None]], dtype=object)
    fp_axes = gs[1, 1].subgridspec(len(METHODS), 1, hspace=0.08).subplots(sharex=True)
    g = np.linspace(-6, 8, 561)
    yg, yr = np.meshgrid(g, g)
    for ax, (c, sig) in zip(axes[0], cases.items()):
        for m in METHODS:
            ax.contour(yg, yr, statistic(m, yg, yr, sig), levels=[thr[c][m]], colors=[COLORS[m]],
                       linewidths=2.5 if "SED" in m else 1.5, linestyles="--" if m in ("chi-positive", "SED Bayes") else "-")
            ax.plot([], [], color=COLORS[m], ls="--" if m in ("chi-positive", "SED Bayes") else "-", label=m)
        for name, t in SEDS.items():
            u = t / sig
            ax.plot([0, 7 * u[0] / u.max()], [0, 7 * u[1] / u.max()], color="0.55", lw=0.8)
            ax.text(7.2 * u[0] / u.max(), 7.2 * u[1] / u.max(), name, fontsize=8, color="0.4")
        ax.axhline(0, color="0.8", lw=0.6), ax.axvline(0, color="0.8", lw=0.6)
        ax.set_xlim(-6, 8), ax.set_ylim(-6, 8), ax.set_aspect("equal")
        ax.set_xlabel("g-band S/N"), ax.set_ylabel("r-band S/N")
        ax.set_title(f"Decision boundaries, {c}\n(false-positive rate of a 4 sigma Gaussian)", fontsize=9)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    # detection rate against color, equal noise, quadrature S/N where chi-squared detects 50%
    sig = cases["equal noise"]
    colors = np.linspace(-2, 4, 49)
    q = np.sqrt(thr["equal noise"]["chi-squared"])               # median of chi^2 + noise lands near the threshold
    n = 40_000
    rates = {m: [] for m in METHODS}
    for gr in colors:
        fr = q / np.sqrt(1 + 10 ** (-0.8 * gr))
        fg = fr * 10 ** (-0.4 * gr)
        ng, nr = rng.standard_normal((2, n))
        for m in METHODS:
            rates[m].append(float((statistic(m, fg / sig[0] + ng, fr / sig[1] + nr, sig) > thr["equal noise"][m]).mean()))
    ax = axes[1, 0]
    for m in METHODS:
        ax.plot(colors, 100 * np.array(rates[m]), color=COLORS[m], lw=2.5 if "SED" in m else 1.5,
                ls="--" if m in ("chi-positive", "SED Bayes") else "-", label=m)
    for x in (0, 1):
        ax.axvline(x, color="0.7", ls=":", lw=1)
    ax.set_xlabel("source g - r (mag)"), ax.set_ylabel("detection rate (%)")
    ax.set_title(f"Detection rate against color, quadrature S/N {q:.2f} (equal noise)", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    # colors of false positives: one panel per method, the categories with a negative flux in their own bins
    ng, nr = rng.standard_normal((2, 20_000_000))
    bins = np.linspace(-1, 3, 17)
    summary = {"thresholds": thr, "false_positive_rate": FP, "quadrature_snr": float(q),
               "rates": {m: [round(v, 4) for v in r] for m, r in rates.items()}, "colors": colors.round(3).tolist(),
               "false": {}}
    for i, m in enumerate(METHODS):
        sel = statistic(m, ng, nr, sig) > thr["equal noise"][m]
        fg, fr = ng[sel], nr[sel]
        both_neg, r_neg, g_neg = (fg < 0) & (fr < 0), (fr < 0) & (fg >= 0), (fg < 0) & (fr >= 0)
        ok = (fg > 0) & (fr > 0)
        h = np.histogram(np.clip(-2.5 * np.log10(fg[ok] / fr[ok]), -1, 2.999), bins)[0]
        cat = [int(both_neg.sum()), int(r_neg.sum()), int(g_neg.sum())]
        summary["false"][m] = {"n": int(sel.sum()), "g,r<0": cat[0], "r<0": cat[1], "g<0": cat[2]}
        ax = fp_axes[i]
        ax.bar([-2.1, -1.55, 3.55], cat, width=0.4, color=COLORS[m])
        ax.bar(0.5 * (bins[1:] + bins[:-1]), h, width=0.22, color=COLORS[m])
        ax.text(0.98, 0.8, f"{m}: {int(sel.sum())}", transform=ax.transAxes, ha="right", fontsize=8)
        ax.set_ylim(0, 175)
        ax.tick_params(labelsize=7)
    fp_axes[0].set_title(f"Colors of false detections in {len(ng):.0e} noise draws, equal noise", fontsize=9)
    fp_axes[-1].set_xticks([-2.1, -1.55, 0, 1, 2, 3.55], ["g,r<0", "r<0", "0", "1", "2", "g<0"])
    fp_axes[-1].set_xlabel("g - r of the false detections (mag)")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.96, bottom=0.06, wspace=0.25, hspace=0.25)
    fig.savefig(out / "two_band.png", dpi=120)
    (out / "two_band.json").write_text(json.dumps(summary, indent=1))
    log.info("false detections: %s", summary["false"])


if __name__ == "__main__":
    main()
