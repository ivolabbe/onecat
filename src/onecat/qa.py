"""Catalog quality tests: does a catalog hold real sources near its detection limit?

Per source, from the multi-band fluxes f_<band> and errors e_<band> (any units; only S/N enters):
    stack_snr   inverse-variance stack S/N over the bands with data: sum f/e^2 / sqrt(sum 1/e^2)
    neg_frac    fraction of bands with negative flux (sign test: a real source has few, pure noise half, binomially)
    max_snr     largest S/N in any band
    neg_share   share of sum (S/N)^2 that sits in negative fluxes

Per catalog (quality_summary, in percent of the sources tested): stack S/N < 2, no band above 3 sigma, 40% or more of
the bands negative, more S/N^2 in negative than positive fluxes. Definitions as in the MINERVA-UDS v1.2 test
(studies/detection/catalog_quality), where they were 19.5%, 13.5%, 18.6% and 5.1% for the release chi-mean catalog
and 0.05%, 0.03%, 1.4% and 0.01% for the same data with LW detection.

Comparing detection schemes without a noise model (equal_count): cut every catalog to the same number of sources,
strongest first by its own detection strength, then test the faintest n of each. Same size, so the only question is
which entries are real.

Stamps (stamp_sheets): the faintest sources, one row each: the detection image and every band as S/N per pixel, the
segment outlined in yellow outside its pixels, the aperture as a circle, and the SED in the last panel.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from astropy.table import Table

from onecat.bands import BAND_EDGES, Bands
from onecat.noise import NoiseFactors, rescaled_rms

log = logging.getLogger(__name__)

# ABC-Kron's figure style: proposed blue, current red, grey for the rest, dark ink, thin dotted reference lines
INK, INK2 = "#222222", "#777777"
COLORS = ("#1d2bd8", "#d1495b", "#2a9d8f", "#e9a23b")      # first catalog (onecat), second (e.g. the release), ...
SEGMENT_COLOR = "#f5c400"
APERTURE_COLOR = "#d1495b"
REF = {"color": "0.3", "lw": 0.7, "ls": (0, (2, 3))}


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("onecat's QA figures need matplotlib: pip install 'onecat[plots]'") from e
    return plt


def catalog_bands(cat: Table) -> list[str]:
    """Bands with both f_<band> and e_<band> columns, in catalog order."""
    return [c[2:] for c in cat.colnames if c.startswith("f_") and "e_" + c[2:] in cat.colnames]


def source_stats(cat: Table, bands: Sequence[str] | None = None, max_err: float = 1e5) -> Table:
    """stack_snr, neg_frac, max_snr, neg_share and n_bands per source (bands with finite flux and 0 < error < max_err)."""
    bands = list(bands) if bands is not None else catalog_bands(cat)
    f = np.array([np.asarray(cat["f_" + b], float) for b in bands])
    e = np.array([np.asarray(cat["e_" + b], float) for b in bands])
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0) & (e < max_err)
    snr = np.where(ok, f / np.where(ok, e, 1.0), np.nan)
    nb = ok.sum(axis=0)
    ivar = np.where(ok, 1.0 / np.where(ok, e, 1.0) ** 2, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        stack = np.where(nb > 0, np.sum(np.where(ok, f, 0.0) * ivar, axis=0) / np.sqrt(ivar.sum(axis=0)), np.nan)
        s2 = np.where(ok, snr**2, 0.0)
        out = Table({"n_bands": nb, "stack_snr": stack,
                     "neg_frac": np.where(nb > 0, np.sum(ok & (snr < 0), axis=0) / np.maximum(nb, 1), np.nan),
                     "max_snr": np.where(nb > 0, np.nanmax(np.where(ok, snr, -np.inf), axis=0), np.nan),
                     "neg_share": np.where(s2.sum(axis=0) > 0, np.sum(np.where(snr < 0, s2, 0.0), axis=0) / s2.sum(axis=0), np.nan)})
    return out


def quality_summary(stats: Table, min_bands: int = 10) -> dict[str, float]:
    """Percent of the sources with at least min_bands bands that fail each test, and their number."""
    k = np.asarray(stats["n_bands"]) >= min_bands
    pct = lambda v: round(100.0 * float(np.mean(v[k])), 2) if k.any() else float("nan")
    return {"n_sources": int(k.sum()),
            "stack_snr_lt_2_pct": pct(np.asarray(stats["stack_snr"]) < 2),
            "no_band_gt_3sigma_pct": pct(np.asarray(stats["max_snr"]) < 3),
            "neg_bands_ge_40pct_pct": pct(np.asarray(stats["neg_frac"]) >= 0.4),
            "neg_share_gt_half_pct": pct(np.asarray(stats["neg_share"]) > 0.5)}


def near_limit(cat: Table, n: int = 100, rank: str = "det_snr") -> Table:
    """The n sources with the lowest detection strength `rank` (the catalog's own: det_snr for onecat)."""
    order = np.argsort(np.asarray(cat[rank], float), kind="stable")
    return cat[order[:n]]


def equal_count(cats: Mapping[str, Table], rank: Mapping[str, str], n_total: int | None = None) -> dict[str, Table]:
    """Every catalog cut to its n_total strongest sources by its own rank column (default: the smallest catalog's size)."""
    n_total = min(len(c) for c in cats.values()) if n_total is None else n_total
    out = {}
    for name, c in cats.items():
        order = np.argsort(-np.asarray(c[rank[name]], float), kind="stable")
        out[name] = c[order[:n_total]]
    return out


def compare(cats: Mapping[str, Table], rank: Mapping[str, str], n: int = 100, n_total: int | None = None,
            min_bands: int = 10) -> Table:
    """Quality summary of every catalog: all sources, and its faintest n after the cut to an equal number of sources."""
    cut = equal_count(cats, rank, n_total)
    rows = []
    for name, c in cats.items():
        for sample, sub in (("all", c), (f"faintest {n} at equal count ({len(cut[name])})", near_limit(cut[name], n, rank[name]))):
            rows.append({"catalog": name, "sample": sample, **quality_summary(source_stats(sub), min_bands)})
    return Table(rows=rows)


def outline(ax, mask: np.ndarray, color: str = SEGMENT_COLOR, lw: float = 1.2, up: int = 8) -> None:
    """Outline a segment along the outer edges of its pixels, just outside them, so the line covers no segment pixel."""
    from scipy.ndimage import binary_dilation

    if not mask.any():
        return
    big = binary_dilation(np.kron(mask.astype(np.uint8), np.ones((up, up), np.uint8)).astype(bool), iterations=2)
    ny, nx = mask.shape
    xs, ys = (np.arange(nx * up) + 0.5) / up - 0.5, (np.arange(ny * up) + 0.5) / up - 0.5
    ax.contour(xs, ys, big.astype(float), levels=[0.5], colors=[color], linewidths=lw)


def _pad(a: np.ndarray, offset: tuple[int, int], size: int, fill: float | bool) -> np.ndarray:
    """a placed at offset (rows, columns) in a size x size array of fill: stamps at the image edge keep their size."""
    out = np.full((size, size), fill, dtype=a.dtype if a.dtype == bool else float)
    out[offset[0]:offset[0] + a.shape[0], offset[1]:offset[1] + a.shape[1]] = a
    return out


def stamp_sheets(bands: Bands, detection: np.ndarray, segmap: np.ndarray, cat: Table, path: str | Path,
                 noise: Sequence[NoiseFactors] | None = None, rows_per_page: int = 20, half: int = 16,
                 aper_diam_pix: float = 8.0, rank: str = "det_snr", label: str = "") -> list[Path]:
    """PNG pages of stamps, one row per source of `cat` (columns x, y zero-based; id = segmentation label).

    Each row: the detection image (its own units, -1 to 4), every band as S/N per pixel (-1.5 to 4), the segment
    outlined in yellow, the aperture circle, and the SED (f +- e per band at the band's center wavelength).
    Returns the paths written (<path stem>_p1.png, ...).
    """
    plt = _plt()
    path = Path(path)
    names = bands.names
    lam = np.array([0.5 * sum(BAND_EDGES[b]) if b in BAND_EDGES else np.nan for b in names])
    has_sed = all(("f_" + b) in cat.colnames and ("e_" + b) in cat.colnames for b in names)
    ncol = 1 + len(names) + int(has_sed)
    ny, nx = bands.shape
    pages = []
    for p0 in range(0, len(cat), rows_per_page):
        rows = cat[p0:p0 + rows_per_page]
        fig, axes = plt.subplots(len(rows), ncol, figsize=(0.95 * ncol + (1.6 if has_sed else 0), 1.0 * len(rows) + 0.6),
                                 squeeze=False, gridspec_kw={"width_ratios": [1] * (ncol - int(has_sed)) + ([2.6] if has_sed else [])})
        for r, src in enumerate(rows):
            x, y = float(src["x"]), float(src["y"])
            ix, iy = round(x), round(y)
            r0, r1, c0, c1 = max(0, iy - half), min(ny, iy + half + 1), max(0, ix - half), min(nx, ix + half + 1)
            scis, whts = bands.read_window(r0, r1, c0, c1)
            off, size = (r0 - (iy - half), c0 - (ix - half)), 2 * half + 1      # stamps at the edge keep their size
            seg = _pad(segmap[r0:r1, c0:c1] == int(src["id"]), off, size, False)
            panels = [("det", _pad(np.asarray(detection[r0:r1, c0:c1], float), off, size, np.nan), (-1.0, 4.0))]
            for i, b in enumerate(names):
                reg = bands.region_window(i, r0, r1, c0, c1)
                rms = rescaled_rms(whts[i], noise[i], reg) if noise is not None else np.where(whts[i] > 0, 1 / np.sqrt(np.where(whts[i] > 0, whts[i], 1)), np.inf)
                snr = np.where(np.isfinite(rms), scis[i] / np.where(np.isfinite(rms), rms, 1), np.nan)
                panels.append((b, _pad(snr, off, size, np.nan), (-1.5, 4.0)))
            for j, (name, img, (lo, hi)) in enumerate(panels):
                ax = axes[r, j]
                ax.imshow(img, origin="lower", cmap="gray_r", vmin=lo, vmax=hi, interpolation="nearest")
                outline(ax, seg)
                ax.add_patch(plt.Circle((x - ix + half, y - iy + half), aper_diam_pix / 2, fill=False, color=APERTURE_COLOR, lw=0.8))
                ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(name, fontsize=7, color=INK)
            text = f"{int(src['id'])}" + (f"\n{rank} {float(src[rank]):.2f}" if rank in src.colnames else "")
            axes[r, 0].set_ylabel(text, fontsize=7, rotation=0, ha="right", va="center", color=INK)
            if has_sed:
                ax = axes[r, -1]
                f = np.array([float(src["f_" + b]) for b in names]); e = np.array([float(src["e_" + b]) for b in names])
                good = np.isfinite(f) & np.isfinite(e) & (e > 0)
                sig = good & (f > e)
                ax.errorbar(lam[good], f[good], e[good], fmt="none", ecolor="0.6", lw=0.8)
                ax.plot(lam[sig], f[sig], "o", ms=3, color=COLORS[0])
                ax.plot(lam[good & ~sig], f[good & ~sig], "o", ms=3, mfc="none", color=INK2)
                ax.axhline(0, **REF)
                ax.set_xscale("log")
                ticks = [t for t in (0.5, 0.7, 1, 1.5, 2, 3, 4, 5) if np.nanmin(lam) * 0.9 <= t <= np.nanmax(lam) * 1.1]
                ax.set_xticks(ticks, [f"{t:g}" for t in ticks]); ax.minorticks_off(); ax.tick_params(labelsize=6)
                if r == 0:
                    ax.set_title("aperture flux ± 1σ (open: S/N < 1)", fontsize=7, color=INK)
                if r == len(rows) - 1:
                    ax.set_xlabel("λ (µm)", fontsize=7)
        fig.suptitle(f"{label} sources {p0 + 1}-{p0 + len(rows)} of {len(cat)}: detection image (σ), bands (S/N per pixel), "
                     f"segment in yellow, {aper_diam_pix:g} px aperture", fontsize=9, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.98), h_pad=0.2, w_pad=0.1)
        out = path.with_name(f"{path.stem}_p{p0 // rows_per_page + 1}.png")
        fig.savefig(out, dpi=120)
        plt.close(fig)
        pages.append(out)
    return pages


def quality_figure(stats: Mapping[str, Table], path: str | Path, min_bands: int = 10) -> Path:
    """Histograms of stack S/N, the fraction of negative bands (with the binomial of pure noise) and the largest band
    S/N, one line per catalog; percentages from quality_summary in the legend."""
    plt = _plt()
    from scipy import stats as st

    fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.4))
    for (name, s), col in zip(stats.items(), COLORS):
        k = np.asarray(s["n_bands"]) >= min_bands
        q = quality_summary(s, min_bands)
        kw = {"histtype": "step", "lw": 1.6, "color": col, "density": True}
        ax[0].hist(np.clip(np.asarray(s["stack_snr"])[k], -5, 30), np.linspace(-5, 30, 141),
                   label=f"{name}: {q['stack_snr_lt_2_pct']:.1f}% below 2", **kw)
        ax[1].hist(np.asarray(s["neg_frac"])[k], np.linspace(0, 1, 26),
                   label=f"{name}: {q['neg_bands_ge_40pct_pct']:.1f}% at 0.4 or more", **kw)
        ax[2].hist(np.clip(np.asarray(s["max_snr"])[k], -2, 30), np.linspace(-2, 30, 129),
                   label=f"{name}: {q['no_band_gt_3sigma_pct']:.1f}% below 3", **kw)
    n_med = int(np.median(np.concatenate([np.asarray(s["n_bands"]) for s in stats.values()])))
    x = np.arange(n_med + 1)
    ax[1].plot(x / n_med, st.binom.pmf(x, n_med, 0.5) * n_med, color=INK2, ls="--", lw=1.0, label=f"pure noise ({n_med} bands)")
    for a, t, xl, v in ((ax[0], "a. stack S/N", "inverse-variance stack S/N, all bands", 2),
                        (ax[1], "b. sign test", "fraction of bands with negative flux", 0.4),
                        (ax[2], "c. strongest band", "largest S/N in any band", 3)):
        a.axvline(v, **REF)
        a.set_title(t, fontsize=8, loc="left", color=INK)
        a.set_xlabel(xl, fontsize=8, color=INK); a.set_ylabel("sources (normalized)", fontsize=8, color=INK)
        a.tick_params(labelsize=7)
        a.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def qa_report(bands: Bands, detection: np.ndarray, segmap: np.ndarray, cat: Table, out_dir: str | Path,
              noise: Sequence[NoiseFactors] | None = None, n: int = 100, rank: str = "det_snr", label: str = "onecat",
              others: Mapping[str, tuple[Table, str]] | None = None, min_bands: int = 10) -> dict:
    """The quality tests of one catalog, written to out_dir: qa.json (summaries; with others, the equal-count comparison),
    qa_stats.png, and stamp pages of its faintest n (qa_stamps_p*.png).

    others: further catalogs to compare, name -> (catalog, its rank column), e.g. the release chi-mean catalog.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    faint = near_limit(cat, n, rank)
    res = {"label": label, "rank": rank, "n_faint": len(faint),
           "all": quality_summary(source_stats(cat), min_bands), "faintest": quality_summary(source_stats(faint), 0)}
    stats = {label: source_stats(cat)}
    if others:
        cats = {label: cat, **{k: v[0] for k, v in others.items()}}
        ranks = {label: rank, **{k: v[1] for k, v in others.items()}}
        res["equal_count"] = [dict(r) for r in compare(cats, ranks, n, min_bands=min_bands)]
        stats.update({k: source_stats(v[0]) for k, v in others.items()})
    quality_figure(stats, out_dir / "qa_stats.png", min_bands)
    res["stamp_pages"] = [p.name for p in stamp_sheets(bands, detection, segmap, faint, out_dir / "qa_stamps.png", noise,
                                                       rank=rank, label=label)]
    (out_dir / "qa.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log.info("QA of %s: %s", label, res["all"])
    return res
