"""Noise and background checks per exposure region: is the detection noise right everywhere in a section?

A calibrated noise model gives a smoothed S/N of width 1 and offset 0 on blank sky in every exposure region. Four
models:

    weight       rms = 1 / sqrt(wht)
    weight_corr  rms = kappa / sqrt(wht), kappa the pixel-correlation factor at the kernel scale (autocorrelation of
                 the blank sky, noise.correlation_factor)
    aperpy       rms = 1 / sqrt(wht) x the factor of the pixel's weight class (multi-Otsu classes of the weights,
                 Gaussian fit to the negative half per class: noise.noise_factors, aperpy's renormalization of the
                 chi-mean image; no kappa)
    regions      rms = 1 / sqrt(wht) x the factor of the pixel's exposure region at the kernel scale
                 (noise.region_noise_factors; the factor contains kappa)

band_noise: per band and model, z = K * (sci / rms) / ||K|| (K the detection Gaussian); per exposure region and per
tile, its width (median minus 15.87th percentile: the sigma of the lower half, which faint sources do not reach) and
its offset (median over width) on blank sky. Models are fitted on half A of a checkerboard and scored on half B.

Blank sky: outside {z > mask_sigma} grown by 5 px, default 3 sigma (MASK_SIGMA here). The mask trades two biases.
It removes positive noise peaks only: on pure noise at the 4 px kernel scale 3 sigma biases the offset by -0.024 sigma
and the width by -0.6% (5 sigma: below 0.002 sigma and 0.2%). A looser mask keeps faint sources: on the UDS 4k
section G with noise 'weight' has offset -0.070 and width 1.130 at 3 sigma, +0.106 and 1.203 at 5 sigma.

detection_noise: G of the detection image (DetectionImage.build) with the model as its noise; width and offset of G
per joint exposure region (one label per combination of the bands' regions); connected groups above thresholds in
the negated G (false detections) and in G.

run: both checks on the section of a NoiseCheckConfig (TOML); writes noise_check.json, regions.ecsv and the figures
band_width.png, band_offset.png and detection.png. CLI: onecat noise-check <config.toml>.
"""
from __future__ import annotations

import json
import logging
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from onecat.bands import Bands
from onecat.config import DetectConfig
from onecat.logs import check, check_range
from onecat.noise import (
    correlation_factor,
    noise_factors,
    pixel_autocorrelation,
    region_noise_factors,
    region_rms,
    rescaled_rms,
)

log = logging.getLogger(__name__)

MODELS = {"weight": "1/sqrt(wht)", "weight_corr": "1/sqrt(wht) x kappa", "aperpy": "aperpy weight classes",
          "regions": "1/sqrt(wht) x kappa x exposure region"}
LOWER = 0.15865                    # the 15.87th percentile: median - this quantile = sigma of a Gaussian
HIST_BINS = np.linspace(-6.0, 8.0, 141)
MASK_SIGMA = 3.0                   # blank sky of the scores (module docstring: the trade-off)


def lower_half(values_sorted: np.ndarray) -> tuple[float, float]:
    """(median, width) of sorted values; width = median - 15.87th percentile, the sigma of a Gaussian from its lower
    half only."""
    n = len(values_sorted)
    med = float(values_sorted[n // 2])
    return med, med - float(values_sorted[int(LOWER * n)])


@dataclass(frozen=True)
class RegionStats:
    """Median and width of an image on blank sky, per region (region_stats).

    Attributes:
        ids: (R,) labels of the regions with enough blank pixels.
        n: (R,) blank pixels per region.
        median, width: (R,) median and lower-half sigma per region.
    """

    ids: np.ndarray
    n: np.ndarray
    median: np.ndarray
    width: np.ndarray

    @property
    def offset(self) -> np.ndarray:
        """Median over width: the background offset in units of the region's noise."""
        return self.median / self.width

    def summary(self) -> dict:
        """Width (median, blank-pixel weighted rms around the median in percent, range) and offset (weighted mean,
        rms around it, range) over the regions."""
        if not len(self.ids):
            return {"regions": 0}
        w = self.n.astype(float)
        med = float(np.median(self.width))
        rel = self.width / med - 1
        off = self.offset
        mean = float(np.average(off, weights=w))
        return {"regions": len(self.ids), "width_median": round(med, 4),
                "width_rms_pct": round(float(100 * np.sqrt(np.average(rel ** 2, weights=w))), 2),
                "width_range": [round(float(self.width.min()), 3), round(float(self.width.max()), 3)],
                "offset_mean": round(mean, 4),
                "offset_rms": round(float(np.sqrt(np.average((off - mean) ** 2, weights=w))), 4),
                "offset_range": [round(float(off.min()), 3), round(float(off.max()), 3)]}

    def paint(self, labels: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Image of `values` (one per measured region) on the region's pixels; NaN elsewhere (float32)."""
        top = int(max(labels.max(), self.ids.max() if len(self.ids) else 0))
        lut = np.full(top + 2, np.nan, np.float32)              # the last entry, index -1, stays NaN
        lut[self.ids] = values
        return lut[np.where(labels >= 0, labels, -1)]


def region_stats(values: np.ndarray, labels: np.ndarray, blank: np.ndarray, min_pixels: int = 5000) -> RegionStats:
    """Median and lower-half width of `values` on the blank pixels of every region (labels >= 0) that has at least
    min_pixels of them."""
    use = blank & (labels >= 0) & np.isfinite(values)
    lab, v = labels[use].astype(np.int64), values[use]
    order = np.lexsort((v, lab))
    lab, v = lab[order], v[order]
    ids, start, n = np.unique(lab, return_index=True, return_counts=True)
    keep = n >= min_pixels
    stats = [lower_half(v[s:s + k]) for s, k in zip(start[keep], n[keep], strict=True)]
    med = np.array([s[0] for s in stats], float)
    wid = np.array([s[1] for s in stats], float)
    return RegionStats(ids=ids[keep], n=n[keep], median=med, width=wid)


def joint_regions(maps: Sequence[np.ndarray]) -> np.ndarray:
    """One label per distinct combination of the maps' regions (int64; -1 where any map has no region)."""
    shape = np.shape(maps[0])
    code = np.zeros(shape, np.int64)
    none = np.zeros(shape, bool)
    for m in maps:
        m = np.asarray(m, np.int64)
        none |= m < 0
        code = code * (int(m.max()) + 1) + np.maximum(m, 0)
        code = np.unique(code, return_inverse=True)[1].reshape(shape)       # relabel: no overflow over many maps
    out = np.full(shape, -1, np.int64)
    out[~none] = np.unique(code[~none], return_inverse=True)[1]
    return out


def tile_labels(shape: tuple[int, int], tile: int) -> np.ndarray:
    """Label of the tile x tile px square of every pixel (int64)."""
    ny, nx = shape
    ntx = -(-nx // tile)
    return (np.arange(ny)[:, None] // tile) * ntx + np.arange(nx)[None, :] // tile


def checkerboard(shape: tuple[int, int], cell: int = 64) -> np.ndarray:
    """True on half B of a checkerboard of cell x cell px squares."""
    ny, nx = shape
    return ((np.arange(ny)[:, None] // cell + np.arange(nx)[None, :] // cell) % 2).astype(bool)


def smoothed_snr(sci: np.ndarray, rms: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """z = K * (sci / rms) / ||K||: unit width for white noise of that rms (0 where rms is not finite; float32)."""
    from scipy.signal import fftconvolve

    ok = np.isfinite(rms) & (rms > 0)
    z = np.where(ok, sci / np.where(ok, rms, 1.0), 0.0).astype(np.float32)
    k = np.asarray(kernel, np.float64)
    return (fftconvolve(z, k, mode="same") / np.sqrt((k ** 2).sum())).astype(np.float32)


def blank_sky(z: np.ndarray, cov: np.ndarray, sigma: float, grow: int = 5, edge: int = 20,
              unit: float | None = None) -> np.ndarray:
    """Pixels of `cov` more than `edge` px inside it, outside {z > sigma x unit} grown by `grow` px. unit: the noise
    of z; None: its lower-half width inside the coverage."""
    from scipy import ndimage

    inner = cov & (ndimage.distance_transform_edt(cov) > edge)
    if unit is None:
        unit = lower_half(np.sort(z[inner][::7]))[1]
    return inner & ~ndimage.binary_dilation(z > sigma * unit, iterations=grow)


def weight_kappa(sci: np.ndarray, wht: np.ndarray, kernel: np.ndarray, blank: np.ndarray, size: int = 2048) -> float:
    """kappa of the weight-normalized noise sci sqrt(wht) at the scale of `kernel`, from its autocorrelation on the
    blank pixels of the central size x size px."""
    z = np.where(blank, sci * np.sqrt(np.where(blank, wht, 0.0)), 0.0)
    return correlation_factor(kernel, pixel_autocorrelation(z, blank, size=size))


def model_rms(model: str, sci: np.ndarray, wht: np.ndarray, kernel: np.ndarray, blank: np.ndarray,
              use: np.ndarray | None = None, regions: np.ndarray | None = None,
              min_pixels: int = 5000) -> tuple[np.ndarray, dict]:
    """Per-pixel rms of a noise model (MODELS), fitted on the pixels in `use` (default all): kappa and the region
    factors on its blank pixels, aperpy's classes on all its pixels (as aperpy). Returns (rms, fitted parameters)."""
    use = np.ones(wht.shape, bool) if use is None else use
    good = (wht > 0) & np.isfinite(wht)
    base = np.where(good, 1.0 / np.sqrt(np.where(good, wht, 1.0)), np.inf).astype(np.float32)
    if model == "weight":
        return base, {}
    if model == "weight_corr":
        k = weight_kappa(sci, wht, kernel, blank & use)
        return base * np.float32(k), {"kappa": round(k, 4)}
    if model == "aperpy":
        nf = noise_factors(sci, np.where(use, wht, 0.0), 3)
        return rescaled_rms(wht, nf), {"thresholds": np.round(nf.thresholds, 2).tolist(),
                                       "factors": np.round(nf.factors, 4).tolist()}
    if model == "regions":
        if regions is None:
            raise ValueError("model 'regions' needs an exposure region map")
        rn = region_noise_factors(sci, wht, regions, mask=~(blank & use), kernel=kernel, min_pixels=min_pixels, edge=0)
        m = rn.factors[rn.measured]
        return region_rms(wht, regions, rn), {"regions_fitted": int(rn.measured.sum()),
                                              "factor_median": round(float(np.median(m)), 4) if len(m) else None}
    raise ValueError(f"unknown noise model {model!r}: one of {list(MODELS)}")


@dataclass(frozen=True)
class BandNoise:
    """band_noise of one band.

    Attributes:
        stats: {model: RegionStats of z per exposure region on half B}.
        tiles: RegionStats of z per tile for `tile_model` (None without tiles).
        params: {model: fitted parameters}.
        blank_fraction: blank share of the covered pixels.
        stat: statistical error of one region's (and one tile's) width (percent) and offset (sigma): half_errors of
            the weight model, {"regions": {...}, "tiles": {...}}.
    """

    stats: dict[str, RegionStats]
    tiles: RegionStats | None
    tile_model: str
    params: dict[str, dict]
    blank_fraction: float
    stat: dict[str, dict] = field(default_factory=dict)


def half_errors(z: np.ndarray, labels: np.ndarray, blank: np.ndarray, half_b: np.ndarray,
                min_pixels: int = 5000) -> dict:
    """Statistical error of the width (percent) and offset (sigma) measured on one half of a checkerboard, per region:
    the two halves differ by sqrt(2) times it (blank-pixel weighted rms over the regions)."""
    a = region_stats(z, labels, blank & ~half_b, min_pixels)
    b = region_stats(z, labels, blank & half_b, min_pixels)
    _, ia, ib = np.intersect1d(a.ids, b.ids, return_indices=True)
    if not len(ia):
        return {"width_pct": None, "offset": None}
    w = b.n[ib].astype(float)
    dw = (a.width[ia] - b.width[ib]) / (0.5 * (a.width[ia] + b.width[ib]))
    do = a.offset[ia] - b.offset[ib]
    return {"width_pct": round(float(100 * np.sqrt(np.average(dw ** 2, weights=w) / 2)), 2),
            "offset": round(float(np.sqrt(np.average(do ** 2, weights=w) / 2)), 4)}


def band_noise(sci: np.ndarray, wht: np.ndarray, regions: np.ndarray | None, kernel: np.ndarray,
               models: Sequence[str] = tuple(MODELS), mask_sigma: float = MASK_SIGMA, cell: int = 64,
               min_pixels: int = 5000, tile: int = 256, name: str = "band") -> BandNoise:
    """Width and offset of z per exposure region (and per tile) for each noise model; fits on half A of a cell px
    checkerboard, scores on half B. Blank sky: z of the weight map above mask_sigma times its width, grown 5 px.
    Without a region map the whole band is one region and the model 'regions' is skipped."""
    cov = (wht > 0) & np.isfinite(wht) & np.isfinite(sci)
    sci = np.where(cov, sci, 0.0).astype(np.float32)
    base = np.where(cov, 1.0 / np.sqrt(np.where(cov, wht, 1.0)), np.inf)
    z_weight = smoothed_snr(sci, base, kernel)
    blank = blank_sky(z_weight, cov, mask_sigma)
    half_b = checkerboard(sci.shape, cell)
    labels = np.where(cov, 0, -1) if regions is None else regions
    stat = {"regions": half_errors(z_weight, labels, blank, half_b, min_pixels)}
    if tile:
        stat["tiles"] = half_errors(z_weight, tile_labels(sci.shape, tile), blank, half_b, min(min_pixels, tile * tile // 8))
    del z_weight
    log.debug("%s: statistical error of one region %s, of one tile %s", name, stat["regions"], stat.get("tiles"))
    stats, params, tiles = {}, {}, None
    todo = [m for m in models if m != "regions" or regions is not None]
    check(log, todo == list(models), "%s: no exposure region map, model 'regions' skipped", name)
    for m in todo:
        rms, params[m] = model_rms(m, sci, wht, kernel, blank, use=~half_b, regions=regions, min_pixels=min_pixels)
        z = smoothed_snr(sci, rms, kernel)
        stats[m] = region_stats(z, labels, blank & half_b, min_pixels)
        s = stats[m].summary()
        log.info("%s %-11s: %d regions, width median %.3f, rms %.2f%%; offset %+.3f sigma, scatter %.3f %s", name, m,
                 s["regions"], s.get("width_median", np.nan), s.get("width_rms_pct", np.nan),
                 s.get("offset_mean", np.nan), s.get("offset_rms", np.nan), params[m] or "")
        if tile and m == todo[-1]:
            tiles = region_stats(z, tile_labels(sci.shape, tile), blank & half_b, min(min_pixels, tile * tile // 8))
    if "regions" in stats and len(stats["regions"].ids):
        check_range(log, f"{name}: median width of z with the region model", float(np.median(stats["regions"].width)),
                    0.95, 1.05, why="its factors are fitted on the other half of the same regions")
    return BandNoise(stats=stats, tiles=tiles, tile_model=todo[-1], params=params,
                     blank_fraction=float(blank[cov].mean()), stat=stat)


@dataclass(frozen=True)
class DetectionNoise:
    """detection_noise of one noise model.

    Attributes:
        model: the noise model.
        stats: RegionStats of G per joint exposure region.
        width_all, offset_all: of G on all blank pixels.
        false, data: {threshold: groups of at least min_area px} in the negated G and in G.
        kappa: per band (weight_corr: weight_kappa; others: the detection image's, None without).
        positions: (N, 2) row, column of the false groups at the first threshold.
        preview, step: G sampled every step px, for figures.
        hist_blank, hist_negated: counts of G on blank sky and of the negated G, on HIST_BINS.
    """

    model: str
    stats: RegionStats
    width_all: float
    offset_all: float
    false: dict[float, int]
    data: dict[float, int]
    kappa: list[float] | None
    positions: np.ndarray
    preview: np.ndarray
    step: int
    hist_blank: np.ndarray
    hist_negated: np.ndarray

    def summary(self) -> dict:
        return {"g_width_all": round(self.width_all, 4), "g_offset_all": round(self.offset_all, 4),
                **{"g_" + k: v for k, v in self.stats.summary().items()},
                "false_groups": {f"{t:g}": n for t, n in self.false.items()},
                "data_groups": {f"{t:g}": n for t, n in self.data.items()},
                "kappa": None if self.kappa is None else [round(float(k), 3) for k in self.kappa]}


def _groups(mask: np.ndarray, min_area: int) -> tuple[int, np.ndarray]:
    """Connected groups of at least min_area px: (count, (N, 2) centers)."""
    from scipy import ndimage

    lab, _ = ndimage.label(mask)
    sizes = np.bincount(lab.ravel())
    keep = np.nonzero(sizes >= min_area)[0]
    keep = keep[keep > 0]
    pos = np.array(ndimage.center_of_mass(mask, lab, keep)) if len(keep) else np.zeros((0, 2))
    return len(keep), pos


def model_bands(bands: Bands, model: str, kernel: np.ndarray, mask_sigma: float = MASK_SIGMA) -> tuple[Bands, str, list | None]:
    """The bands and the DetectConfig noise of a model: weight_corr and aperpy as weights rescaled by kappa^2 or the
    class factor^2 with noise 'weight'; regions as the bands with their region maps."""
    if model == "regions":
        return bands, "regions", None
    scis, whts, kappas = {}, {}, []
    for i, b in enumerate(bands.names):
        sci, wht = bands.read_band(i)
        scis[b] = sci
        if model == "weight":
            whts[b] = wht
        elif model == "weight_corr":
            cov = wht > 0
            base = np.where(cov, 1.0 / np.sqrt(np.where(cov, wht, 1.0)), np.inf)
            k = weight_kappa(sci, wht, kernel, blank_sky(smoothed_snr(sci, base, kernel), cov, mask_sigma))
            kappas.append(k)
            whts[b] = (wht / k ** 2).astype(np.float32)
        elif model == "aperpy":
            rms = rescaled_rms(wht, noise_factors(sci, wht, 3))
            whts[b] = np.where(np.isfinite(rms), 1.0 / np.where(np.isfinite(rms), rms, 1.0) ** 2, 0.0).astype(np.float32)
        else:
            raise ValueError(f"unknown noise model {model!r}: one of {list(MODELS)}")
    return Bands.from_arrays(scis, whts=whts), "weight", kappas or None


def detection_noise(bands: Bands, bank: Sequence, cfg: DetectConfig, model: str, joint: np.ndarray,
                    thresholds: Sequence[float] = (4.0, 5.0), min_area: int = 5, mask_sigma: float = MASK_SIGMA,
                    edge: int = 20, min_pixels: int = 5000, preview: int = 1024) -> DetectionNoise:
    """G with a noise model: width and offset per joint exposure region on blank sky (G <= mask_sigma grown 5 px,
    edge px inside the common coverage), groups of the negated G and of G above each threshold."""
    from scipy import ndimage

    from onecat.detimage import DetectionImage
    from onecat.significance import gaussian_kernel

    kernel = gaussian_kernel(cfg.kernel_fwhm)
    bnd, noise, kappas = model_bands(bands, model, kernel, mask_sigma)
    dcfg = replace(cfg, noise=noise)
    det = DetectionImage.build(bnd, bank, dcfg)
    neg = DetectionImage.build(bnd, bank, dcfg, negate=True, like=det)
    cov = np.all([bands.read_band(i)[1] > 0 for i in range(len(bands.names))], axis=0)
    blank = blank_sky(det.g, cov, mask_sigma, edge=edge, unit=1.0) & (joint >= 0)
    stats = region_stats(det.g, joint, blank, min_pixels)
    med, wid = lower_half(np.sort(det.g[blank]))
    false, data, positions = {}, {}, np.zeros((0, 2))
    for j, t in enumerate(thresholds):
        false[float(t)], pos = _groups((neg.g > t) & cov, min_area)
        data[float(t)], _ = _groups((det.g > t) & cov, min_area)
        if j == 0:
            positions = pos
    inner = cov & (ndimage.distance_transform_edt(cov) > edge)
    step = max(1, max(det.g.shape) // preview)
    out = DetectionNoise(model=model, stats=stats, width_all=wid, offset_all=med / wid, false=false, data=data,
                         kappa=kappas if kappas is not None else (None if det.kappa is None else list(det.kappa)),
                         positions=positions, preview=det.g[::step, ::step].copy(), step=step,
                         hist_blank=np.histogram(det.g[blank], HIST_BINS)[0],
                         hist_negated=np.histogram(neg.g[inner], HIST_BINS)[0])
    s = out.summary()
    log.info("detection %-11s: G width %.3f, offset %+.3f; per joint region width rms %.2f%%, offset scatter %.3f; "
             "false groups %s, data groups %s", model, s["g_width_all"], s["g_offset_all"], s.get("g_width_rms_pct", np.nan),
             s.get("g_offset_rms", np.nan), s["false_groups"], s["data_groups"])
    return out


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("onecat's noise-check figures need matplotlib: pip install 'onecat[plots]'") from e
    return plt


def _cmap():
    return _plt().get_cmap("RdBu_r").with_extremes(bad="#d9d9d9")


def band_figure(results: Mapping[str, BandNoise], regions: Mapping[str, np.ndarray], path: str | Path,
                quantity: str = "width", title: str = "", tile: int = 256) -> Path:
    """Maps per band (rows) and model (columns, then the tiles of the last model): width / median - 1 (%) or offset
    (sigma), per exposure region on half B; gray: too few blank pixels."""
    plt = _plt()
    cmap = _cmap()
    lim, scale, unit = (20.0, 100.0, "z width / model median - 1 (%)") if quantity == "width" else \
        (0.15, 1.0, "z offset, median / width (sigma)")
    names = list(results)
    ncol = max((len(r.stats) if quantity == "width" else 1) + (r.tiles is not None) for r in results.values())
    fig, axes = plt.subplots(len(names), ncol, figsize=(3.3 * ncol, 3.4 * len(names)), squeeze=False,
                             constrained_layout=True)
    im = None
    for row, b in zip(axes, names, strict=True):
        r = results[b]
        lab = regions[b]
        step = max(1, max(lab.shape) // 1024)
        shown = r.stats if quantity == "width" else {r.tile_model: r.stats[r.tile_model]}   # offsets: model-independent
        panels = [(m, s, lab, r.stat.get("regions", {})) for m, s in shown.items()]
        if r.tiles is not None:
            panels.append((f"{r.tile_model}, {tile} px tiles", r.tiles, tile_labels(lab.shape, tile),
                           r.stat.get("tiles", {})))
        for ax in row:
            ax.set_axis_off()
        for ax, (m, s, labels, err) in zip(row, panels, strict=False):
            ax.set_axis_on()
            vals = s.width / np.median(s.width) - 1 if quantity == "width" else s.offset
            im = ax.imshow(scale * s.paint(labels[::step, ::step], vals), origin="lower", cmap=cmap, vmin=-lim,
                           vmax=lim, interpolation="nearest")
            sm = s.summary()
            t = (f"rms {sm['width_rms_pct']}% (stat. {err.get('width_pct')}%), median {sm['width_median']:.3f}"
                 if quantity == "width" else
                 f"mean {sm['offset_mean']:+.3f}, scatter {sm['offset_rms']:.3f} (stat. {err.get('offset')})") \
                if sm["regions"] else "no regions"
            ax.set_title(f"{b.upper()}, {MODELS.get(m, m)}\n{t}", fontsize=8.5)
            ax.set_xticks([])
            ax.set_yticks([])
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.6, label=unit)
    fig.suptitle(title, fontsize=10)
    path = Path(path)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def detection_figure(results: Mapping[str, DetectionNoise], joint: np.ndarray, path: str | Path,
                     title: str = "", min_area: int = 5) -> Path:
    """One column per model: G width and G offset per joint region, G with the false groups, G histograms."""
    plt = _plt()
    cmap = _cmap()
    fig, axes = plt.subplots(4, len(results), figsize=(4 * len(results), 16.5), squeeze=False, constrained_layout=True)
    centers = 0.5 * (HIST_BINS[1:] + HIST_BINS[:-1])
    gauss = np.exp(-0.5 * centers ** 2) / np.sqrt(2 * np.pi)
    for j, (m, d) in enumerate(results.items()):
        s = d.summary()
        lab = joint[::d.step, ::d.step]
        ax = axes[0, j]
        im0 = ax.imshow(100 * d.stats.paint(lab, d.stats.width / np.median(d.stats.width) - 1), origin="lower",
                        cmap=cmap, vmin=-15, vmax=15, interpolation="nearest")
        ax.set_title(f"{MODELS.get(m, m)}\nG width per joint region: rms {s['g_width_rms_pct']}%, median "
                     f"{s['g_width_median']:.3f}", fontsize=9)
        ax = axes[1, j]
        im1 = ax.imshow(d.stats.paint(lab, d.stats.offset), origin="lower", cmap=cmap, vmin=-0.15, vmax=0.15,
                        interpolation="nearest")
        ax.set_title(f"G offset per joint region: mean {s['g_offset_mean']:+.3f},\nscatter {s['g_offset_rms']:.3f}, "
                     f"range {s['g_offset_range'][0]:+.3f} to {s['g_offset_range'][1]:+.3f}", fontsize=9)
        ax = axes[2, j]
        ax.imshow(np.clip(d.preview, -3, 8), origin="lower", cmap="gray_r", vmin=-3, vmax=8, interpolation="nearest")
        t0 = next(iter(d.false))
        if len(d.positions):
            ax.scatter(d.positions[:, 1] / d.step, d.positions[:, 0] / d.step, s=22, facecolors="none",
                       edgecolors="#d62728", lw=0.8, label=f"negated G > {t0:g}")
            ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
        f, n = s["false_groups"], s["data_groups"]
        ax.set_title(f"G and the false groups (negated G, >= {min_area} px)\n" +
                     ", ".join(f"> {t}: {f[t]} (data {n[t]})" for t in f), fontsize=9)
        ax = axes[3, j]
        for h, lbl, col in ((d.hist_blank, "data, blank sky", "#1f77b4"), (d.hist_negated, "negated, all", "#d62728")):
            ax.step(centers, np.maximum(h / max(h.sum(), 1) / np.diff(HIST_BINS), 1e-9), where="mid", color=col,
                    label=lbl)
        ax.plot(centers, gauss, "k--", lw=0.8, label="unit Gaussian")
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 1)
        ax.axvline(t0, color="0.5", lw=0.6)
        ax.set_xlabel("G (sigma)")
        ax.set_ylabel("density")
        ax.legend(fontsize=8, frameon=False)
        ax.set_title(f"G histograms; blank-sky width {s['g_width_all']:.3f}, offset {s['g_offset_all']:+.3f}",
                     fontsize=9)
    for ax in axes[:3].ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im0, ax=axes[0], shrink=0.8, label="G width / median - 1 (%)")
    fig.colorbar(im1, ax=axes[1], shrink=0.8, label="G offset (sigma)")
    fig.suptitle(title, fontsize=11)
    path = Path(path)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


@dataclass(frozen=True)
class NoiseCheckConfig:
    """Settings of a noise check (NoiseCheckConfig.load reads the TOML file; paths relative to it).

    Attributes:
        name, out, cache: run name, output directory, section cache (onecat.section.cut_section; a cache that holds
            <band>_sci.npy, <band>_wht.npy and <band>_regions.npy needs no mosaics).
        sci, wht, regions: file patterns with {key} and {band}, as in the strategy configs (regions: mophongo PSF
            region maps, GeoJSON; optional).
        bands: {band: file-name key}. region: (x0, y0, width, height) in mosaic pixels, zero-based.
        models: noise models (MODELS). thresholds, min_area: false groups. mask_sigma: blank sky for the scores.
        min_pixels: blank pixels a region needs. cell: checkerboard cell (px). tile: tile size (px; 0: none).
        detect: DetectConfig of the detection images (its noise is set per model).
    """

    name: str
    out: Path
    cache: Path
    sci: str
    wht: str
    bands: dict[str, str]
    region: tuple[int, int, int, int]
    regions: str | None = None
    models: list[str] = field(default_factory=lambda: list(MODELS))
    thresholds: list[float] = field(default_factory=lambda: [4.0, 5.0])
    min_area: int = 5
    mask_sigma: float = MASK_SIGMA
    min_pixels: int = 5000
    cell: int = 64
    tile: int = 256
    detect: DetectConfig = field(default_factory=DetectConfig)
    source: Path | None = None

    @classmethod
    def load(cls, path: str | Path) -> NoiseCheckConfig:
        path = Path(path).resolve()
        d = tomllib.loads(path.read_text())
        rel = lambda p: (path.parent / p).resolve() if not Path(p).is_absolute() else Path(p)
        data, chk = d["data"], d.get("check", {})
        unknown = set(chk) - {"models", "thresholds", "min_area", "mask_sigma", "min_pixels", "cell", "tile"}
        if unknown:
            raise ValueError(f"[check]: unknown keys {sorted(unknown)}")
        cfg = cls(name=d["name"], out=rel(d["out"]), cache=rel(d["cache"]), sci=str(rel(data["sci"])),
                  wht=str(rel(data["wht"])), regions=str(rel(data["regions"])) if "regions" in data else None,
                  bands={b.lower(): k for b, k in data["bands"].items()},
                  region=tuple(int(v) for v in data["region"]),
                  detect=DetectConfig(**d.get("detect", {})), source=path,
                  **{k: v for k, v in chk.items()})
        if set(cfg.models) - set(MODELS):
            raise ValueError(f"[check] models: unknown {sorted(set(cfg.models) - set(MODELS))}; known {list(MODELS)}")
        return cfg


def run(cfg: NoiseCheckConfig) -> dict:
    """Both checks on the section of cfg; writes noise_check.json, regions.ecsv, band_width.png, band_offset.png and
    detection.png into cfg.out and returns the content of noise_check.json."""
    from astropy.table import Table

    from onecat.logs import step
    from onecat.section import cut_section
    from onecat.significance import gaussian_kernel
    from onecat.strategy import code_version
    from onecat.templates import default_bank

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {b: (cfg.sci.format(key=k, band=b), cfg.wht.format(key=k, band=b)) for b, k in cfg.bands.items()}
    region_files = None if cfg.regions is None else \
        {b: Path(cfg.regions.format(key=k, band=b)) for b, k in cfg.bands.items()}
    with step(log, "section"):
        bands = cut_section(files, cfg.region, cfg.cache, region_files)
    kernel = gaussian_kernel(cfg.detect.kernel_fwhm)
    x0, y0, w, h = cfg.region
    res = {"name": cfg.name, "code_version": code_version(), "config": str(cfg.source), "region": list(cfg.region),
           "bands": list(bands.names), "models": cfg.models, "kernel_fwhm": cfg.detect.kernel_fwhm,
           "mask_sigma": cfg.mask_sigma, "min_pixels": cfg.min_pixels, "cell": cfg.cell, "band_noise": {},
           "detection_noise": {}}
    rows = []
    band_res, maps = {}, {}
    for i, b in enumerate(bands.names):
        sci, wht = bands.read_band(i)
        reg = bands.region_window(i)
        with step(log, f"{b}: noise per exposure region"):
            bn = band_noise(sci, wht, reg, kernel, cfg.models, cfg.mask_sigma, cfg.cell, cfg.min_pixels, cfg.tile, b)
        band_res[b] = bn
        maps[b] = reg if reg is not None else np.where(wht > 0, 0, -1)
        res["band_noise"][b] = {"blank_fraction": round(bn.blank_fraction, 3), "stat": bn.stat,
                                **{m: s.summary() | {"fitted": bn.params[m]} for m, s in bn.stats.items()},
                                **({f"tiles_{cfg.tile}px": bn.tiles.summary()} if bn.tiles is not None else {})}
        for m, s in bn.stats.items():
            rows += [("band", b, m, int(r), int(n), float(md), float(wd)) for r, n, md, wd in
                     zip(s.ids, s.n, s.median, s.width, strict=True)]
    where = f"section {w} x {h} px at ({x0}, {y0}); Gaussian FWHM {cfg.detect.kernel_fwhm:g} px"
    sub = (f"half B of a {cfg.cell} px checkerboard (fits on half A); blank sky outside z > {cfg.mask_sigma:g} grown 5 px; "
           f"gray: fewer than {cfg.min_pixels} blank pixels; stat.: error of one region or tile")
    band_figure(band_res, maps, out / "band_width.png", "width", f"Noise width per exposure region; {where}\n{sub}",
                cfg.tile)
    band_figure(band_res, maps, out / "band_offset.png", "offset",
                f"Background offset per exposure region\n{where}\n{sub}", cfg.tile)
    del band_res
    lacking = [b for i, b in enumerate(bands.names) if bands.region_window(i, 0, 1) is None]
    check(log, not lacking, "no exposure region map for %s: they count as one region in the joint map", lacking)
    joint = joint_regions([maps[b] for b in bands.names])
    bank = default_bank(bands.names)
    det_res = {}
    for m in cfg.models:
        if m == "regions" and len(lacking) == len(bands.names):
            continue
        with step(log, f"detection with noise {m}"):
            det_res[m] = detection_noise(bands, bank, cfg.detect, m, joint, cfg.thresholds, cfg.min_area,
                                         cfg.mask_sigma, min_pixels=cfg.min_pixels)
        res["detection_noise"][m] = det_res[m].summary()
        s = det_res[m].stats
        rows += [("detection", "+".join(bands.names), m, int(r), int(n), float(md), float(wd)) for r, n, md, wd in
                 zip(s.ids, s.n, s.median, s.width, strict=True)]
    detection_figure(det_res, joint, out / "detection.png",
                     f"Detection with {len(det_res)} noise models; {where}; bands {', '.join(b.upper() for b in bands.names)}",
                     cfg.min_area)
    t = Table(rows=rows, names=("check", "band", "model", "region", "n_blank", "median", "width"))
    t["offset"] = t["median"] / t["width"]
    t.meta.update({"name": cfg.name, "code_version": res["code_version"], "region": list(cfg.region)})
    t.write(out / "regions.ecsv", overwrite=True)
    (out / "noise_check.json").write_text(json.dumps(res, indent=1))
    log.info("wrote %s: noise_check.json, regions.ecsv, band_width.png, band_offset.png, detection.png", out)
    return res
