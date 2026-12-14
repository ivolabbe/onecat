"""Noise and background checks per exposure region and per tile: is the detection noise right everywhere in a section?

A calibrated noise model gives a smoothed S/N of width 1 and offset 0 on blank sky everywhere. A model is a
DetectConfig noise with its options, named <noise>[@pixel][+sky] (NoiseModel.parse):

    weight                  rms = 1 / sqrt(wht), no reweighting
    weight_classes          rms = 1 / sqrt(wht) x the factor of the pixel's weight class (noise.weight_classes)
    texp_classes            rms = 1 / sqrt(wht) x the factor of the exposure-time class of the pixel's overlap region
                            (needs exposure-time maps: [data] layout)
    overlap_regions         rms = 1 / sqrt(wht) x the factor of the pixel's overlap region (onecat's default)
    aperpy                  aperpy's renormalization (noise.aperpy_factors: weight classes, Gaussian fit to the negative
                            half of the pixel histogram, pixel scale)

weight_classes, texp_classes and overlap_regions measure their factors at the scale of the detection kernel (noise.region_noise_factors
on the matched-filter S/N), or with @pixel on single pixels (no correlations); +sky subtracts the sky of every class or
region (DetectConfig.subtract_sky; onecat's detection default is overlap_regions+sky).

band_noise: per band and model, z = the matched-filter S/N of the detection Gaussian K for that rms (noise.matched_snr),
its width (noise.lower_half_sigma: median - 15.87th percentile, which faint sources barely reach) and offset (median
over width) per exposure region and per tile, on blank sky. Models are fitted on half A of a checkerboard and scored on
half B. detection_noise: the same for G of the detection image (DetectionImage.build) with the model as its noise, per
joint exposure region and per tile, and connected groups above thresholds in the negated G (false detections) and in G.
Models are compared at equal false detections too: per model, the threshold on G with as many false groups as the
reference model (regions) has at the first threshold, and the detections there (threshold_for_false). A calibrated
noise only moves the threshold; at equal false detections what counts is the order of the pixels in G (the relative
weights of bands and regions) and the shape of the false tail.

noise_stats gives several estimators of the offset (median, clipped mean, mode) and of the width (p16, MAD, clipped
std, upper half), and the negative tails against a Gaussian's, so that a bias or an outlier excess does not hide behind
one estimator.

Blank sky: noise.blank_sky, the same as detection's noise "regions": no mask in pass 0, then clips below -5 and above
mask_sigma (default 3.5) times the width around the median, grown 3 px, repeated until the width settles. No absolute
level enters, so the mask is at the same significance for every model. On a mock of correlated noise
(onecat.noisemock) it biases the width by 0.2% on pure noise; faint sources below the clip widen it by 2-3%. run
removes the bad native pixels (Bands.remove_bad_pixels) before every model.

run: both checks on the section of a NoiseCheckConfig (TOML); writes noise_check.json, regions.ecsv, stats.md and the
figures band_width.png, band_offset.png, maps.png and detection.png. CLI: onecat noise-check <config.toml>.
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
    CLIP_GROW,
    CLIP_HIGH,
    aperpy_factors,
    blank_sky,
    footprint_inner,
    lower_half_sigma,
    matched_snr,
    region_noise_factors,
    region_rms,
    rescaled_rms,
    weight_classes,
)

log = logging.getLogger(__name__)

MODELS = ["weight", "weight_classes", "overlap_regions", "overlap_regions+sky", "aperpy"]     # the default models
HIST_BINS = np.linspace(-6.0, 8.0, 141)
MASK_SIGMA = CLIP_HIGH             # blank sky: upper clip of noise.blank_sky (module docstring)
EDGE = 20                          # px nearer the edge of the data are not measured
TAILS = (3.0, 4.0, 5.0)            # negative tails of noise_stats, in units of the width
CLIPPED_STD = 0.98658              # std of a unit Gaussian truncated at +-3


@dataclass(frozen=True)
class NoiseModel:
    """A noise model of the check: a DetectConfig noise with its scale and sky (module docstring).

    Attributes:
        name: <noise>[@pixel][+sky], e.g. "overlap_regions+sky" or "weight_classes@pixel".
        noise: DetectConfig.noise.
        scale: DetectConfig.noise_scale ("kernel" or "pixel"; aperpy: always its pixel scale).
        sky: DetectConfig.subtract_sky.
    """

    name: str
    noise: str
    scale: str = "kernel"
    sky: bool = False

    @classmethod
    def parse(cls, name: str) -> NoiseModel:
        from onecat.config import NOISE

        base, sky = (name[:-4], True) if name.endswith("+sky") else (name, False)
        noise, _, scale = base.partition("@")
        scale = scale or "kernel"
        if noise not in NOISE:
            raise ValueError(f"noise model {name!r}: unknown noise {noise!r}, one of {NOISE}")
        if scale not in ("kernel", "pixel"):
            raise ValueError(f"noise model {name!r}: scale must be kernel or pixel, not {scale!r}")
        measured = noise in ("weight_classes", "texp_classes", "overlap_regions")
        if (sky or scale != "kernel") and not measured:
            raise ValueError(f"noise model {name!r}: @pixel and +sky apply to the classes and overlap_regions")
        return cls(name=name, noise=noise, scale=scale, sky=sky)

    @property
    def label(self) -> str:
        """A description for tables and figures."""
        if self.noise == "weight":
            return "1/sqrt(wht)"
        if self.noise == "aperpy":
            return "aperpy: weight classes, pixel scale"
        what = {"overlap_regions": "overlap regions", "weight_classes": "weight classes",
                "texp_classes": "exposure-time classes"}[self.noise]
        return f"{what}, {self.scale} scale" + (", sky subtracted" if self.sky else "")

    def detect(self, cfg: DetectConfig) -> DetectConfig:
        """cfg with this model's noise."""
        return replace(cfg, noise=self.noise, noise_scale=self.scale, subtract_sky=self.sky)


def label(name: str) -> str:
    """The description of a model name (NoiseModel.label)."""
    return NoiseModel.parse(name).label


def reference_model(models: Sequence[str]) -> str:
    """The model that sets the false count of the equal-false comparison: onecat's default if present."""
    return next((m for m in ("overlap_regions+sky", "overlap_regions") if m in models), models[0])


@dataclass(frozen=True)
class RegionStats:
    """Median and width of an image on blank sky, per region or tile (region_stats).

    Attributes:
        ids: (R,) labels of the regions with enough blank pixels.
        n: (R,) blank pixels per region.
        median, width: (R,) median and lower-half sigma (noise.lower_half_sigma) per region.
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
    stats = [lower_half_sigma(v[s:s + k]) for s, k in zip(start[keep], n[keep], strict=True)]
    med = np.array([s[0] for s in stats], float)
    wid = np.array([s[1] for s in stats], float)
    return RegionStats(ids=ids[keep], n=n[keep], median=med, width=wid)


def noise_stats(image: np.ndarray, valid: np.ndarray, high: float = MASK_SIGMA) -> dict:
    """Offset and width of an image's noise by several estimators, and its negative tails.

    Blank sky as noise.blank_sky (clips at -5 and +high, grown 3 px). Widths (image units): p16 (median - 15.87th
    percentile, noise.lower_half_sigma), mad ((median - 25th percentile) / 0.6745), clipped_std (std within the
    median +-3 x p16, over its value for a Gaussian) and upper (84.13th percentile - median: faint sources widen it).
    Offsets (units of p16): median, clipped_mean, and mode (vertex of a parabola fitted to the log histogram within
    0.5 x p16 of its peak). Tails: on the valid pixels outside the sources (the upper clip grown, no lower clip), the
    fraction below median - k x p16 for k in TAILS, and its ratio to a Gaussian's.
    """
    from scipy import ndimage
    from scipy.special import ndtr

    bs = blank_sky(image, valid, high=high)
    v = image[bs.mask]
    med, w = bs.median, bs.width
    q25, q84 = np.percentile(v, [25.0, 84.135])
    near = np.abs(v - med) < 3 * w
    h, e = np.histogram(v, bins=np.linspace(med - 3 * w, med + 3 * w, 121))
    c = 0.5 * (e[1:] + e[:-1])
    peak = c[np.argmax(ndimage.uniform_filter1d(h.astype(float), 5))]
    fit = (np.abs(c - peak) < 0.5 * w) & (h > 0)
    a, b, _ = np.polyfit(c[fit], np.log(h[fit]), 2)
    mode = -b / (2 * a) if a < 0 else peak
    free = valid & ~ndimage.binary_dilation(image > med + high * w, iterations=CLIP_GROW)
    vf = image[free]
    out = {"blank_fraction": float(bs.mask.sum() / valid.sum()),
           "width_p16": w, "width_mad": (med - q25) / 0.6744897501960817,
           "width_clipped_std": float(v[near].std()) / CLIPPED_STD, "width_upper": float(q84 - med),
           "offset_median": med / w, "offset_clipped_mean": float(v[near].mean()) / w, "offset_mode": float(mode) / w}
    for k in TAILS:
        f = float(np.mean(vf < med - k * w))
        out[f"below_{k:g}"] = f
        out[f"below_{k:g}_vs_gauss"] = f / float(ndtr(-k))
    return out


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
    """The matched-filter S/N of `kernel` for that rms, K * (sci / rms^2) / sqrt(K^2 * (1 / rms^2)) (noise.matched_snr):
    unit width for white noise of that rms (0 where rms is not finite; float32)."""
    ok = np.isfinite(rms) & (rms > 0)
    return matched_snr(sci, np.where(ok, 1.0 / np.where(ok, rms, 1.0) ** 2, 0.0), kernel)


def inner_coverage(cov: np.ndarray, edge: int = EDGE) -> np.ndarray:
    """Pixels of cov farther than `edge` px from its outer border (noise.footprint_inner: holes do not count)."""
    return footprint_inner(cov, edge)


def model_rms(model: str, sci: np.ndarray, wht: np.ndarray, kernel: np.ndarray, blank: np.ndarray,
              use: np.ndarray | None = None, regions: np.ndarray | None = None, min_pixels: int = 40000,
              n_classes: int = 2, texp: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Per-pixel rms and sky of a noise model (NoiseModel name), fitted on the pixels in `use` (default all): the
    factors of weight classes or overlap regions on its blank pixels at the model's scale, aperpy's factors on all its
    pixels (as aperpy). Without a region map the band is one region.

    Returns:
        (rms, sky, fitted parameters): sky is the image to subtract from the science (+sky), else None.
    """
    m = NoiseModel.parse(model)
    use = np.ones(wht.shape, bool) if use is None else use
    good = (wht > 0) & np.isfinite(wht)
    base = np.where(good, 1.0 / np.sqrt(np.where(good, wht, 1.0)), np.inf).astype(np.float32)
    if m.noise == "weight":
        return base, None, {}
    if m.noise == "aperpy":
        nf = aperpy_factors(sci, np.where(use, wht, 0.0), n_classes)
        return rescaled_rms(wht, nf), None, {"thresholds": np.round(nf.thresholds, 2).tolist(),
                                             "factors": np.round(nf.factors, 4).tolist()}
    if m.noise == "weight_classes":
        thresholds, _ = weight_classes(np.where(use, wht, 0.0), n_classes)
        labels = np.where(good, np.digitize(np.where(good, wht, 0.0), thresholds), -1)
    elif m.noise == "texp_classes":
        if texp is None:
            raise ValueError("noise model texp_classes needs the band's exposure-time map ([data] layout)")
        thresholds, _ = weight_classes(np.where(use & good, texp, 0.0), n_classes)
        labels = np.where(good & (texp > 0), np.digitize(texp, thresholds), -1)
    else:
        labels = np.where(good, 0, -1) if regions is None else regions
    rn = region_noise_factors(sci, wht, labels, mask=~(blank & use), kernel=kernel if m.scale == "kernel" else None,
                              min_pixels=min_pixels, edge=0)
    sky = None
    if m.sky:
        lev = rn.sky()
        inside = (labels >= 0) & (labels < len(lev))
        sky = np.where(inside, lev[np.where(inside, labels, 0)], 0.0).astype(np.float32)
    fm = rn.factors[rn.measured]
    return region_rms(wht, labels, rn), sky, {"fitted": int(rn.measured.sum()),
                                              "factor_median": round(float(np.median(fm)), 4) if len(fm) else None}


@dataclass(frozen=True)
class BandNoise:
    """band_noise of one band.

    Attributes:
        stats: {model: RegionStats of z per exposure region on half B}.
        tiles: {model: RegionStats of z per tile on half B} (empty without tiles).
        summary: {model: noise_stats of z on half B}.
        params: {model: fitted parameters}.
        blank_fraction: blank share of the covered pixels.
        stat: statistical error of one region's (and one tile's) width (percent) and offset (sigma): half_errors of
            the weight model, {"regions": {...}, "tiles": {...}}.
    """

    stats: dict[str, RegionStats]
    tiles: dict[str, RegionStats]
    summary: dict[str, dict]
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
               min_pixels: int = 5000, tile: int = 128, name: str = "band",
               fit_min_pixels: int = 40000, n_classes: int = 2, texp: np.ndarray | None = None) -> BandNoise:
    """Width and offset of z per exposure region and per tile, and noise_stats, for each noise model; fits on half A
    of a cell px checkerboard (regions with at least fit_min_pixels / 2 pixels there: the regions detection fits with
    fit_min_pixels on all pixels), scores on half B (regions and tiles with at least min_pixels blank pixels). Blank sky: noise.blank_sky of z for the weight map, upper clip
    mask_sigma. Without a region map the whole band is one region (warning)."""
    cov = (wht > 0) & np.isfinite(wht) & np.isfinite(sci)
    sci = np.where(cov, sci, 0.0).astype(np.float32)
    base = np.where(cov, 1.0 / np.sqrt(np.where(cov, wht, 1.0)), np.inf)
    z_weight = smoothed_snr(sci, base, kernel)
    inner = inner_coverage(cov)
    blank = blank_sky(z_weight, inner, high=mask_sigma).mask
    half_b = checkerboard(sci.shape, cell)
    check(log, regions is not None, "%s: no exposure region map: the band is one region", name)
    labels = np.where(cov, 0, -1) if regions is None else regions
    tiles_lab = tile_labels(sci.shape, tile) if tile else None
    tile_min = min(min_pixels, tile * tile // 8) if tile else 0
    stat = {"regions": half_errors(z_weight, labels, blank, half_b, min_pixels)}
    if tile:
        stat["tiles"] = half_errors(z_weight, tiles_lab, blank, half_b, tile_min)
    del z_weight
    log.debug("%s: statistical error of one region %s, of one tile %s", name, stat["regions"], stat.get("tiles"))
    stats, tiles, summary, params = {}, {}, {}, {}
    for m in models:
        rms, sky, params[m] = model_rms(m, sci, wht, kernel, blank, use=~half_b, regions=regions,
                                        min_pixels=fit_min_pixels // 2, n_classes=n_classes, texp=texp)
        z = smoothed_snr(sci if sky is None else sci - sky, rms, kernel)
        stats[m] = region_stats(z, labels, blank & half_b, min_pixels)
        if tile:
            tiles[m] = region_stats(z, tiles_lab, blank & half_b, tile_min)
        summary[m] = noise_stats(z, inner & half_b, mask_sigma)
        s = stats[m].summary()
        log.info("%s %-14s: %d regions, width median %.3f, rms %.2f%%; offset %+.3f sigma, scatter %.3f %s", name, m,
                 s["regions"], s.get("width_median", np.nan), s.get("width_rms_pct", np.nan),
                 s.get("offset_mean", np.nan), s.get("offset_rms", np.nan), params[m] or "")
    ref = reference_model(list(stats)) if stats else None
    if ref in ("overlap_regions", "overlap_regions+sky") and len(stats[ref].ids):
        check_range(log, f"{name}: median width of z with the {ref} model", float(np.median(stats[ref].width)),
                    0.95, 1.05, why="its factors are fitted on the other half of the same regions")
    return BandNoise(stats=stats, tiles=tiles, summary=summary, params=params,
                     blank_fraction=float(blank[cov].mean()), stat=stat)


@dataclass(frozen=True)
class DetectionNoise:
    """detection_noise of one noise model.

    Attributes:
        model: the noise model.
        stats: RegionStats of G per joint exposure region.
        tiles: RegionStats of G per tile (None without tiles).
        noise: noise_stats of G.
        false, data: {threshold: groups of at least min_area px} in the negated G and in G.
        positions: (N, 2) row, column of the false groups at the first threshold.
        equal_false: {"target", "threshold", "false", "data", "data_range"}: the threshold with at most `target` false
            groups and the detections there; data_range: the detections at target + sqrt(target) and target -
            sqrt(target) false groups (empty without a target).
        preview, step: G sampled every step px, for figures.
        hist_blank, hist_negated: counts of G on blank sky and of the negated G, on HIST_BINS.
    """

    model: str
    stats: RegionStats
    tiles: RegionStats | None
    noise: dict
    false: dict[float, int]
    data: dict[float, int]
    positions: np.ndarray
    preview: np.ndarray
    step: int
    hist_blank: np.ndarray
    hist_negated: np.ndarray
    equal_false: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {"g": {k: round(float(v), 6 if k.startswith("below") else 4) for k, v in self.noise.items()},
                **{"g_" + k: v for k, v in self.stats.summary().items()},
                **({} if self.tiles is None else {"g_tiles_" + k: v for k, v in self.tiles.summary().items()}),
                "false_groups": {f"{t:g}": n for t, n in self.false.items()},
                "data_groups": {f"{t:g}": n for t, n in self.data.items()},
                "equal_false": self.equal_false}


def threshold_for_false(neg: np.ndarray, valid: np.ndarray, target: int, min_area: int = 5, lo: float = 2.0,
                        hi: float = 40.0, iters: int = 30) -> float:
    """The lowest threshold on G (to 1e-8 of the bracket) with at most `target` connected groups of at least min_area
    px of valid pixels in the negated G, by bisection (the count falls with the threshold)."""
    if _groups((neg > hi) & valid, min_area)[0] > target:
        raise ValueError(f"more than {target} false groups even above {hi}")
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _groups((neg > mid) & valid, min_area)[0] > target:
            lo = mid
        else:
            hi = mid
    return hi


def _equal_false(g: np.ndarray, neg: np.ndarray, valid: np.ndarray, target: int, min_area: int) -> dict:
    """threshold_for_false at target and target +- sqrt(target), and the detections in G there."""
    out = {"target": int(target)}
    data = []
    for n in (target + np.sqrt(target), target, max(target - np.sqrt(target), 0)):
        t = threshold_for_false(neg, valid, round(float(n)), min_area)
        data.append(_groups((g > t) & valid, min_area)[0])
        if n == target:
            out.update(threshold=round(t, 4), false=_groups((neg > t) & valid, min_area)[0], data=data[-1])
    out["data_range"] = [data[0], data[2]]
    return out


def _groups(mask: np.ndarray, min_area: int) -> tuple[int, np.ndarray]:
    """Connected groups of at least min_area px: (count, (N, 2) centers)."""
    from scipy import ndimage

    lab, _ = ndimage.label(mask)
    sizes = np.bincount(lab.ravel())
    keep = np.nonzero(sizes >= min_area)[0]
    keep = keep[keep > 0]
    pos = np.array(ndimage.center_of_mass(mask, lab, keep)) if len(keep) else np.zeros((0, 2))
    return len(keep), pos


def detection_noise(bands: Bands, bank: Sequence, cfg: DetectConfig, model: str, joint: np.ndarray,
                    thresholds: Sequence[float] = (4.0, 5.0), min_area: int = 5, mask_sigma: float = MASK_SIGMA,
                    edge: int = EDGE, min_pixels: int = 5000, tile: int = 128, preview: int = 1024,
                    equal_false: int | None = None) -> DetectionNoise:
    """G with a noise model: width and offset per joint exposure region and per tile on blank sky (noise.blank_sky of
    G, upper clip mask_sigma, edge px inside the common coverage), noise_stats of G, groups of the negated G and of G
    above each threshold, and with `equal_false` the threshold with that many false groups and the detections there
    (default: the false groups at the first threshold)."""
    from onecat.detimage import DetectionImage

    dcfg = NoiseModel.parse(model).detect(cfg)
    det = DetectionImage.build(bands, bank, dcfg)
    neg = DetectionImage.build(bands, bank, dcfg, negate=True, like=det)
    cov = np.all([bands.read_band(i)[1] > 0 for i in range(len(bands.names))], axis=0)
    inner = inner_coverage(cov, edge)
    bs = blank_sky(det.g, inner, high=mask_sigma)
    stats = region_stats(det.g, joint, bs.mask & (joint >= 0), min_pixels)
    tiles = region_stats(det.g, tile_labels(det.g.shape, tile), bs.mask, min(min_pixels, tile * tile // 8)) \
        if tile else None
    false, data, positions = {}, {}, np.zeros((0, 2))
    for j, t in enumerate(thresholds):
        false[float(t)], pos = _groups((neg.g > t) & cov, min_area)
        data[float(t)], _ = _groups((det.g > t) & cov, min_area)
        if j == 0:
            positions = pos
    step = max(1, max(det.g.shape) // preview)
    target = false[float(thresholds[0])] if equal_false is None else equal_false
    eq = _equal_false(det.g, neg.g, cov, target, min_area) if target > 0 else {}
    out = DetectionNoise(model=model, stats=stats, tiles=tiles, noise=noise_stats(det.g, inner, mask_sigma),
                         false=false, data=data, positions=positions, preview=det.g[::step, ::step].copy(), step=step,
                         hist_blank=np.histogram(det.g[bs.mask], HIST_BINS)[0],
                         hist_negated=np.histogram(neg.g[inner], HIST_BINS)[0], equal_false=eq)
    s, g = out.summary(), out.noise
    log.info("detection %-14s: G width %.3f (mad %.3f, clipped std %.3f), offset %+.3f (clipped mean %+.3f, mode "
             "%+.3f); per joint region width rms %.2f%%, offset scatter %.3f; tiles width rms %.2f%%, offset scatter "
             "%.3f; below -5: %.1f x Gaussian; false groups %s, data groups %s; equal false %s", model, g["width_p16"],
             g["width_mad"], g["width_clipped_std"], g["offset_median"], g["offset_clipped_mean"], g["offset_mode"],
             s.get("g_width_rms_pct", np.nan), s.get("g_offset_rms", np.nan), s.get("g_tiles_width_rms_pct", np.nan),
             s.get("g_tiles_offset_rms", np.nan), g["below_5_vs_gauss"], s["false_groups"], s["data_groups"], eq)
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
                quantity: str = "width", title: str = "") -> Path:
    """Maps per band (rows) and model (columns): width / median - 1 (%) or offset (sigma), per exposure region on
    half B; gray: too few blank pixels."""
    plt = _plt()
    cmap = _cmap()
    lim, scale, unit = (20.0, 100.0, "z width / model median - 1 (%)") if quantity == "width" else \
        (0.15, 1.0, "z offset, median / width (sigma)")
    names = list(results)
    ncol = max(1, max(len(r.stats) for r in results.values()))
    fig, axes = plt.subplots(len(names), ncol, figsize=(3.3 * ncol, 3.4 * len(names)), squeeze=False,
                             constrained_layout=True)
    im = None
    for row, b in zip(axes, names, strict=True):
        r = results[b]
        lab = regions[b]
        step = max(1, max(lab.shape) // 1024)
        err = r.stat.get("regions", {})
        for ax in row:
            ax.set_axis_off()
        for ax, (m, s) in zip(row, r.stats.items(), strict=False):
            ax.set_axis_on()
            vals = s.width / np.median(s.width) - 1 if quantity == "width" else s.offset
            im = ax.imshow(scale * s.paint(lab[::step, ::step], vals), origin="lower", cmap=cmap, vmin=-lim,
                           vmax=lim, interpolation="nearest")
            sm = s.summary()
            t = (f"rms {sm['width_rms_pct']}% (stat. {err.get('width_pct')}%), median {sm['width_median']:.3f}"
                 if quantity == "width" else
                 f"mean {sm['offset_mean']:+.3f}, scatter {sm['offset_rms']:.3f} (stat. {err.get('offset')})") \
                if sm["regions"] else "no regions"
            ax.set_title(f"{b.upper()}, {label(m)}\n{t}", fontsize=8.5)
            ax.set_xticks([])
            ax.set_yticks([])
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.6, label=unit)
    fig.suptitle(title, fontsize=10)
    path = Path(path)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def maps_figure(det: Mapping[str, DetectionNoise], bands: Mapping[str, BandNoise], shape: tuple[int, int], tile: int,
                path: str | Path, title: str = "") -> Path:
    """Tile maps, one row per model: the width of G and of z per band relative to their median (%), and their offset
    (median / width, sigma); the titles give the median width, which is 1 for a calibrated model."""
    plt = _plt()
    cmap = _cmap()
    models = list(det)
    ncol = 2 * (1 + len(bands))
    fig, axes = plt.subplots(len(models), ncol, figsize=(2.6 * ncol, 2.9 * len(models)), squeeze=False,
                             constrained_layout=True)
    lab = tile_labels(shape, tile)[::tile, ::tile]
    im_w = im_o = None
    for row, m in zip(axes, models, strict=True):
        panels = [("G", det[m].tiles)] + [(b.upper(), bn.tiles.get(m)) for b, bn in bands.items()]
        for k, (name, s) in enumerate(panels):
            aw, ao = row[2 * k], row[2 * k + 1]
            for ax in (aw, ao):
                ax.set_xticks([])
                ax.set_yticks([])
            if s is None or not len(s.ids):
                aw.set_axis_off()
                ao.set_axis_off()
                continue
            sm = s.summary()
            im_w = aw.imshow(100 * s.paint(lab, s.width / np.median(s.width) - 1), origin="lower", cmap=cmap,
                             vmin=-15, vmax=15, interpolation="nearest")
            im_o = ao.imshow(s.paint(lab, s.offset), origin="lower", cmap=cmap, vmin=-0.3, vmax=0.3,
                             interpolation="nearest")
            aw.set_title(f"{label(m) if k == 0 else ''}\n{name} width: median {sm['width_median']:.3f}, "
                         f"rms {sm['width_rms_pct']}%", fontsize=7.5, loc="left")
            ao.set_title(f"{name} offset: mean {sm['offset_mean']:+.3f}, rms {sm['offset_rms']:.3f}", fontsize=7.5)
    if im_w is not None:
        fig.colorbar(im_w, ax=axes[:, 0::2], shrink=0.6, label=f"width per {tile} px tile / median - 1 (%)",
                     location="left")
        fig.colorbar(im_o, ax=axes[:, 1::2], shrink=0.6, label="offset per tile, median / width (sigma)",
                     location="right")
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
    im0 = im1 = None
    for j, (m, d) in enumerate(results.items()):
        s, g = d.summary(), d.noise
        lab = joint[::d.step, ::d.step]
        if s.get("g_regions"):
            ax = axes[0, j]
            im0 = ax.imshow(100 * d.stats.paint(lab, d.stats.width / np.median(d.stats.width) - 1), origin="lower",
                            cmap=cmap, vmin=-15, vmax=15, interpolation="nearest")
            ax.set_title(f"{label(m)}\nG width per joint region: rms {s['g_width_rms_pct']}%, median "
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
        f, n, eq = s["false_groups"], s["data_groups"], d.equal_false
        ax.set_title(f"G and the false groups (negated G, >= {min_area} px)\n" +
                     ", ".join(f"> {t}: {f[t]} (data {n[t]})" for t in f) +
                     (f"\n{eq['target']} false at G > {eq['threshold']:.2f}: data {eq['data']} "
                      f"({eq['data_range'][0]}-{eq['data_range'][1]})" if eq else ""), fontsize=9)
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
        ax.set_title(f"G histograms; blank-sky width {g['width_p16']:.3f}, offset {g['offset_median']:+.3f}",
                     fontsize=9)
    for ax in axes[:3].ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    if im0 is not None:
        fig.colorbar(im0, ax=axes[0], shrink=0.8, label="G width / median - 1 (%)")
        fig.colorbar(im1, ax=axes[1], shrink=0.8, label="G offset (sigma)")
    fig.suptitle(title, fontsize=11)
    path = Path(path)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def stats_table(det: Mapping[str, DetectionNoise], bands: Mapping[str, BandNoise]) -> str:
    """Markdown tables of noise_stats per model: G, then every band."""
    keys = [("width_p16", "width p16", ".3f"), ("width_mad", "width MAD", ".3f"),
            ("width_clipped_std", "width clipped std", ".3f"), ("width_upper", "width upper", ".3f"),
            ("offset_median", "offset median", "+.3f"), ("offset_clipped_mean", "offset clipped mean", "+.3f"),
            ("offset_mode", "offset mode", "+.3f")] + \
        [(f"below_{k:g}_vs_gauss", f"below -{k:g} / Gaussian", ".2f") for k in TAILS]
    out = []
    blocks = [("G", {m: d.noise for m, d in det.items()}, True)] + \
        [(b, bn.summary, False) for b, bn in bands.items()]
    for name, rows, is_g in blocks:
        extra = ["tiles width rms (%)", "tiles offset rms", "false > 4", "false > 5", "threshold at equal false",
                 "detections at equal false (range)"] if is_g else \
            ["regions width rms (%)", "regions offset rms", "tiles width rms (%)", "tiles offset rms"]
        out.append(f"\n### {name.upper()}\n")
        out.append("| model | " + " | ".join(k[1] for k in keys) + " | " + " | ".join(extra) + " |")
        out.append("|---" * (1 + len(keys) + len(extra)) + "|")
        for m, st in rows.items():
            cells = [format(st[k], f) for k, _, f in keys]
            if is_g:
                s = det[m].summary()
                eq = s["equal_false"]
                cells += [str(s.get("g_tiles_width_rms_pct")), str(s.get("g_tiles_offset_rms")),
                          str(s["false_groups"].get("4")), str(s["false_groups"].get("5")),
                          f"{eq['threshold']:.2f} ({eq['target']} false)" if eq else "",
                          f"{eq['data']} ({eq['data_range'][0]}-{eq['data_range'][1]})" if eq else ""]
            else:
                r, t = bands[name].stats[m].summary(), (bands[name].tiles[m].summary() if m in bands[name].tiles
                                                        else {})
                cells += [str(r.get("width_rms_pct")), str(r.get("offset_rms")), str(t.get("width_rms_pct")),
                          str(t.get("offset_rms"))]
            out.append(f"| {label(m)} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


@dataclass(frozen=True)
class NoiseCheckConfig:
    """Settings of a noise check (NoiseCheckConfig.load reads the TOML file; paths relative to it).

    Attributes:
        name, out, cache: run name, output directory, section cache (onecat.section.cut_section; a cache that holds
            <band>_sci.npy, <band>_wht.npy and <band>_regions.npy needs no mosaics).
        sci, wht, regions: file patterns with {key} and {band}, as in the strategy configs (regions: regionmap
            exposure region maps, GeoJSON; optional).
        layout: instead of regions, a field of exposure tables (onecat.layout.field_dir, e.g. "uds_n3.0"): overlap
            region and exposure-time maps of every band from its exposure table (section.cut_section).
        bands: {band: file-name key}. region: (x0, y0, width, height) in mosaic pixels, zero-based.
        models: noise models (NoiseModel names; default MODELS). thresholds, min_area: false groups. mask_sigma: upper clip of the blank sky.
        min_pixels: blank pixels a region needs to be scored (fits: detect.region_min_pixels, as detection).
        cell: checkerboard cell (px). tile: tile size of the maps (px; 0: none).
        detect: DetectConfig of the detection images (its noise is set per model).
        mock: with it (the TOML table [mock]) the run is a mock check (run_mock) learned from the section.
    """

    name: str
    out: Path
    cache: Path
    sci: str
    wht: str
    bands: dict[str, str]
    region: tuple[int, int, int, int]
    regions: str | None = None
    layout: str | None = None
    models: list[str] = field(default_factory=lambda: list(MODELS))
    thresholds: list[float] = field(default_factory=lambda: [4.0, 5.0])
    min_area: int = 5
    mask_sigma: float = MASK_SIGMA
    min_pixels: int = 5000
    cell: int = 64
    tile: int = 128
    detect: DetectConfig = field(default_factory=DetectConfig)
    source: Path | None = None
    mock: MockConfig | None = None

    @classmethod
    def load(cls, path: str | Path) -> NoiseCheckConfig:
        path = Path(path).resolve()
        d = tomllib.loads(path.read_text())
        rel = lambda p: (path.parent / p).resolve() if not Path(p).is_absolute() else Path(p)
        data, chk = d["data"], d.get("check", {})
        mock = MockConfig(**d["mock"]) if "mock" in d else None
        unknown = set(chk) - {"models", "thresholds", "min_area", "mask_sigma", "min_pixels", "cell", "tile"}
        if unknown:
            raise ValueError(f"[check]: unknown keys {sorted(unknown)}")
        cfg = cls(name=d["name"], out=rel(d["out"]), cache=rel(d["cache"]), sci=str(rel(data["sci"])),
                  wht=str(rel(data["wht"])), regions=str(rel(data["regions"])) if "regions" in data else None,
                  layout=data.get("layout"),
                  bands={b.lower(): k for b, k in data["bands"].items()},
                  region=tuple(int(v) for v in data["region"]),
                  detect=DetectConfig(**d.get("detect", {})), source=path, mock=mock,
                  **{k: v for k, v in chk.items()})
        for m in cfg.models:
            NoiseModel.parse(m)                                                     # raises on an unknown model
        return cfg


# ---------------------------------------------------------------------------------------------------------------------
# Mock check: the noise models on a survey mock learned from the section, scored against the true sources.
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class MockConfig:
    """The [mock] table of a noise-check config.

    Attributes:
        bands: Band names of the mock; with more names than data bands the data bands' noise repeats (default the
            data bands).
        seed: Random seed.
        sky: Add the data's sky per exposure region (else blank-sky median 0 in every region).
        source_density: Sources per px^2 (noisemock.SOURCE_DENSITY: 14000 per 2048^2).
        real_snr: Noiseless S/N over the bands (SurveyMock.source_snr) of the sources that count as recovered when
            their pixel lies in a group of G above the threshold.
        false_snr: A group whose peak has a noiseless S/N over the bands (SurveyMock.snr_map) below this is false: the
            noise made it.
        target: False groups of the equal-false comparison (default: those of the first model at the first threshold).
        layout: field of the exposure layouts (onecat.layout.field_dir: "uds_n3.0" or a directory): every mock band
            is built from its exposure table and per-region noise parameters instead of the data's weight map.
        learn: with layout: learn the parameters of the data bands on the section (written to <out>/noise);
            False: the field's own tables (<field>/noise). A band without parameters takes those of the band nearest
            in wavelength (warning).
    """

    bands: list[str] | None = None
    seed: int = 1
    sky: bool = True
    source_density: float = 14000 / 2048**2
    real_snr: float = 2.0
    false_snr: float = 1.0
    target: int | None = None
    layout: str | None = None
    learn: bool = True


@dataclass
class TruthCheck:
    """One noise model on the mock, scored against the true sources (truth_check).

    Attributes:
        model: Noise model.
        noise: noise_stats of G on the mock.
        groups, false, estimated, recovered: per threshold, groups of G (at least min_area px), groups whose peak
            has a noiseless S/N below false_snr, groups of the negated G (the model's own estimate of the false
            groups), real sources inside a group.
        equal_false: threshold with `target` false groups, the groups and real sources recovered there, and the
            recovered sources at target -+ sqrt(target) false groups.
    """

    model: str
    noise: dict
    groups: dict[float, int]
    false: dict[float, int]
    estimated: dict[float, int]
    recovered: dict[float, int]
    equal_false: dict

    def summary(self) -> dict:
        return {"model": self.model, "noise": {k: round(float(v), 4) for k, v in self.noise.items()},
                "groups": self.groups, "false": self.false, "estimated": self.estimated, "recovered": self.recovered,
                "equal_false": self.equal_false}


def truth_counts(g: np.ndarray, valid: np.ndarray, t: float, min_area: int, snr0: np.ndarray, false_snr: float,
                 iy: np.ndarray, ix: np.ndarray) -> tuple[int, int, int]:
    """(groups, false groups, real sources recovered) of G > t inside `valid`: groups of at least min_area px; a
    group is false when the noiseless S/N snr0 at its peak in G is below false_snr; a real source (iy, ix) is
    recovered when its pixel lies in a group."""
    from scipy import ndimage

    lab, n = ndimage.label((g > t) & valid)
    keep = np.bincount(lab.ravel(), minlength=n + 1) >= min_area
    keep[0] = False
    ids = np.nonzero(keep)[0]
    peaks = np.array(ndimage.maximum_position(g, lab, ids), int).reshape(-1, 2)
    false = int(np.sum(snr0[peaks[:, 0], peaks[:, 1]] < false_snr)) if len(ids) else 0
    return len(ids), false, int(keep[lab[iy, ix]].sum())


def threshold_for_truth(g: np.ndarray, valid: np.ndarray, target: int, min_area: int, snr0: np.ndarray,
                        false_snr: float, iy: np.ndarray, ix: np.ndarray, lo: float = 2.0, hi: float = 15.0) -> float:
    """The threshold on G with `target` false groups (truth_counts; bisection, the false count falls with t)."""
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if truth_counts(g, valid, mid, min_area, snr0, false_snr, iy, ix)[1] > target else (lo, mid)
    return hi


def truth_check(mock, bank: Sequence, cfg: DetectConfig, model: str, kernel: np.ndarray,
                thresholds: Sequence[float] = (4.0, 5.0), min_area: int = 5, real_snr: float = 2.0,
                false_snr: float = 1.0, target: int | None = None, edge: int = EDGE,
                snr0: np.ndarray | None = None) -> TruthCheck:
    """A noise model on a survey mock (noisemock.survey_mock): G and the negated G as in detection_noise, its
    false groups (noiseless S/N below false_snr at their peak) against the model's own estimate from the negated G,
    and the real sources (noiseless S/N >= real_snr) recovered at an equal number of false groups. snr0: the mock's
    snr_map, if already made."""
    from onecat.detimage import DetectionImage

    dcfg = NoiseModel.parse(model).detect(cfg)
    bands = mock.bands().remove_bad_pixels()
    det = DetectionImage.build(bands, bank, dcfg)
    neg = DetectionImage.build(bands, bank, dcfg, negate=True, like=det)
    cov = np.all([bands.read_band(i)[1] > 0 for i in range(len(bands.names))], axis=0)
    valid = inner_coverage(cov, edge)
    snr0 = mock.snr_map(kernel) if snr0 is None else snr0
    real = mock.source_snr(kernel, snr0) >= real_snr
    iy, ix = mock.truth["y"][real].astype(int), mock.truth["x"][real].astype(int)

    def counts(t: float) -> tuple[int, int, int]:
        return truth_counts(det.g, valid, t, min_area, snr0, false_snr, iy, ix)

    def find(n: int) -> float:
        return threshold_for_truth(det.g, valid, n, min_area, snr0, false_snr, iy, ix)

    groups, false, est, rec = {}, {}, {}, {}
    for t in thresholds:
        groups[float(t)], false[float(t)], rec[float(t)] = counts(t)
        est[float(t)], _ = _groups((neg.g > t) & valid, min_area)
    target = false[float(thresholds[0])] if target is None else target
    eq = {}
    if target > 0:
        t_eq = find(target)
        n_g, n_f, n_r = counts(t_eq)
        span = [find(max(0, round(target + d * np.sqrt(target)))) for d in (-1, 1)]
        eq = {"target": int(target), "threshold": round(t_eq, 3), "groups": n_g, "false": n_f, "recovered": n_r,
              "recovered_range": [counts(t)[2] for t in span],
              "estimated": _groups((neg.g > t_eq) & valid, min_area)[0]}
    out = TruthCheck(model=model, noise=noise_stats(det.g, valid, MASK_SIGMA), groups=groups, false=false,
                     estimated=est, recovered=rec, equal_false=eq)
    log.info("mock %-14s: G width %.3f, median %+.3f; false groups %s (negated G estimate %s), real sources "
             "recovered %s of %d; equal false %s", model, out.noise["width_p16"], out.noise["offset_median"], false,
             est, rec, int(real.sum()), eq)
    return out


def truth_table(res: Mapping[str, TruthCheck], thresholds: Sequence[float], n_real: int) -> str:
    """Markdown table of the mock check."""
    head = ["model", "G width p16", "G median"]
    for t in thresholds:
        head += [f"false > {t:g} (true / negated G)", f"recovered > {t:g}"]
    head += ["threshold at equal false", "recovered at equal false (range)", "negated G at that threshold"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for m, r in res.items():
        row = [label(m), f"{r.noise['width_p16']:.3f}", f"{r.noise['offset_median']:+.3f}"]
        for t in thresholds:
            row += [f"{r.false[float(t)]} / {r.estimated[float(t)]}", f"{r.recovered[float(t)]}"]
        e = r.equal_false
        row += [f"{e['threshold']:.2f} ({e['false']} false)" if e else "",
                f"{e['recovered']} ({e['recovered_range'][0]}-{e['recovered_range'][1]})" if e else "",
                f"{e['estimated']}" if e else ""]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + f"\n\nreal sources (noiseless S/N over the bands above the limit): {n_real}\n"


def run_mock(cfg: NoiseCheckConfig) -> dict:
    """The mock check of cfg: the noise of every mock band, learned from the section's weight and region maps
    (data_models) or from the exposure layouts (layout_models, [mock] layout), a survey mock (noisemock.survey_mock)
    and every noise model scored on it (truth_check); writes mock.json and mock.md into cfg.out and returns the
    content of mock.json."""
    from onecat.logs import step
    from onecat.noisemock import survey_mock
    from onecat.section import cut_section
    from onecat.significance import gaussian_kernel

    mc = cfg.mock
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {b: (cfg.sci.format(key=k, band=b), cfg.wht.format(key=k, band=b)) for b, k in cfg.bands.items()}
    region_files = None if cfg.regions is None else \
        {b: Path(cfg.regions.format(key=k, band=b)) for b, k in cfg.bands.items()}
    kernel = gaussian_kernel(cfg.detect.kernel_fwhm)
    kernel = kernel / kernel.sum()
    data = None
    if mc.layout is None or mc.learn:
        with step(log, "section"):
            data = cut_section(files, cfg.region, cfg.cache, region_files, cfg.layout)
    if mc.layout is not None:
        models = layout_models(cfg, data, kernel, out)
    else:
        models = data_models(cfg, data, kernel)
    with step(log, "survey mock"):
        mock = survey_mock(models, kernel, names=mc.bands if mc.layout is None else None, sky=mc.sky, seed=mc.seed,
                           source_density=mc.source_density)
    return _score_mock(cfg, mock, models, kernel, data, out)


def data_models(cfg: NoiseCheckConfig, data: Bands, kernel: np.ndarray) -> list:
    """The noise model of every data band, learned from its weight and region maps (noisemock.learn_band_noise)."""
    from onecat.logs import step
    from onecat.noisemock import learn_band_noise

    models = []
    for i, b in enumerate(data.names):
        sci, wht = data.read_band(i)
        reg = data.region_window(i)
        check(log, reg is not None, "%s: no exposure region map; the mock band has one region", b)
        with step(log, f"{b}: learn the noise"):
            models.append(learn_band_noise(b, sci, wht, np.where(wht > 0, 0, -1) if reg is None else reg, kernel,
                                           cfg.detect.region_min_pixels))
        mm = models[-1]
        log.info("%s: kappa %.3f (corr_sigma %.3f px), bad pixels %.4f%%, kernel factors %.3f-%.3f, sky rms %.3g",
                 b, mm.kappa, mm.corr_sigma, 100 * mm.bad_fraction, mm.kernel_factors.min(), mm.kernel_factors.max(),
                 float(np.std(mm.sky)))
    return models


def layout_models(cfg: NoiseCheckConfig, data: Bands | None, kernel: np.ndarray, out: Path) -> list:
    """The noise model of every mock band from its exposure layout (onecat.layout): the parameters of the data bands
    learned on the section (mc.learn; written to <out>/noise) or the field's tables; other bands borrow those of the
    band nearest in wavelength."""
    from onecat import layout as lo
    from onecat.logs import step

    mc = cfg.mock
    names = mc.bands or (list(data.names) if data is not None else list(cfg.bands))
    swcs = lo.section_wcs(mc.layout, cfg.region)
    shape = (cfg.region[3], cfg.region[2])
    fd = lo.field_dir(mc.layout)
    layouts = {}

    def layout_of(b: str) -> lo.Layout:
        if b not in layouts:
            with step(log, f"{b}: exposure layout"):
                layouts[b] = lo.exposure_layout(next((fd / "wcs").glob(f"{b}_wcs.csv*")), swcs, shape, b)
        return layouts[b]

    params = {}
    if mc.learn and data is not None:
        (out / "noise").mkdir(parents=True, exist_ok=True)
        for i, b in enumerate(data.names):
            sci, wht = data.read_band(i)
            with step(log, f"{b}: learn the noise per exposure region"):
                params[b] = lo.learn_band_params(sci, wht, layout_of(b), kernel, cfg.detect.kernel_fwhm,
                                                 min_pixels=cfg.detect.region_min_pixels,
                                                 source=f"{cfg.name}: section {list(cfg.region)}")
            params[b].write(out / "noise" / f"{b}_noise.ecsv")
    else:
        for f in sorted((fd / "noise").glob("*_noise.ecsv")):
            p = lo.BandParams.read(f)
            params[p.band] = p
    if not params:
        raise ValueError(f"no noise parameters: learn them from data bands or ship them in {fd / 'noise'}")
    models = []
    for b in names:
        p = params.get(b)
        if p is None:
            p = lo.nearest_params(b, params)
            check(log, False, "%s: no noise parameters; those of %s (nearest in wavelength) with its own layout: its "
                  "depth per second is %s's", b, p.band, p.band)
            p = replace(p, band=b, psf_fwhm=lo.psf_fwhm_px(b, lo.pixel_scale(swcs)))
        models.append(lo.layout_band_model(layout_of(b), p, kernel, cfg.mock.seed))
    return models


def _score_mock(cfg: NoiseCheckConfig, mock, models: list, kernel: np.ndarray, data: Bands | None,
                out: Path) -> dict:
    """Score every model of cfg on the mock (truth_check) and write mock.json and mock.md."""
    from onecat.logs import step
    from onecat.strategy import code_version
    from onecat.templates import default_bank

    mc = cfg.mock
    snr0 = mock.snr_map(kernel)
    n_real = int((mock.source_snr(kernel, snr0) >= mc.real_snr).sum())
    bank = default_bank(mock.names)
    order = [reference_model(cfg.models)] + cfg.models
    order = list(dict.fromkeys(order))
    target, res = mc.target, {}
    for m in order:
        with step(log, f"mock detection with noise {m}"):
            res[m] = truth_check(mock, bank, cfg.detect, m, kernel, cfg.thresholds, cfg.min_area, mc.real_snr,
                                 mc.false_snr, target, snr0=snr0)
        if target is None:
            target = res[m].equal_false.get("target")
    res = {m: res[m] for m in cfg.models}
    x0, y0, w, h = cfg.region
    learned = {mm.name: {"kappa": round(mm.kappa, 4), "corr_sigma": round(mm.corr_sigma, 4),
                         "drizzle": mm.drizzle, "psf_sigma": round(mm.psf_sigma, 3),
                         "extra": None if mm.extra is None else [round(float(v), 4) for v in mm.extra],
                         "bad_fraction": mm.bad_fraction, "kernel_factors": [round(float(v), 4) for v in mm.kernel_factors],
                         "sky": [float(v) for v in mm.sky]} for mm in models}
    how = "learned on the section" if mc.learn else "from the field tables"
    source = f"exposure layouts of {mc.layout} (noise per region {how})" if mc.layout else \
        "the section's weight and region maps"
    data_names = ", ".join(b.upper() for b in data.names) if data is not None else "none"
    doc = {"name": cfg.name, "code_version": code_version(), "config": str(cfg.source), "region": list(cfg.region),
           "data_bands": [] if data is None else list(data.names), "mock_bands": mock.names,
           "layout": mc.layout, "learn": mc.learn, "seed": mc.seed, "sky": mc.sky,
           "source_density": mc.source_density, "sources": len(mock.truth["x"]), "real_snr": mc.real_snr,
           "false_snr": mc.false_snr,
           "real_sources": n_real, "zero": mock.zero, "learned": learned,
           "models": {m: r.summary() for m, r in res.items()}}
    (out / "mock.json").write_text(json.dumps(doc, indent=1, default=float))
    (out / "mock.md").write_text(
        f"# Mock check: {cfg.name}\n\nNoise from {source}; section {w} x {h} px at ({x0}, {y0}); data bands "
        f"{data_names}; mock bands {', '.join(b.upper() for b in mock.names)}; "
        f"{len(mock.truth['x'])} sources, flat f_nu; sky per exposure region {'as in the data' if mc.sky else 'zero'}; "
        f"seed {mc.seed}. False: groups of G (>= {cfg.min_area} px) whose peak has a noiseless S/N over the bands "
        f"below {mc.false_snr:g}; recovered: sources of noiseless S/N >= {mc.real_snr:g} inside a group; negated G: "
        f"the model's own estimate of the false groups.\n\n"
        + truth_table(res, cfg.thresholds, n_real))
    log.info("wrote %s: mock.json, mock.md", out)
    return doc


def run(cfg: NoiseCheckConfig) -> dict:
    """Both checks on the section of cfg; writes noise_check.json, regions.ecsv, stats.md, band_width.png,
    band_offset.png, maps.png and detection.png into cfg.out and returns the content of noise_check.json. With
    cfg.mock the run is the mock check (run_mock)."""
    if cfg.mock is not None:
        return run_mock(cfg)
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
        bands = cut_section(files, cfg.region, cfg.cache, region_files, cfg.layout).remove_bad_pixels()
    kernel = gaussian_kernel(cfg.detect.kernel_fwhm)
    x0, y0, w, h = cfg.region
    res = {"name": cfg.name, "code_version": code_version(), "config": str(cfg.source), "region": list(cfg.region),
           "bands": list(bands.names), "models": cfg.models, "kernel_fwhm": cfg.detect.kernel_fwhm,
           "mask_sigma": cfg.mask_sigma, "min_pixels": cfg.min_pixels, "fit_min_pixels": cfg.detect.region_min_pixels,
           "cell": cfg.cell, "tile": cfg.tile, "bad_pixels": {b: len(v) for b, v in (bands.bad or {}).items()},
           "band_noise": {}, "detection_noise": {}}
    rows = []
    band_res, maps = {}, {}
    for i, b in enumerate(bands.names):
        sci, wht = bands.read_band(i)
        reg = bands.region_window(i)
        with step(log, f"{b}: noise per exposure region"):
            bn = band_noise(sci, wht, reg, kernel, cfg.models, cfg.mask_sigma, cfg.cell, cfg.min_pixels, cfg.tile, b,
                            fit_min_pixels=cfg.detect.region_min_pixels, n_classes=cfg.detect.noise_classes,
                            texp=bands.texp_window(i))
        band_res[b] = bn
        maps[b] = reg if reg is not None else np.where(wht > 0, 0, -1)
        res["band_noise"][b] = {"blank_fraction": round(bn.blank_fraction, 3), "stat": bn.stat,
                                **{m: s.summary() | {"fitted": bn.params[m],
                                                     "tiles": bn.tiles[m].summary() if m in bn.tiles else None,
                                                     "noise": {k: round(float(v), 6) for k, v in bn.summary[m].items()}}
                                   for m, s in bn.stats.items()}}
        for m, s in bn.stats.items():
            rows += [("band", b, m, int(r), int(n), float(md), float(wd)) for r, n, md, wd in
                     zip(s.ids, s.n, s.median, s.width, strict=True)]
    where = f"section {w} x {h} px at ({x0}, {y0}); Gaussian FWHM {cfg.detect.kernel_fwhm:g} px"
    sub = (f"half B of a {cfg.cell} px checkerboard (fits on half A); blank sky: clips at -5 and +{cfg.mask_sigma:g} "
           f"grown 3 px; gray: fewer than {cfg.min_pixels} blank pixels; stat.: error of one region")
    band_figure(band_res, maps, out / "band_width.png", "width", f"Noise width per exposure region; {where}\n{sub}")
    band_figure(band_res, maps, out / "band_offset.png", "offset",
                f"Background offset per exposure region\n{where}\n{sub}")
    lacking = [b for i, b in enumerate(bands.names) if bands.region_window(i, 0, 1) is None]
    check(log, not lacking, "no exposure region map for %s: they count as one region in the joint map", lacking)
    joint = joint_regions([maps[b] for b in bands.names])
    bank = default_bank(bands.names)
    det_res = {}
    ref = reference_model(cfg.models)                                         # sets the false count
    target = None
    for m in [ref] + [m for m in cfg.models if m != ref]:
        with step(log, f"detection with noise {m}"):
            det_res[m] = detection_noise(bands, bank, cfg.detect, m, joint, cfg.thresholds, cfg.min_area,
                                         cfg.mask_sigma, min_pixels=cfg.min_pixels, tile=cfg.tile, equal_false=target)
        if target is None:
            target = det_res[m].false[float(cfg.thresholds[0])]
    det_res = {m: det_res[m] for m in cfg.models}
    for m, d in det_res.items():
        res["detection_noise"][m] = d.summary()
        s = d.stats
        rows += [("detection", "+".join(bands.names), m, int(r), int(n), float(md), float(wd)) for r, n, md, wd in
                 zip(s.ids, s.n, s.median, s.width, strict=True)]
    names = ", ".join(b.upper() for b in bands.names)
    detection_figure(det_res, joint, out / "detection.png",
                     f"Detection with {len(det_res)} noise models; {where}; bands {names}", cfg.min_area)
    if cfg.tile:
        maps_figure(det_res, band_res, bands.shape, cfg.tile, out / "maps.png",
                    f"Width and offset per {cfg.tile} px tile: G and z per band ({names}), one row per noise model; "
                    f"{where}\nbands: half B (fits on half A); blank sky: clips at -5 and +{cfg.mask_sigma:g} grown "
                    f"3 px")
    (out / "stats.md").write_text(f"# Noise statistics: {cfg.name}\n\n{where}; widths in units of the model's noise "
                                  f"(1: calibrated), offsets in units of the p16 width; tails on source-free pixels "
                                  f"over a Gaussian's.\n" + stats_table(det_res, band_res))
    t = Table(rows=rows, names=("check", "band", "model", "region", "n_blank", "median", "width"))
    t["offset"] = t["median"] / t["width"]
    t.meta.update({"name": cfg.name, "code_version": res["code_version"], "region": list(cfg.region)})
    t.write(out / "regions.ecsv", overwrite=True)
    (out / "noise_check.json").write_text(json.dumps(res, indent=1))
    log.info("wrote %s: noise_check.json, regions.ecsv, stats.md, band_width.png, band_offset.png, maps.png, "
             "detection.png", out)
    return res
