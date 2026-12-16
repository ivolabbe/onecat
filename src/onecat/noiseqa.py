"""Noise validation of a detection build: where does the noise model leave the detection S/N off N(0, 1)?

For every band, its detection S/N at its own kernel (noise.matched_snr through noisecheck.smoothed_snr):

    before   z for rms = 1 / sqrt(wht), the science as it is
    after    z for the noise model's rms (DetectionImage.noise), the model's sky subtracted

and two stacks of the bands: "stack", the sum of the bands' z (after) over sqrt(number of bands with data), which is
N(0, 1) wherever every band is; and "G", the detection image, when given. On blank sky (the blank sky of G, or of the
stack without G, and of each band's own z) the median and the lower-half width (noise.lower_half_sigma) of each per
region (the band's overlap region map, its weight classes, or the whole band; joint regions for the stacks) and per
tile. A calibrated model gives width 1 and offset 0 in every region and tile, at every weight.

noise_qa computes it; write_noise_qa writes:

    noise_qa_maps.png   per band and stack (rows): the model's noise factor (rms x sqrt(wht)) and sky (sigma at the
                        kernel scale) per region, and the residual width and offset per tile
    noise_qa_wht.png    per band and stack (rows): width and offset against the weight (stacks: the mean of the
                        bands' weights over their medians), per region before and after the model and per tile after
    noise_qa_<name>.png one per band, the stack and G: the same four maps, large enough to show every tile
    noise_qa.ecsv       the numbers: one row per band or stack, kind (region or tile) and id
    noise_qa.json       per band and stack: the spread of width and offset over regions and tiles

detection_qa runs it after a detection build: by default on two 4096 px windows with the most overlap regions
(qa_windows), or on the whole image. It is a check; nothing downstream reads it.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from onecat.bands import Bands
from onecat.logs import check_range
from onecat.noise import NoiseFactors, background_map, blank_sky, footprint_inner, group_order, group_runs, rescaled_rms
from onecat.noisecheck import (
    EDGE,
    MASK_SIGMA,
    RegionStats,
    checkerboard,
    half_errors,
    region_stats,
    smoothed_snr,
    tile_labels,
)
from onecat.parallel import n_band_threads, thread_map, threads_for

log = logging.getLogger(__name__)

TILE = 128            # px: tile of the residual maps
PREVIEW = 1024        # px: the larger side of the label maps kept for the figures
QA_WINDOW = 4096      # px: side of the windows of the sampled noise QA (detection_qa mode "sample")
QA_WINDOWS = 2        # windows of the sampled noise QA


def preview_step(shape: tuple[int, int]) -> int:
    """Every how many pixels the label maps are kept (at most PREVIEW on the larger side)."""
    return max(1, max(shape) // PREVIEW)


@dataclass
class RowQA:
    """The noise validation of one band or stack.

    Attributes:
        name: band name, "stack" or "G".
        labels: the regions of the row (band: overlap regions, weight classes or one region; stacks: joint regions),
            every PREVIEW-th pixel (preview_step), for the maps.
        before, after: RegionStats per region of z before and after the model (stacks: after only; before None).
        tiles_before, tiles_after: the same per tile.
        wht_region, wht_tile: median weight on the blank pixels of each region and tile (stacks: the mean of the
            bands' weights over their medians).
        factor: median noise factor (rms x sqrt(wht)) per region (None for the stacks).
        sky: median sky of the model per region, in sigma of the kernel-scale S/N (None for the stacks or without a
            sky).
        stat: statistical error of one region's and one tile's width (percent) and offset (sigma) after the model,
            from the two halves of a 32 px checkerboard (noisecheck.half_errors, over sqrt(2)): scatter beyond
            it is structure.
    """

    name: str
    labels: np.ndarray
    before: RegionStats | None
    after: RegionStats
    tiles_before: RegionStats | None
    tiles_after: RegionStats
    wht_region: np.ndarray
    wht_tile: np.ndarray
    factor: np.ndarray | None = None
    sky: np.ndarray | None = None
    stat: dict | None = None

    def summary(self) -> dict:
        """Spread of width and offset after the model over regions and tiles (RegionStats.summary), and their
        statistical errors."""
        out = {"regions": self.after.summary(), "tiles": self.tiles_after.summary(), "stat": self.stat}
        if self.before is not None:
            out["regions_before"] = self.before.summary()
        return out


@dataclass
class NoiseQA:
    """noise_qa of a detection build: one RowQA per band, then "stack" and "G"."""

    rows: list[RowQA]
    tile: int
    shape: tuple[int, int]

    def row(self, name: str) -> RowQA:
        return next(r for r in self.rows if r.name == name)


def _medians(values: np.ndarray, labels: np.ndarray, use: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Median of `values` on the pixels `use` of every label in ids (NaN where none)."""
    ok = use & (labels >= 0) & np.isfinite(values)
    lab, v = labels[ok], values[ok]
    order = group_order(lab)
    lab, v = lab[order], v[order]
    u, start, n = group_runs(lab)
    meds = thread_map(lambda sk: float(np.partition(v[sk[0]:sk[0] + sk[1]], sk[1] // 2)[sk[1] // 2]),
                      zip(start, n), threads_for(len(v)))              # order statistic n // 2 of every label
    med = dict(zip(u.tolist(), meds, strict=True))
    return np.array([med.get(int(i), np.nan) for i in ids], float)


def _row(name: str, z_after: np.ndarray, z_before: np.ndarray | None, labels: np.ndarray, blank: np.ndarray,
         tiles: np.ndarray, weight: np.ndarray, min_pixels: int, tile_min: int, factor: np.ndarray | None = None,
         sky: np.ndarray | None = None) -> RowQA:
    after = region_stats(z_after, labels, blank, min_pixels)
    t_after = region_stats(z_after, tiles, blank, tile_min)
    before = None if z_before is None else region_stats(z_before, labels, blank, min_pixels)
    t_before = None if z_before is None else region_stats(z_before, tiles, blank, tile_min)
    half = checkerboard(z_after.shape, 32)
    stat = {}
    for key, lab, k in (("regions", labels, min_pixels), ("tiles", tiles, tile_min)):
        e = half_errors(z_after, lab, blank, half, k // 2)             # of half a region: sqrt(2) x that of a region
        stat[key] = {q: None if v is None else round(v / np.sqrt(2), 2 if q == "width_pct" else 4) for q, v in e.items()}
    step = preview_step(labels.shape)
    return RowQA(stat=stat, name=name, labels=np.ascontiguousarray(labels[::step, ::step]), before=before, after=after, tiles_before=t_before, tiles_after=t_after,
                 wht_region=_medians(weight, labels, blank, after.ids),
                 wht_tile=_medians(weight, tiles, blank, t_after.ids),
                 factor=None if factor is None else _medians(factor, labels, blank, after.ids),
                 sky=None if sky is None else _medians(sky, labels, blank, after.ids))


def noise_qa(bands: Bands, noise: Sequence[NoiseFactors], kernels: Sequence[np.ndarray], g: np.ndarray | None = None,
             tile: int = TILE, min_pixels: int = 5000, mask_sigma: float = MASK_SIGMA) -> NoiseQA:
    """The noise validation of the bands under their noise model (module docstring).

    Args:
        bands: The bands of the detection build (bad native pixels removed as for detection).
        noise: The noise model of every band (DetectionImage.noise, or noisemaps' measurement).
        kernels: The detection kernel of every band (DetectionImage.kernels).
        g: The detection image (DetectionImage.g); None: the stack only.
        tile: Tile size (px) of the residual maps.
        min_pixels: Blank pixels a region needs to be scored (tiles: at most tile^2 / 8).
        mask_sigma: Upper clip of the blank sky (noise.blank_sky).
    """
    shape = bands.shape
    n = len(bands.names)
    tiles = tile_labels(shape, tile)
    tile_min = min(min_pixels, tile * tile // 8)
    cov_any = np.zeros(shape, bool)
    n_cov = np.zeros(shape, np.int16)
    total = np.zeros(shape, np.float32)
    rel_w = np.zeros(shape, np.float32)
    joint_code = np.zeros(shape, np.int64)              # a running hash of the bands' labels (int64 arithmetic wraps)
    no_region = np.zeros(shape, bool)

    def band_labels(i: int, cov: np.ndarray, wht: np.ndarray) -> np.ndarray:
        nf = noise[i]
        if nf.region_factors is not None:
            reg = bands.region_window(i)                # a band without a map is one region
            return np.where(cov, 0 if reg is None else reg, -1)
        if len(nf.thresholds):
            return np.where(cov, np.digitize(np.where(cov, wht, 0.0), nf.thresholds), -1)
        return np.where(cov, 0, -1)

    def z_after(i: int, sci: np.ndarray, wht: np.ndarray) -> np.ndarray:
        reg = bands.region_window(i)
        bg = background_map(noise[i], reg, shape, wht)
        return smoothed_snr(sci if bg is None else sci - bg, rescaled_rms(wht, noise[i], reg), kernels[i])

    def band_stack(i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sci, wht = bands.read_band(i)
        cov = (wht > 0) & np.isfinite(wht) & np.isfinite(sci)
        return (cov, np.where(cov, z_after(i, sci, wht), 0.0).astype(np.float32),
                np.where(cov, wht / (np.median(wht[cov]) if cov.any() else 1.0), 0.0).astype(np.float32),
                band_labels(i, cov, wht))

    has = np.zeros(n, bool)                             # bands with data in the image (a section can miss a band)
    for i, (cov, z, rel, lab) in enumerate(thread_map(band_stack, range(n), n_band_threads(bands.npix))):
        has[i] = cov.any()                              # the stack: bands in threads, added in order
        cov_any |= cov
        n_cov += cov
        total += z
        rel_w += rel
        if has[i]:                                      # a band without data does not split the joint regions
            no_region |= cov & (lab < 0)                # data but no region; outside its coverage a band adds the
            with np.errstate(over="ignore"):            # code of "no coverage" (lab -1), so joint regions are the
                joint_code *= np.int64(1_000_003)       # combinations of the bands' regions where they have data
                joint_code += lab.astype(np.int64) + 2
        del lab
    rel_w = np.where(n_cov > 0, rel_w / np.maximum(n_cov, 1), np.nan).astype(np.float32)
    stack = np.where(n_cov > 0, total / np.sqrt(np.maximum(n_cov, 1)), 0.0).astype(np.float32)
    del total
    valid = footprint_inner(cov_any, EDGE)
    sky_mask = blank_sky(stack if g is None else g, valid, high=mask_sigma).mask
    joint = np.full(shape, -1, np.int32)               # one label per distinct combination (noisecheck.joint_regions)
    joint[~no_region] = np.unique(joint_code[~no_region], return_inverse=True)[1]
    del joint_code

    def band_row(i: int) -> RowQA:
        name = bands.names[i]
        sci, wht = bands.read_band(i)
        cov = (wht > 0) & np.isfinite(wht) & np.isfinite(sci)
        reg = bands.region_window(i)
        nf = noise[i]
        z = z_after(i, sci, wht)
        blank = sky_mask & blank_sky(z, footprint_inner(cov, EDGE), high=mask_sigma).mask
        base = np.where(cov, 1.0 / np.sqrt(np.where(cov, wht, 1.0)), np.inf)
        z0 = smoothed_snr(sci, base, kernels[i])
        rms = rescaled_rms(wht, nf, reg)
        factor = np.where(cov, rms * np.sqrt(np.where(cov, wht, 0.0)), np.nan)
        bg = background_map(nf, reg, shape, wht)
        sky = None if bg is None else smoothed_snr(np.where(cov, bg, 0.0), rms, kernels[i])
        return _row(name, z, z0, band_labels(i, cov, wht), blank, tiles, wht, min_pixels, tile_min, factor, sky)

    if not has.all():
        log.warning("noise QA: no data in %s: left out", ", ".join(b for b, h in zip(bands.names, has) if not h))
    rows = list(thread_map(band_row, [int(i) for i in np.flatnonzero(has)], n_band_threads(bands.npix)))
    stack_valid = sky_mask & (n_cov > 0)              # the stack is unit normal for any number of bands
    rows.append(_row("stack", stack, None, joint, stack_valid, tiles, rel_w, min_pixels, tile_min))
    if g is not None:
        rows.append(_row("G", g, None, joint, sky_mask, tiles, rel_w, min_pixels, tile_min))
    qa = NoiseQA(rows=rows, tile=tile, shape=shape)
    for r in rows:
        s = r.summary()
        a, t = s["regions"], s["tiles"]
        st = r.stat["tiles"]
        log.info("noise QA %s: per region width median %s (rms %s%%), offset mean %s (rms %s); per %d px tile width "
                 "rms %s%% (statistical %s%%), offset rms %s (statistical %s)", r.name, a.get("width_median"),
                 a.get("width_rms_pct"), a.get("offset_mean"), a.get("offset_rms"), tile, t.get("width_rms_pct"),
                 st["width_pct"], t.get("offset_rms"), st["offset"])
        if a.get("regions"):
            check_range(log, f"noise QA {r.name}: median width on blank sky", a["width_median"], 0.95, 1.10,
                        why="a model calibrated at the kernel scale gives 1; faint sources below the clip widen it by "
                            "a few percent")
    return qa


def _plt():
    from onecat.noisecheck import _plt as plt

    return plt()


def _map_panels(fig, axs, r: RowQA, qa: NoiseQA, tl: np.ndarray, size: int = 9) -> None:
    """The four maps of one row: the model's factor (or relative weight) and sky (or offset) per region, the residual
    width and offset per tile."""
    plt = _plt()
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#d9d9d9")
    seq = plt.get_cmap("viridis").with_extremes(bad="#d9d9d9")
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
    lab = r.labels
    if r.factor is not None and len(r.after.ids):
        im = axs[0].imshow(r.after.paint(lab, r.factor), origin="lower", cmap=seq, interpolation="nearest")
        fig.colorbar(im, ax=axs[0], shrink=0.8, label="rms x sqrt(wht)")
        axs[0].set_title(f"{r.name.upper()}: noise factor per region", fontsize=size)
    else:
        w = r.after.paint(lab, r.wht_region) if len(r.after.ids) else None
        if w is not None:
            im = axs[0].imshow(w, origin="lower", cmap=seq, interpolation="nearest")
            fig.colorbar(im, ax=axs[0], shrink=0.8, label="mean weight / median")
        axs[0].set_title(f"{r.name}: relative weight per joint region", fontsize=size)
    if r.sky is not None and len(r.after.ids):
        im = axs[1].imshow(r.after.paint(lab, r.sky), origin="lower", cmap=cmap, vmin=-0.3, vmax=0.3,
                           interpolation="nearest")
        fig.colorbar(im, ax=axs[1], shrink=0.8, label="sky subtracted (sigma)")
        axs[1].set_title(f"sky per region: rms {np.nanstd(r.sky):.3f} sigma", fontsize=size)
    elif len(r.after.ids):
        im = axs[1].imshow(r.after.paint(lab, r.after.offset), origin="lower", cmap=cmap, vmin=-0.15, vmax=0.15,
                           interpolation="nearest")
        fig.colorbar(im, ax=axs[1], shrink=0.8, label="offset (sigma)")
        s = r.after.summary()
        axs[1].set_title(f"offset per region: mean {s['offset_mean']:+.3f}, rms {s['offset_rms']:.3f}", fontsize=size)
    t = r.tiles_after
    if len(t.ids):
        s = t.summary()
        im = axs[2].imshow(100 * t.paint(tl, t.width - 1), origin="lower", cmap=cmap, vmin=-15, vmax=15,
                           interpolation="nearest")
        fig.colorbar(im, ax=axs[2], shrink=0.8, label="width - 1 (%)")
        st = (r.stat or {}).get("tiles", {})
        axs[2].set_title(f"width per {qa.tile} px tile: median {s['width_median']:.3f},\nrms "
                         f"{s['width_rms_pct']}% (statistical {st.get('width_pct')}%)", fontsize=size)
        im = axs[3].imshow(t.paint(tl, t.offset), origin="lower", cmap=cmap, vmin=-0.3, vmax=0.3,
                           interpolation="nearest")
        fig.colorbar(im, ax=axs[3], shrink=0.8, label="offset (sigma)")
        axs[3].set_title(f"offset per tile: mean {s['offset_mean']:+.3f},\nrms {s['offset_rms']:.3f} "
                         f"(statistical {st.get('offset')})", fontsize=size)


def maps_figure(qa: NoiseQA, path: str | Path, title: str = "") -> Path:
    """noise_qa_maps.png: per row the model's factor and sky per region, the residual width and offset per tile."""
    plt = _plt()
    rows = qa.rows
    fig, axes = plt.subplots(len(rows), 4, figsize=(13, 3.1 * len(rows)), squeeze=False, constrained_layout=True)
    tl = tile_labels(qa.shape, qa.tile)[::qa.tile, ::qa.tile]
    for ax_row, r in zip(axes, rows, strict=True):
        _map_panels(fig, ax_row, r, qa, tl)
    fig.suptitle(title, fontsize=10)
    path = Path(path)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def row_figure(qa: NoiseQA, r: RowQA, path: str | Path, title: str = "") -> Path:
    """noise_qa_<name>.png: the four maps of one band (or the stack, or G), each large enough to show every tile."""
    plt = _plt()
    ny, nx = qa.shape
    w = 7.0
    fig, axes = plt.subplots(2, 2, figsize=(2 * w + 1.5, 2 * w * ny / nx + 1.2), constrained_layout=True)
    tl = tile_labels(qa.shape, qa.tile)[::qa.tile, ::qa.tile]
    _map_panels(fig, axes.ravel(), r, qa, tl, size=11)
    fig.suptitle(f"{title}: {r.name}" if title else r.name, fontsize=12)
    path = Path(path)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def wht_figure(qa: NoiseQA, path: str | Path, title: str = "") -> Path:
    """noise_qa_wht.png: per row width and offset against the weight, per region before and after the model (marker
    area by blank pixels) and per tile after."""
    plt = _plt()
    rows = qa.rows
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 2.9 * len(rows)), squeeze=False, constrained_layout=True)
    for (aw, ao), r in zip(axes, rows, strict=True):
        size = lambda s: 6 + 60 * np.sqrt(s.n / s.n.max())
        t = r.tiles_after
        for ax, q, ref in ((aw, "width", 1.0), (ao, "offset", 0.0)):
            if len(t.ids):
                ax.scatter(r.wht_tile, getattr(t, q), s=3, c="#9ecae1", lw=0, label=f"tiles ({qa.tile} px), model")
            if r.before is not None and len(r.before.ids):
                ax.scatter(_medians_like(r, r.before), getattr(r.before, q), s=size(r.before), facecolors="none",
                           edgecolors="#7f7f7f", lw=0.8, label="regions, 1/sqrt(wht)")
            if len(r.after.ids):
                ax.scatter(r.wht_region, getattr(r.after, q), s=size(r.after), c="#d62728", lw=0,
                           label="regions, model")
            ax.axhline(ref, color="k", lw=0.6)
            ax.set_xscale("log")
            ax.set_xlabel("weight (bands: wht; stacks: mean of wht / median)")
            ax.set_ylabel(f"{q} of the S/N on blank sky" + (" (sigma)" if q == "offset" else ""))
        aw.set_title(f"{r.name}: width", fontsize=9)
        ao.set_title(f"{r.name}: offset", fontsize=9)
        ylo = [v for v in (r.after.width, t.width) if len(v)]
        if ylo:
            lo, hi = np.percentile(np.concatenate(ylo), [1, 99])
            if r.before is not None and len(r.before.ids):
                lo, hi = min(lo, r.before.width.min()), max(hi, r.before.width.max())
            aw.set_ylim(min(lo, 0.9) - 0.02, max(hi, 1.1) + 0.02)
        offs = [np.abs(v) for v in (r.after.offset, t.offset) if len(v)]
        if r.before is not None and len(r.before.ids):
            offs.append(np.abs(r.before.offset))
        top = max(0.4, float(np.max(np.concatenate(offs))) + 0.05) if offs else 0.4
        ao.set_ylim(-top, top)
        aw.legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle(title, fontsize=10)
    path = Path(path)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def _medians_like(r: RowQA, s: RegionStats) -> np.ndarray:
    """The weight of the regions of s (those of r.after, which share the labels and the blank pixels)."""
    lut = dict(zip(r.after.ids.tolist(), r.wht_region.tolist(), strict=True))
    return np.array([lut.get(int(i), np.nan) for i in s.ids], float)


def qa_table(qa: NoiseQA):
    """The numbers of noise_qa, one row per band or stack, kind and id (astropy Table)."""
    from astropy.table import Table

    cols = {k: [] for k in ("name", "kind", "id", "n_blank", "wht", "factor", "sky", "width_before", "offset_before",
                            "width", "offset")}
    for r in qa.rows:
        for kind, a, b, w in (("region", r.after, r.before, r.wht_region),
                              ("tile", r.tiles_after, r.tiles_before, r.wht_tile)):
            lut_b = {} if b is None else {int(i): (wd, of) for i, wd, of in zip(b.ids, b.width, b.offset, strict=True)}
            for j, i in enumerate(a.ids):
                cols["name"].append(r.name)
                cols["kind"].append(kind)
                cols["id"].append(int(i))
                cols["n_blank"].append(int(a.n[j]))
                cols["wht"].append(float(w[j]))
                cols["factor"].append(float(r.factor[j]) if kind == "region" and r.factor is not None else np.nan)
                cols["sky"].append(float(r.sky[j]) if kind == "region" and r.sky is not None else np.nan)
                wb, ob = lut_b.get(int(i), (np.nan, np.nan))
                cols["width_before"].append(float(wb))
                cols["offset_before"].append(float(ob))
                cols["width"].append(float(a.width[j]))
                cols["offset"].append(float(a.offset[j]))
    return Table(cols)


def write_noise_qa(qa: NoiseQA, out: str | Path, title: str = "", meta: dict | None = None) -> list[Path]:
    """Write noise_qa_maps.png, noise_qa_wht.png, one noise_qa_<name>.png per band (and the stack and G),
    noise_qa.ecsv and noise_qa.json into `out`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [maps_figure(qa, out / "noise_qa_maps.png", title), wht_figure(qa, out / "noise_qa_wht.png", title)]
    paths += [row_figure(qa, r, out / f"noise_qa_{r.name}.png", title) for r in qa.rows]
    t = qa_table(qa)
    t.write(out / "noise_qa.ecsv", overwrite=True)
    doc = {**(meta or {}), "tile": qa.tile, "rows": {r.name: r.summary() for r in qa.rows}}
    (out / "noise_qa.json").write_text(json.dumps(doc, indent=1, default=float))
    paths += [out / "noise_qa.ecsv", out / "noise_qa.json"]
    log.info("wrote the noise QA to %s: %s", out, ", ".join(p.name for p in paths))
    return paths


def qa_windows(bands: Bands, size: int = QA_WINDOW, n: int = QA_WINDOWS, step: int = 16,
               min_coverage: float = 0.9) -> list[tuple[int, int]]:
    """Origins (row, column) of the n windows of size x size px of the sampled noise QA: from a grid of
    non-overlapping windows, those where at least min_coverage of the pixels have data in every band (else the best
    covered), with the most overlap regions summed over the bands (the most region boundaries: the hardest test of
    the noise model). Counted on every step-th pixel. [(0, 0)] when the image is not larger than one window."""
    ny, nx = bands.shape
    if ny <= size and nx <= size:
        return [(0, 0)]
    origins = [(r, c) for r in range(0, max(1, ny - size + 1), size) for c in range(0, max(1, nx - size + 1), size)]
    every, n_reg = None, np.zeros(len(origins))
    for has, reg in thread_map(lambda i: bands.preview(i, step), range(len(bands.names))):
        every = has if every is None else every & has
        if reg is not None:
            for k, (r, c) in enumerate(origins):
                block = reg[r // step:(r + size) // step, c // step:(c + size) // step]
                n_reg[k] += len(np.unique(block[block >= 0]))
    cover = np.array([every[r // step:(r + size) // step, c // step:(c + size) // step].mean() for r, c in origins])
    ok = cover >= min_coverage
    if not ok.any():
        log.warning("noise QA: no %d px window has data in every band on %.0f%% of its pixels (best %.0f%%); the best "
                    "covered windows are used", size, 100 * min_coverage, 100 * cover.max())
        ok = cover >= np.sort(cover)[-min(n, len(cover))]
    rank = sorted(np.flatnonzero(ok), key=lambda k: (-n_reg[k], -cover[k], origins[k]))[:n]
    for k in rank:
        log.info("noise QA window rows %d-%d, columns %d-%d: %.0f%% with data in every band, %d overlap regions over "
                 "the bands", origins[k][0], origins[k][0] + size, origins[k][1], origins[k][1] + size,
                 100 * cover[k], int(n_reg[k]))
    return [origins[k] for k in rank]


def detection_qa(bands: Bands, det, out: str | Path, title: str = "", tile: int = TILE, mode: str = "sample",
                 size: int = QA_WINDOW, n: int = QA_WINDOWS) -> list[Path]:
    """noise_qa of a detection image (DetectionImage, exact filter: its noise, kernels and G) written into `out`.

    mode: "sample" (default): on the n windows of size x size px of qa_windows, each into out/y<row>_x<column>/ (an
    image no larger than one window: the whole image into out); "full": the whole image into out; "off": none. The
    noise QA is a check: nothing downstream reads it."""
    if mode not in ("sample", "full", "off"):
        raise ValueError(f"noise QA mode must be sample, full or off, not {mode!r}")
    if mode == "off":
        log.info("noise QA off")
        return []
    if det.kernels is None:
        log.warning("noise QA skipped: the %s filter has no per-band kernels", det.filter)
        return []
    title = title or f"Noise QA: bands {', '.join(b.upper() for b in bands.names)}"
    meta = {"bands": list(bands.names), "thresh_sigma": det.thresh_sigma}
    ny, nx = bands.shape
    if mode == "full" or (ny <= size and nx <= size):
        qa = noise_qa(bands, det.noise, det.kernels, det.g, tile=tile)
        return write_noise_qa(qa, out, title, meta=meta)
    paths = []
    for r, c in qa_windows(bands, size, n):
        qa = noise_qa(bands.window(r, r + size, c, c + size), det.noise, det.kernels, det.g[r:r + size, c:c + size],
                      tile=tile)
        paths += write_noise_qa(qa, Path(out) / f"y{r}_x{c}", f"{title}; window rows {r}-{r + size}, columns "
                                f"{c}-{c + size}", meta={**meta, "window": [r, r + size, c, c + size]})
    return paths
