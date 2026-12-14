"""Detections that real sources add besides themselves: fragments of their outskirts and noise peaks that their light
lifts above the threshold.

The negated data cannot count these (a negated source is a hole, not a peak), so the purity threshold misses them;
injections count them. Each source of a list (fluxes per band, Sersic profile) is injected at an empty position, the
detection is repeated in a window around it with and without the source, and every detection that is centered on sky
of the window without the source (outside all of its segments) and is not the source's own is induced. Summed over a catalog's sources, the induced detections in the faintest factor of two in
det_snr, moved to the sources' real positions (edges and masks cut them as in the data) and divided by the catalog's
detections there, give the fraction of that bin that real sources add (outskirt_fraction), next to the fraction of
noise peaks that the negated data give.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from astropy.table import Table

from onecat.bands import Bands
from onecat.catalog import detection_columns
from onecat.config import SegmentConfig
from onecat.detimage import DetectionImage
from onecat.inject.completeness import InjectConfig, per_band_psfs, render_bands
from onecat.segment import segment

log = logging.getLogger(__name__)


def induced_detections(bands: Bands, det: DetectionImage, psf: np.ndarray | Sequence[np.ndarray], sources: Table,
                       positions: np.ndarray,
                       cfg: InjectConfig = InjectConfig(),
                       seg_cfg: SegmentConfig = SegmentConfig()) -> tuple[Table, Table]:
    """Inject each source at its position and list the detections it adds besides its own.

    Args:
        bands: the data bands of the detection image.
        det: the catalog's detection image (its noise, sigma_k, K_eff and threshold are reused).
        psf: PSF of the bands: one array (PSF-matched bands) or one per band (native bands, exact filter).
        sources: one row per injection: flux_<band> for every band (image units), re_pix (semi-major half-light
            radius, px; 0: point source), n (Sersic index), q (axis ratio), theta (radians from +x toward +y).
        positions: (len(sources), 2) empty positions (x, y), zero-based.
        cfg: window and match radius (cfg.re_pix, sersic_n and zeropoint are not used).

    Returns:
        (injections, induced): injections, one row per source row: x, y, own (its own detection was found within the
        match radius); induced, one row per induced detection (centered on sky of the window without the source, and
        not its own): injection (row of `sources`), dx, dy (offset from the injected position, px), det_snr.
    """
    missing = [b for b in bands.names if f"flux_{b}" not in sources.colnames]
    if missing:
        raise ValueError(f"sources need flux_<band> columns: missing {missing}")
    if len(positions) != len(sources):
        raise ValueError("one position per source row")
    psfs = per_band_psfs(psf, len(bands.names))
    h = cfg.window // 2
    rows, induced = [], []
    for i, (src, (x, y)) in enumerate(zip(sources, positions)):
        ix, iy = round(x), round(y)
        r0, c0 = max(0, iy - h), max(0, ix - h)
        r1, c1 = min(bands.shape[0], iy + h), min(bands.shape[1], ix + h)
        scis, whts = bands.read_window(r0, r1, c0, c1)                  # bad pixels (Bands.bad) read as weight 0
        regs = {b: bands.region_window(i, r0, r1, c0, c1) for i, b in enumerate(bands.names) if b in bands.regions}
        stamps = render_bands(psfs, (r1 - r0, c1 - c0), x - c0, y - r0, float(src["re_pix"]), float(src["n"]),
                              float(src["q"]), float(src["theta"]))
        base = segment(DetectionImage.build(Bands(bands.names, scis, whts, regions=regs), det.bank, like=det).g,
                       det.thresh_sigma, seg_cfg).segmap
        win = Bands(bands.names, [s + (float(src[f"flux_{b}"]) * st).astype(np.float32)
                                  for s, b, st in zip(scis, bands.names, stamps, strict=True)], whts, regions=regs)
        img = DetectionImage.build(win, det.bank, like=det)
        seg = segment(img.g, det.thresh_sigma, seg_cfg)
        own_found = False
        if len(seg):
            ox, oy = np.asarray(seg.objects["x"], float), np.asarray(seg.objects["y"], float)
            iy0 = np.clip(np.round(oy).astype(int), 0, base.shape[0] - 1)
            ix0 = np.clip(np.round(ox).astype(int), 0, base.shape[1] - 1)
            new = base[iy0, ix0] == 0       # centered on sky of the window without the source: neighbors that the source
            #                                 only shifts or reshapes (their centers stay on their own segments) do not count
            d = np.hypot(ox - (x - c0), oy - (y - r0))
            own = np.flatnonzero(new & (d <= cfg.match_radius))
            if own.size:
                new[own[np.argmin(d[own])]] = False
                own_found = True
            snr = np.asarray(detection_columns(seg.segmap, img, seg_cfg.minarea)["det_snr"], float)
            for j in np.flatnonzero(new):
                induced.append({"injection": i, "dx": ox[j] - (x - c0), "dy": oy[j] - (y - r0), "det_snr": snr[j]})
        rows.append({"x": x, "y": y, "own": own_found})
    meta = {"match_radius": cfg.match_radius, "window": cfg.window}
    out = Table(rows=induced, names=("injection", "dx", "dy", "det_snr"), dtype=(int, float, float, float), meta=meta) \
        if induced else Table(names=("injection", "dx", "dy", "det_snr"), dtype=(int, float, float, float), meta=meta)
    return Table(rows=rows, meta=meta), out


def outskirt_fraction(induced: Table, source_xy: np.ndarray, valid: np.ndarray, snr_range: tuple[float, float],
                      n_rep: int, n_bin: int) -> tuple[float, float]:
    """(fraction, Poisson error) of the catalog's detections in a det_snr bin that real sources add on their outskirts.

    Each induced detection is moved to its source's real position (source_xy[injection] + (dx, dy)) and counts only if
    it lands on valid pixels: image edges and masks cut a source's outskirts as they do in the data (on a 512 px field
    most bright galaxies lie within 80 px of an edge).

    Args:
        induced: the induced detections of induced_detections.
        source_xy: (len(sources), 2) real positions (x, y) of the injected sources, zero-based.
        valid: boolean map of the image's valid pixels.
        snr_range: det_snr bin [lo, hi), e.g. the faintest factor of two [thresh_flag, 2 thresh_flag).
        n_rep: injections per catalog source (the counts are averaged over them).
        n_bin: catalog detections in the bin.
    """
    lo, hi = snr_range
    src = np.asarray(source_xy, float)[np.asarray(induced["injection"], int)].reshape(-1, 2)
    x = np.round(src[:, 0] + np.asarray(induced["dx"], float)).astype(int)
    y = np.round(src[:, 1] + np.asarray(induced["dy"], float)).astype(int)
    inside = (x >= 0) & (y >= 0) & (x < valid.shape[1]) & (y < valid.shape[0])
    on = np.zeros(len(x), bool)
    on[inside] = valid[y[inside], x[inside]]
    snr = np.asarray(induced["det_snr"], float)
    n = float(np.sum(on & (snr >= lo) & (snr < hi)))
    return n / n_rep / n_bin, np.sqrt(n) / n_rep / n_bin
