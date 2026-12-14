"""Completeness by injection: sources added to the bands, the detection repeated in a window around each.

Every S_k is linear in the science images, so rebuilding the detection image in a window (with the data image's noise
factors, sigma_k, K_eff and thresholds) gives exactly the full-image result away from the window edge. SEP then runs
as in the catalog, and a source counts as detected if a detection lies within the match radius. The matched
detection's det_flag gives the completeness of a sample selected on one template (full-pipeline route).
Several stacks (named DetectionImages: max-matched, a single matched stack, the union of single bands, the stack of
the injected SED) are tested on the same injected pixels.

Sources are rendered with onecat.inject.render (pixel-integrated Sersic convolved with the PSF); positions come from
onecat.inject.design.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from astropy.table import Table
from scipy.optimize import curve_fit

from onecat.bands import Bands
from onecat.catalog import detection_columns
from onecat.chimean import ChiMeanImage
from onecat.config import SegmentConfig
from onecat.detimage import DetectionImage
from onecat.inject.render import render_source
from onecat.segment import segment

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class InjectConfig:
    """Injected sources and matching.

    Attributes:
        re_pix: half-light radius (px); 0: point sources.
        sersic_n: Sersic index.
        window: side (px) of the window rebuilt around each injection; large enough to hold any neighbor the
            source can blend with (320: ABC-Kron's 2 x 160 px stamp). A warning counts fakes whose segment
            touches the window edge.
        match_radius: a detection within this distance (px) of the injected position recovers it.
        zeropoint: AB zero point of the image unit (31.4 for nJy).
    """

    re_pix: float = 1.75            # 0.07" at 0.04"/px
    sersic_n: float = 1.0
    window: int = 320
    match_radius: float = 2.5
    zeropoint: float = 31.4


def per_band_psfs(psf: np.ndarray | Sequence[np.ndarray], n_bands: int) -> list[np.ndarray]:
    """One PSF per band: `psf` itself for every band (PSF-matched bands), or the given sequence (native bands)."""
    if isinstance(psf, np.ndarray) and psf.ndim == 2:
        return [psf] * n_bands
    psfs = [np.asarray(p) for p in psf]
    if len(psfs) != n_bands:
        raise ValueError(f"{len(psfs)} PSFs for {n_bands} bands")
    return psfs


def render_bands(psfs: Sequence[np.ndarray], shape: tuple[int, int], x: float, y: float, re_pix: float,
                 sersic_n: float, q: float = 1.0, theta: float = 0.0) -> list[np.ndarray]:
    """The unit-total source in every band (render_source per distinct PSF)."""
    done: dict[int, np.ndarray] = {}
    for p in psfs:
        if id(p) not in done:
            done[id(p)] = render_source(p, shape, x, y, re_pix, sersic_n, q, theta)
    return [done[id(p)] for p in psfs]


def completeness(bands: Bands, det: DetectionImage | ChiMeanImage | Mapping[str, DetectionImage | ChiMeanImage],
                 psf: np.ndarray | Sequence[np.ndarray], sed: Sequence[float],
                 mags: Sequence[float], positions: np.ndarray, cfg: InjectConfig = InjectConfig(),
                 seg_cfg: SegmentConfig = SegmentConfig(),
                 thresholds: Mapping[str, Mapping[str, float]] | None = None) -> Table:
    """Inject a source of SED `sed` (flux per band relative to the band in which `mags` are given, i.e. sed = 1 in
    that band) at every position and magnitude, and repeat the detection of every stack on the same pixels.

    Args:
        det: one detection image, or several by name (e.g. union, bayes, nircam_opt, chi_pos: detection images of
            DetectionImage.build or ChiMeanImage.build, each at its own threshold).
        psf: the PSF of the bands: one array (PSF-matched bands) or one per band (native bands, exact filter).
        thresholds: per stack name, named thresholds on its image, {"union": {"pastro": 4.1, "equal_false": 4.4}}:
            the window image is built once and segmented at each. Default: the image's own threshold, named "".

    Returns:
        One row per injection, stack and threshold: stack, rule (the threshold's name), x, y, mag, detected, det_peak
        (peak of the image in the matched segment), det_snr, det_flag, det_template (the flag bits are those of the
        image's own threshold; a chi-mean image has no templates: det_snr = det_peak, det_flag 0, det_template -1).
    """
    stacks = dict(det) if isinstance(det, Mapping) else {"max_matched": det}
    sed = np.asarray(sed, float)
    if len(sed) != len(bands.names):
        raise ValueError("sed needs one value per band")
    psfs = per_band_psfs(psf, len(bands.names))
    h = cfg.window // 2
    rows, n_edge = [], 0
    for x, y in positions:
        ix, iy = round(x), round(y)
        r0, c0 = max(0, iy - h), max(0, ix - h)
        r1, c1 = min(bands.shape[0], iy + h), min(bands.shape[1], ix + h)
        scis, whts = bands.read_window(r0, r1, c0, c1)                  # bad pixels (Bands.bad) read as weight 0
        regs = [bands.region_window(i, r0, r1, c0, c1) for i in range(len(bands.names))]
        stamps = render_bands(psfs, (r1 - r0, c1 - c0), x - c0, y - r0, cfg.re_pix, cfg.sersic_n)
        for m in mags:
            flux = 10 ** (-0.4 * (m - cfg.zeropoint))
            win_scis = [s + (flux * f * st).astype(np.float32) for s, f, st in zip(scis, sed, stamps, strict=True)]
            for name, d0 in stacks.items():
                if isinstance(d0, ChiMeanImage):
                    img, image, own = None, d0.window(win_scis, whts, regs), d0.thresh
                else:
                    win = Bands(bands.names, win_scis, whts,
                                regions={b: r for b, r in zip(bands.names, regs, strict=True) if r is not None})
                    img = DetectionImage.build(win, d0.bank, like=d0)
                    image, own = img.g, d0.thresh_sigma
                for rule, t in (thresholds or {}).get(name, {"": own}).items():
                    seg = segment(image, t, seg_cfg)
                    row = {"stack": name, "rule": rule, "x": x, "y": y, "mag": m, "detected": False,
                           "det_peak": np.nan, "det_snr": np.nan, "det_flag": 0, "det_template": -1}
                    lab = seg.segmap[min(max(iy - r0, 0), r1 - r0 - 1), min(max(ix - c0, 0), c1 - c0 - 1)]
                    if lab and _touches_edge(seg.segmap == lab):
                        n_edge += 1
                    if len(seg):
                        d = np.hypot(seg.objects["x"] - (x - c0), seg.objects["y"] - (y - r0))
                        j = int(np.argmin(d))
                        if d[j] <= cfg.match_radius:
                            peak = float(image[seg.segmap == j + 1].max())
                            row.update(detected=True, det_peak=peak, det_snr=peak)
                            if img is not None:
                                cols = detection_columns(seg.segmap, img, seg_cfg.minarea)
                                row.update(det_snr=float(cols["det_snr"][j]), det_flag=int(cols["det_flag"][j]),
                                           det_template=int(cols["det_template"][j]))
                    rows.append(row)
    if n_edge:
        log.warning("%d of %d injections sit in a segment that touches the %d px window edge: enlarge InjectConfig.window",
                    n_edge, len(rows), cfg.window)
    return Table(rows=rows)


def _touches_edge(mask: np.ndarray) -> bool:
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def logistic_fit(mags: np.ndarray, detected: np.ndarray) -> tuple[float, float]:
    """(m50, width) of completeness = 1 / (1 + exp((m - m50) / width)), least squares on the per-magnitude fractions."""
    mags, detected = np.asarray(mags, float), np.asarray(detected, float)
    grid = np.unique(mags)
    frac = np.array([detected[mags == m].mean() for m in grid])
    f = lambda m, m50, w: 1.0 / (1.0 + np.exp((m - m50) / w))
    m0 = grid[np.argmin(np.abs(frac - 0.5))]
    (m50, w), _ = curve_fit(f, grid, frac, p0=(m0, 0.2), bounds=([grid.min() - 2, 0.01], [grid.max() + 2, 3.0]))
    return float(m50), float(w)
