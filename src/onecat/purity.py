"""Purity of a detection: false detections measured on the negated data; thresholds from a purity target.

The negated bands, run through the same detection (DetectionImage.build(negate=True, like=data image), then SEP at
the same threshold), turn sources into negative features that a signed detection image does not detect, while the
noise, its correlation and the reduction artifacts stay. Their detections estimate the false detections of the data.

All S/N here is det_snr (the matched-filter S/N of the best template, catalog.detection_columns); the catalog
threshold in those units is DetectionImage.thresh_flag.
"""
from __future__ import annotations

import numpy as np
from astropy.table import Table

from onecat.bands import Bands
from onecat.catalog import detection_columns
from onecat.config import SegmentConfig
from onecat.detimage import DetectionImage
from onecat.segment import segment


def negated_snr(bands: Bands, det: DetectionImage, cfg: SegmentConfig = SegmentConfig()) -> tuple[np.ndarray, np.ndarray]:
    """det_snr of the detections in the data and in the negated data, at the data image's threshold."""
    neg = DetectionImage.build(bands, det.bank, negate=True, like=det)
    out = []
    for img in (det, neg):
        seg = segment(img.g, det.thresh_sigma, cfg)
        out.append(np.asarray(detection_columns(seg.segmap, img, cfg.minarea)["det_snr"]))
    return out[0], out[1]


def faint_false_fraction(snr_data: np.ndarray, snr_neg: np.ndarray, t: float) -> float:
    """f(t) = N_neg(t) / N_data(t), the detections with t <= det_snr < 2t in the negated and the real data.

    In words, f(t) is the fraction of catalog entries in the faintest 0.75 mag above the limit that are expected to be
    spurious (2.5 log10 2 = 0.75 mag). NaN without data detections in the bin.
    """
    n_data = np.count_nonzero((snr_data >= t) & (snr_data < 2 * t))
    n_neg = np.count_nonzero((snr_neg >= t) & (snr_neg < 2 * t))
    return n_neg / n_data if n_data else np.nan


def purity_table(snr_data: np.ndarray, snr_neg: np.ndarray, t: float, area_arcmin2: float | None = None,
                 per_octave: int = 4, octaves: int = 3) -> Table:
    """Detections in the data and the negated data in det_snr bins from t (per_octave bins per factor of two), their
    ratio (false fraction) and, with the area, the false density per arcmin^2; a last bin holds everything above."""
    edges = t * 2.0 ** (np.arange(per_octave * octaves + 1) / per_octave)
    edges = np.append(edges, np.inf)
    n_data = np.histogram(snr_data, edges)[0]
    n_neg = np.histogram(snr_neg, edges)[0]
    tab = Table({"snr_lo": edges[:-1], "snr_hi": edges[1:], "n_data": n_data, "n_negated": n_neg})
    with np.errstate(divide="ignore", invalid="ignore"):
        tab["false_fraction"] = np.where(n_data > 0, n_neg / n_data, np.nan)
    if area_arcmin2 is not None:
        tab["false_per_arcmin2"] = n_neg / area_arcmin2
    tab.meta["faint_false_fraction"] = faint_false_fraction(snr_data, snr_neg, t)
    return tab


def threshold_for_purity(snr_data: np.ndarray, snr_neg: np.ndarray, t0: float, max_false: float = 0.1,
                         step: float = 0.01) -> float:
    """The lowest det_snr threshold t >= t0 with faint_false_fraction(t) <= max_false.

    Approximation: the catalog at a higher threshold is taken to be the detections with det_snr >= t; rerun the
    detection at the result to verify (segments shrink and deblending changes with the threshold).
    Convert to the threshold on G with gaussianize(t, k_eff).
    """
    t = t0
    while t < 10 * t0:
        f = faint_false_fraction(snr_data, snr_neg, t)
        if np.isfinite(f) and f <= max_false:
            return float(t)
        t *= 1 + step
    raise ValueError(f"no threshold below {10 * t0:.1f} reaches a false fraction of {max_false}")


def calibrate_threshold(image: np.ndarray, target: int, lo: float, hi: float, cfg: SegmentConfig = SegmentConfig(),
                        n_iter: int = 16) -> float:
    """Threshold at which `image` (white noise processed like the data) gives `target` detections; bisection on
    [lo, hi] in the image's units. For comparing detection images at equal purity."""
    if len(segment(image, hi, cfg)) > target:
        raise ValueError(f"more than {target} detections at the upper bound {hi}")
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if len(segment(image, mid, cfg)) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
