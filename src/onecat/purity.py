"""Purity of a detection: false detections measured on the negated data; thresholds from a purity target.

The negated bands, run through the same detection (DetectionImage.build(negate=True, like=data image), then SEP at
the same threshold), turn sources into negative features that a signed detection image does not detect, while the
noise, its correlation and the reduction artifacts stay. Their detections estimate the false detections of the data.

All S/N here is det_snr (the matched-filter S/N of the best template, catalog.detection_columns); the catalog
threshold in those units is DetectionImage.thresh_flag. pastro turns the same counts into the probability that a
catalog entry at a given det_snr is real.
"""
from __future__ import annotations

from collections.abc import Callable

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


def pastro(snr_data: np.ndarray, snr_neg: np.ndarray, t: float, per_octave: int = 4,
           octaves: int = 3) -> Callable[[np.ndarray], np.ndarray]:
    """p_astro(det_snr): the probability that a catalog entry at that det_snr is a real source.

    The empirical counterpart of Lang & Hogg (2026, AJ 171, 231) Eq. 15, with the negated data as the null hypothesis:
    p_astro = 1 - N_neg / N_data in the det_snr bins of purity_table (same edges), clipped to [0, 1]. Bins without data
    detections are skipped. The points sit at the geometric bin centers; the open last bin (det_snr >= t 2^octaves)
    sits at its lower edge and gets p_astro = 1 when it holds no negated detections, also without data detections.
    The values are made non-decreasing with det_snr (running maximum from faint to bright), interpolated linearly in
    log det_snr and held constant outside the points.
    """
    edges = t * 2.0 ** (np.arange(per_octave * octaves + 1) / per_octave)
    n_data = np.histogram(snr_data, np.append(edges, np.inf))[0]
    n_neg = np.histogram(snr_neg, np.append(edges, np.inf))[0]
    centers = np.append(np.sqrt(edges[:-1] * edges[1:]), edges[-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(n_data > 0, np.clip(1.0 - n_neg / n_data, 0.0, 1.0), np.nan)
    if n_neg[-1] == 0:
        p[-1] = 1.0
    ok = np.isfinite(p)
    if not ok.any():
        raise ValueError(f"no data detections at det_snr >= {t}")
    log_snr = np.log(centers[ok])
    p = np.maximum.accumulate(p[ok])

    def p_astro(det_snr: np.ndarray) -> np.ndarray:
        """p_astro at det_snr (NaN where det_snr is not positive and finite)."""
        snr = np.asarray(det_snr, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(snr > 0, np.log(snr), np.nan)
        return np.interp(x, log_snr, p)

    return p_astro


class PastroCurve:
    """p_astro(t) = 1 - N_neg / N_data in a slice centered on det_snr = t, the narrowest one that holds n_min negated
    detections (between min_width and max_width magnitudes wide).

    The slice runs from t 10^(-0.2 w) to t 10^(0.2 w). Its half-width is the distance, in ln det_snr, from t to the
    n_min-th nearest negated detection, so it is exact and needs no grid of widths. The log det_snr of the data and the
    negated detections are sorted once; a slice count is then a binary search (O(log N)) and a width O(n_min). The
    precision is set by the negated count: p_astro has an error of about (1 - p_astro) / sqrt(n_min). Centering the
    slice cancels the first-order effect of the steep fall of the false detections with det_snr. The detections must
    reach down to t 10^(-0.2 max_width) (a scan below the threshold).
    """

    def __init__(self, snr_data: np.ndarray, snr_neg: np.ndarray, n_min: int = 50, max_width: float = 0.75,
                 min_width: float = 0.02) -> None:
        d, n = np.asarray(snr_data, float), np.asarray(snr_neg, float)
        self.ld = np.sort(np.log(d[d > 0]))
        self.ln = np.sort(np.log(n[n > 0]))
        self.n_min = n_min
        self.h_min, self.h_max = (0.2 * np.log(10.0) * w for w in (min_width, max_width))   # half-widths in ln

    def half_width(self, lt: float) -> float:
        """Half-width (ln det_snr) of the slice at ln t."""
        i = np.searchsorted(self.ln, lt)
        near = self.ln[max(0, i - self.n_min):i + self.n_min]
        if len(near) < self.n_min:
            return self.h_max
        d = np.partition(np.abs(near - lt), self.n_min - 1)[self.n_min - 1]
        return float(np.clip(d, self.h_min, self.h_max))

    def __call__(self, t: float) -> tuple[float, float, int]:
        """(p_astro, slice width in mag, negated count in the slice) at det_snr t; p_astro NaN without data in it."""
        lt = float(np.log(t))
        h = self.half_width(lt)
        n_n = int(np.searchsorted(self.ln, lt + h, "right") - np.searchsorted(self.ln, lt - h, "left"))
        n_d = int(np.searchsorted(self.ld, lt + h, "right") - np.searchsorted(self.ld, lt - h, "left"))
        p = float(np.clip(1.0 - n_n / n_d, 0.0, 1.0)) if n_d else float("nan")
        return p, h / (0.2 * np.log(10.0)), n_n


def pastro_at(snr_data: np.ndarray, snr_neg: np.ndarray, t: float, n_min: int = 50, max_width: float = 0.75,
              min_width: float = 0.02) -> tuple[float, float, int]:
    """p_astro at det_snr = t (PastroCurve): (p_astro, slice width in mag, negated count in the slice). For many t,
    build one PastroCurve and call it."""
    return PastroCurve(snr_data, snr_neg, n_min, max_width, min_width)(t)


def threshold_for_pastro(snr_data: np.ndarray, snr_neg: np.ndarray, p_target: float, t0: float = 0.0) -> float:
    """The lowest det_snr threshold t >= t0 at which p_astro reaches p_target: the threshold of a catalog whose
    faintest entries are real with probability p_target.

    p_astro can only rise with det_snr, so the false ratio is fitted as a non-increasing step function of det_snr
    (isotonic regression of "is a negated detection" over the data and negated detections sorted by det_snr): the fit
    pools neighbours until the ratio falls monotonically, which sets the width of every step from the counts
    themselves, and one bright negated detection among many data detections cannot move the threshold. With r the
    fitted share of negated detections, N_neg / N_data = r / (1 - r) and p_astro = 1 - r / (1 - r); the threshold is
    the lowest det_snr of the first step with p_astro >= p_target. One sort and one linear pass.

    Raises ValueError if p_astro stays below p_target up to the brightest detection.
    """
    from scipy.optimize import isotonic_regression

    d, n = np.asarray(snr_data, float), np.asarray(snr_neg, float)
    d, n = d[np.isfinite(d) & (d >= t0)], n[np.isfinite(n) & (n >= t0)]
    if len(d) == 0:
        raise ValueError(f"no data detections at det_snr >= {t0}")
    score = np.concatenate([d, n])
    neg = np.concatenate([np.zeros(len(d)), np.ones(len(n))])
    order = np.lexsort((neg, score))                             # at equal det_snr the data detection comes first
    score, neg = score[order], neg[order]
    r = isotonic_regression(neg, increasing=False).x
    ok = np.flatnonzero(r <= (1.0 - p_target) / (2.0 - p_target) + 1e-12)
    if len(ok) == 0:
        raise ValueError(f"p_astro stays below {p_target} up to det_snr {score[-1]:.2f}")
    return float(max(score[ok[0]], t0))


def threshold_for_count(snr_neg: np.ndarray, n: int, t0: float = 0.0) -> float:
    """The lowest threshold t >= t0 with at most n negated detections at or above it (equal false count)."""
    c = np.sort(np.asarray(snr_neg, float)[np.asarray(snr_neg, float) >= t0])[::-1]
    return float(t0) if len(c) <= n else float(np.nextafter(c[n], np.inf))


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
