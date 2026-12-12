"""Detection columns of a catalog, from its segmentation map (SEP, in aperpy) and onecat's detection image.

One row per segment label 1..n (row i - 1 for label i, the order of sep.extract's objects):
    det_peak      peak of G in the segment (sigma)
    det_snr       matched-filter S/N of the best template at that peak: S_max = Phi^-1(Phi(det_peak)^(1/K_eff)) (exact
                  filter: the S/N of the winning template, DetectionImage.smax)
    det_template  index of the winning template at that peak (DetectionImage.names)
    det_flag      bit k set if at least minarea pixels of the segment carry bit k of the flag map (S_k >= thresh_flag):
                  the source is detected by template k alone
    use_det       det_snr >= use_snr
    det_contrast  optional (annulus=(r_in, r_out)): det_peak minus the 16th percentile of G in the annulus
                  r_in <= r <= r_out px around the peak (sigma)

det_contrast is the Legacy Surveys guard against detections on the wings of bright sources (cutonaper in
sed_matched_detection, py/legacypipe/detection.py, https://github.com/legacysurvey/legacypipe commit ce11c33,
BSD-3-Clause): there the annulus is 10 to 20 px and a peak is kept only if det_contrast >= the detection threshold. On a
flat background the 16th percentile of G is about -1, so det_contrast is about det_peak + 1; on the wing of a bright
source the annulus is high and det_contrast small.
"""
from __future__ import annotations

import numpy as np
from astropy.table import Table
from scipy import ndimage

from onecat.detimage import DetectionImage
from onecat.significance import snr_from_significance


def detection_columns(segmap: np.ndarray, det: DetectionImage, minarea: int, use_snr: float = 5.0,
                      annulus: tuple[float, float] | None = None) -> Table:
    """det_peak, det_snr, det_template, det_flag and use_det for segment labels 1..segmap.max(); with
    annulus=(r_in, r_out) in px, also det_contrast (annulus_contrast at the peak of G)."""
    n = int(segmap.max())
    out = Table()
    if n == 0:
        names = [("det_peak", float), ("det_snr", float), ("det_template", np.int16), ("det_flag", det.bits.dtype),
                 ("use_det", bool)]
        if annulus is not None:
            names.append(("det_contrast", float))
        for name, dtype in names:
            out[name] = np.zeros(0, dtype)
        return out
    peaks = np.array(ndimage.maximum_position(det.g, segmap, np.arange(1, n + 1)))      # (n, 2): row, column
    py, px = peaks[:, 0], peaks[:, 1]
    out["det_peak"] = det.g[py, px].astype(float)
    if det.smax is not None:                                       # exact filter: S/N of the winning template
        out["det_snr"] = det.smax[py, px].astype(float)
    else:
        out["det_snr"] = snr_from_significance(out["det_peak"], det.k_eff)
    out["det_template"] = det.kmax[py, px]
    out["det_flag"] = template_flags(segmap, det.bits, len(det.bank), minarea)
    out["use_det"] = out["det_snr"] >= use_snr
    if annulus is not None:
        out["det_contrast"] = annulus_contrast(det.g, py, px, *annulus)
    return out


def annulus_contrast(image: np.ndarray, py: np.ndarray, px: np.ndarray, r_in: float = 10.0,
                     r_out: float = 20.0) -> np.ndarray:
    """image[py, px] minus the 16th percentile of the finite pixels with r_in <= r <= r_out px from (py, px).

    r is measured between pixel centers; the percentile interpolates linearly (np.percentile's default). NaN where
    the annulus holds fewer than 10 finite pixels (image edges, coverage gaps).
    """
    py = np.asarray(py, dtype=np.int64)
    px = np.asarray(px, dtype=np.int64)
    h, w = image.shape
    m = int(np.floor(r_out))
    dy, dx = np.mgrid[-m:m + 1, -m:m + 1]
    r2 = dy**2 + dx**2
    ring = (r2 >= r_in**2) & (r2 <= r_out**2)
    dy, dx = dy[ring], dx[ring]
    out = np.full(len(py), np.nan)
    chunk = max(1, 2**22 // max(len(dy), 1))           # about 32 MB of float64 per chunk
    for s in range(0, len(py), chunk):
        yy = py[s:s + chunk, None] + dy
        xx = px[s:s + chunk, None] + dx
        inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        vals = image[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)].astype(np.float64)
        vals[~inside | ~np.isfinite(vals)] = np.nan
        vals.sort(axis=1)                                  # NaN last
        nfin = np.count_nonzero(np.isfinite(vals), axis=1)
        pos = 0.16 * np.maximum(nfin - 1, 0)
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, np.maximum(nfin - 1, 0))
        v_lo = np.take_along_axis(vals, lo[:, None], 1)[:, 0]
        v_hi = np.take_along_axis(vals, hi[:, None], 1)[:, 0]
        q = v_lo + (pos - lo) * (v_hi - v_lo)
        out[s:s + chunk] = np.where(nfin >= 10, image[py[s:s + chunk], px[s:s + chunk]] - q, np.nan)
    return out


def template_flags(segmap: np.ndarray, bits: np.ndarray, n_templates: int, minarea: int) -> np.ndarray:
    """det_flag per label 1..n: bit k if at least minarea pixels of the segment carry bit k."""
    n = int(segmap.max())
    sel = np.flatnonzero((segmap > 0) & (bits != 0))
    lab = segmap.ravel()[sel]
    b = bits.ravel()[sel]
    out = np.zeros(n, bits.dtype)
    one = bits.dtype.type(1)
    for k in range(n_templates):
        npix = np.bincount(lab, weights=((b >> k) & 1), minlength=n + 1)[1:]
        out |= (npix >= minarea).astype(bits.dtype) * (one << k)
    return out
