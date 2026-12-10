"""Detection columns of a catalog, from its segmentation map (SEP, in aperpy) and onecat's detection image.

One row per segment label 1..n (row i - 1 for label i, the order of sep.extract's objects):
    det_peak      peak of G in the segment (sigma)
    det_snr       matched-filter S/N of the best template at that peak: S_max = Phi^-1(Phi(det_peak)^(1/K_eff))
    det_template  index of the winning template at that peak (DetectionImage.names)
    det_flag      bit k set if at least minarea pixels of the segment carry bit k of the flag map (S_k >= thresh_flag):
                  the source is detected by template k alone
    use_det       det_snr >= use_snr
"""
from __future__ import annotations

import numpy as np
from astropy.table import Table
from scipy import ndimage

from onecat.detimage import DetectionImage
from onecat.significance import snr_from_significance


def detection_columns(segmap: np.ndarray, det: DetectionImage, minarea: int, use_snr: float = 5.0) -> Table:
    """det_peak, det_snr, det_template, det_flag and use_det for segment labels 1..segmap.max()."""
    n = int(segmap.max())
    out = Table()
    if n == 0:
        for name, dtype in (("det_peak", float), ("det_snr", float), ("det_template", np.int16),
                            ("det_flag", det.bits.dtype), ("use_det", bool)):
            out[name] = np.zeros(0, dtype)
        return out
    peaks = np.array(ndimage.maximum_position(det.g, segmap, np.arange(1, n + 1)))      # (n, 2): row, column
    py, px = peaks[:, 0], peaks[:, 1]
    out["det_peak"] = det.g[py, px].astype(float)
    out["det_snr"] = snr_from_significance(out["det_peak"], det.k_eff)
    out["det_template"] = det.kmax[py, px]
    out["det_flag"] = template_flags(segmap, det.bits, len(det.bank), minarea)
    out["use_det"] = out["det_snr"] >= use_snr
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
