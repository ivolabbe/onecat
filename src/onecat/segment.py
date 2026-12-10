"""SEP on a pre-smoothed detection image: the catalog's segmentation, repeated where onecat needs it.

Segmentation and deblending belong to the catalog pipeline (SEP in aperpy). onecat runs the same SEP call only to
repeat the detection experiment itself: completeness simulations (onecat.inject) and the negated-data purity
(onecat.purity). The image is already smoothed, so SEP runs without a filter, at an absolute threshold (G is
unit-normal, so the threshold is in sigma).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.table import Table

from onecat.config import SegmentConfig


@dataclass
class Segmentation:
    """SEP's segmentation map (0 background, labels 1..n) and objects (row i has label i + 1)."""

    segmap: np.ndarray
    objects: Table

    def __len__(self) -> int:
        return len(self.objects)


def segment(image: np.ndarray, thresh: float, cfg: SegmentConfig = SegmentConfig()) -> Segmentation:
    """sep.extract on a pre-smoothed image, no filter, absolute threshold; non-finite pixels are masked."""
    import sep

    sep.set_extract_pixstack(max(sep.get_extract_pixstack(), min(image.size, 50_000_000)))
    sep.set_sub_object_limit(max(sep.get_sub_object_limit(), 10_000))
    bad = ~np.isfinite(image)
    data = np.ascontiguousarray(np.where(bad, 0.0, image), dtype=np.float32)
    objects, segmap = sep.extract(data, thresh, err=None, mask=bad if bad.any() else None, minarea=cfg.minarea,
                                  filter_kernel=None, deblend_nthresh=cfg.deblend_nthresh,
                                  deblend_cont=cfg.deblend_cont, clean=cfg.clean, clean_param=cfg.clean_param,
                                  segmentation_map=True)
    return Segmentation(segmap=segmap.astype(np.int32), objects=Table(objects))
