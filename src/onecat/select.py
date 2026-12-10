"""Post-hoc selection on one template: the segmentation test on S_X at given positions.

A sample selected on template X (catalog column det_flag, bit X) is simulated with S_X alone: inject into the bands,
rebuild S_X in a window (DetectionImage.template_image), and apply this test at the injected position. It reproduces
the backend's detection on a pre-smoothed image: S_X peaks at or above the single-template threshold within `radius`
of the position, and the connected region above the threshold around that peak has at least `minarea` pixels.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label


def template_selection(s: np.ndarray, x: np.ndarray, y: np.ndarray, thresh: float, minarea: int, radius: float = 2.5,
                       half: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """(peak of S_X within radius, selected) at zero-based positions (x, y).

    Args:
        s: S_X, the smoothed single-template image (-inf without data).
        x, y: positions (px, zero-based).
        thresh: the single-template threshold (DetectionImage.thresh_flag).
        minarea: minimum connected pixels (SegmentConfig.minarea).
        radius: search radius for the peak (px).
        half: half-size of the examined patch (px); the connected region is counted within it.
    """
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    sp = np.pad(np.where(np.isfinite(s), s, -np.inf), half, mode="constant", constant_values=-np.inf)
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    peak = np.full(len(x), -np.inf, np.float32)
    selected = np.zeros(len(x), bool)
    for i, (xi, yi) in enumerate(zip(x, y)):
        ix, iy = int(np.round(xi)), int(np.round(yi))
        cut = sp[iy:iy + 2 * half + 1, ix:ix + 2 * half + 1]
        near = np.hypot(xx + ix - xi, yy + iy - yi) <= radius
        j = int(np.argmax(np.where(near, cut, -np.inf)))
        peak[i] = cut.flat[j]
        if peak[i] >= thresh:
            lab, _ = label(cut >= thresh, structure=np.ones((3, 3)))
            selected[i] = (lab == lab.flat[j]).sum() >= minarea
    return peak, selected
