"""Tracking aperpy's detection noise (DetectConfig.noise "aperpy"): onecat's reimplementation and the upstream code
it matches.

onecat does not import or copy aperpy. noise.aperpy_factors reimplements the renormalization inside aperpy's
build_detection.scaled_chi_mean (multi-Otsu weight classes, Gaussian fit to the negative half of the pixel histogram per
class, pixel scale), and chi_mean_image builds aperpy's chi-mean image from it (onecat.chimean.chi_mean, no smoothing).
APERPY_COMMIT and APERPY_SOURCE record the upstream commit and the hashes of the functions this reimplementation
matches. source_hashes reads them from an aperpy checkout; check_sync compares them, and tests/test_aperpy_sync.py runs
the upstream function on a small mosaic against chi_mean_image when ONECAT_APERPY_SRC names aperpy's
src/build_detection.py. A changed hash means aperpy changed: read the diff, update the reimplementation and the record.
"""
from __future__ import annotations

import ast
import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from onecat.bands import Bands
from onecat.noise import aperpy_factors, rescaled_rms

log = logging.getLogger(__name__)

APERPY_REPO = "https://github.com/astrowhit/aperpy"
APERPY_COMMIT = "ff13c2648941217d200f2a3bc9f4b4b1aab330f1"     # main, 2026-12-10, "Big detection update"
APERPY_SOURCE = {"scaled_chi_mean": "6de3e4f5732969f4", "chi_mean_moments": "5f917fb1fe8462fd"}


def source_hashes(build_detection: str | Path, names: Sequence[str] = tuple(APERPY_SOURCE)) -> dict[str, str | None]:
    """SHA-256 (16 hex digits) of the source of each named function in aperpy's build_detection.py, trailing blanks
    removed per line; None for a function the file does not define."""
    src = Path(build_detection).read_text()
    found = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            seg = ast.get_source_segment(src, node) or ""
            norm = "\n".join(line.rstrip() for line in seg.splitlines())
            found[node.name] = hashlib.sha256(norm.encode()).hexdigest()[:16]
    return {n: found.get(n) for n in names}


def check_sync(build_detection: str | Path) -> dict[str, bool]:
    """Whether each function of an aperpy checkout matches the source onecat reimplements (APERPY_SOURCE); a warning
    names the functions that changed."""
    have = source_hashes(build_detection)
    same = {n: have[n] == h for n, h in APERPY_SOURCE.items()}
    changed = [n for n, ok in same.items() if not ok]
    if changed:
        log.warning("aperpy's %s in %s differ from the source onecat reimplements (%s at %s): read the diff and update "
                    "noise.aperpy_factors, aperpy_sync.chi_mean_image and APERPY_SOURCE", changed, build_detection,
                    APERPY_REPO, APERPY_COMMIT[:7])
    return same


def chi_mean_image(bands: Bands, n_classes: int = 2, positive: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """aperpy's chi-mean image (scaled_chi_mean) by onecat: per band sci / rms with aperpy's factors (noise.aperpy_factors,
    n_classes weight classes), then (sqrt(sum_b S/N_b^2) - mu_n) / sd_n over the n bands with data (positive: the S/N
    clipped at 0 first).

    Returns:
        (image, n): float32 (0 where no band has data) and the number of bands with data (int16).
    """
    from onecat.chimean import chi_mean

    z = []
    for i, name in enumerate(bands.names):
        sci, wht = bands.read_band(i)
        nf = aperpy_factors(sci, wht, n_classes)
        log.debug("%s: aperpy factors %s at weight thresholds %s", name, nf.factors, nf.thresholds)
        rms = rescaled_rms(wht, nf)
        ok = np.isfinite(rms)
        z.append(np.where(ok, sci / np.where(ok, rms, 1.0), np.nan))
    return chi_mean(z, positive, "moments")
