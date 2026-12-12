"""SED templates: the expected flux in each band, up to a scale.

The default bank, for any set of bands:
    line_<band>    an emission line at the band center, in every band whose bandpass contains that wavelength, with
                   flux density proportional to 1 / bandwidth (a line in a medium band also counts in its broad band;
                   duplicates dropped)
    flat           flat f_nu in every band
    quiescent_z3   a quiescent galaxy at z = 3
    sf_z7          a typical star-forming galaxy at z = 7
    lrd_z6         a little red dot at z = 6
The three shapes are band averages of real SEDs through the EAZY filter curves (data/shape_templates.json, made by
scripts/make_shape_templates.py, with their sources).
"""
from __future__ import annotations

import json
import logging
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from onecat.bands import BAND_EDGES

_SHAPES = json.loads(files("onecat").joinpath("data/shape_templates.json").read_text())
SHAPE_TEMPLATES: dict[str, dict[str, float]] = {k: v["bands"] for k, v in _SHAPES.items()}
SHAPE_SOURCES: dict[str, str] = {k: f"{v['source']}, z = {v['z']}" for k, v in _SHAPES.items()}
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Template:
    """An SED template: a name, the relative flux in each band (in the order of the bands it was made for) and its
    prior weight (relative; the weighted and Bayesian combinations of onecat.matched normalize the bank to sum 1)."""

    name: str
    weights: np.ndarray
    prior: float = 1.0

    def __post_init__(self) -> None:
        w = np.asarray(self.weights, float)
        if w.ndim != 1 or not np.all(np.isfinite(w)) or np.any(w < 0) or not np.any(w > 0):
            raise ValueError(f"template {self.name}: weights must be finite, non-negative and not all zero")
        if not (np.isfinite(self.prior) and self.prior > 0):
            raise ValueError(f"template {self.name}: prior must be positive")
        object.__setattr__(self, "weights", w)


def log_priors(bank: Sequence[Template]) -> np.ndarray:
    """ln w_k: the templates' prior weights normalized to sum 1."""
    p = np.array([t.prior for t in bank], float)
    return np.log(p / p.sum())


def _edges(bands: Sequence[str], edges: Mapping[str, tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    missing = [b for b in bands if b.lower() not in edges]
    if missing:
        raise KeyError(f"no bandpass for {missing}: pass their half-power edges (micron) in edges")
    lo = np.array([edges[b.lower()][0] for b in bands])
    hi = np.array([edges[b.lower()][1] for b in bands])
    return lo, hi


HST_BANDS = frozenset({"f435w", "f475w", "f555w", "f606w", "f625w", "f775w", "f814w", "f850lp", "f105w", "f125w", "f140w",
                       "f160w"})


def line_templates(bands: Sequence[str], edges: Mapping[str, tuple[float, float]] = BAND_EDGES,
                   line_bands: Sequence[str] | None = None) -> list[Template]:
    """One line template per band in line_bands (default: every band that is not HST; a line in a broad HST band adds
    only a few percent to its flux), bluest first: a line at the band center, in every band that contains it (HST bands
    included), with flux density proportional to 1 / bandwidth; a band whose template equals an earlier one adds none."""
    lo, hi = _edges(bands, edges)
    use = [b.lower() not in HST_BANDS for b in bands] if line_bands is None else [b in set(line_bands) for b in bands]
    out: list[Template] = []
    for i in np.argsort(lo + hi, kind="stable"):
        if not use[i]:
            continue
        lam = 0.5 * (lo[i] + hi[i])
        w = np.where((lo <= lam) & (lam <= hi), 1.0 / (hi - lo), 0.0)
        if not any(np.array_equal(w, t.weights) for t in out):
            out.append(Template(f"line_{bands[i].lower()}", w))
    return out


def continuum_templates(bands: Sequence[str]) -> list[Template]:
    """'flat': flat f_nu in every band."""
    return [Template("flat", np.ones(len(bands)))]


def shape_templates(bands: Sequence[str], shapes: Mapping[str, Mapping[str, float]] = SHAPE_TEMPLATES) -> list[Template]:
    """SED-shape templates from band values; a shape without a value for one of the bands is skipped with a warning."""
    out = []
    for name, shape in shapes.items():
        lacking = [b for b in bands if b.lower() not in shape]
        if lacking:
            warnings.warn(f"template {name} skipped: no value for {lacking}", stacklevel=2)
            continue
        out.append(Template(name, np.array([shape[b.lower()] for b in bands])))
    return out


def identity_bank(bands: Sequence[str]) -> list[Template]:
    """One template per band (weight 1 in that band only): max-matched over it is the union of single-band detections."""
    eye = np.eye(len(bands))
    return [Template(f"band_{b}", eye[i]) for i, b in enumerate(bands)]


def covered_bank(bank: Sequence[Template], coverage: Sequence[float], min_coverage: float = 0.1) -> list[Template]:
    """The templates whose main band (the band of largest weight; for several, the best covered) covers at least
    min_coverage of the footprint (Bands.coverage). Drops the line templates of patchy bands, which add noise peaks
    and trials where they have data; their bands still count in every other template."""
    coverage = np.asarray(coverage, float)
    keep = []
    for t in bank:
        main = np.flatnonzero(t.weights == t.weights.max())
        if coverage[main].max() >= min_coverage:
            keep.append(t)
        else:
            log.info("template %s dropped: its band covers %.2f of the footprint (minimum %.2f)", t.name,
                     coverage[main].max(), min_coverage)
    return keep


def default_bank(bands: Sequence[str], edges: Mapping[str, tuple[float, float]] = BAND_EDGES,
                 shapes: Mapping[str, Mapping[str, float]] = SHAPE_TEMPLATES) -> list[Template]:
    """The line templates, 'flat', then the SED shapes (quiescent_z3, sf_z7, lrd_z6)."""
    return line_templates(bands, edges) + continuum_templates(bands) + shape_templates(bands, shapes)
