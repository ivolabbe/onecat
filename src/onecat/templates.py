"""SED templates: the expected flux in each band, up to a scale.

The default bank, for any set of bands:
    line_<band>    an emission line at the band center, in every band whose bandpass contains that wavelength, with
                   flux density proportional to 1 / bandwidth (a line in a medium band also counts in its broad band;
                   duplicates dropped)
    flat           flat f_nu in every band
    quiescent_z3   a quiescent galaxy at z = 3
    dropout_<band> a typical star-forming galaxy at the redshift where <band> has dropped out (Lyman alpha at the band's
                   red half-power edge): F090W, F115W, F150W, F200W and F277W dropouts, z = 7.3, 9.6, 12.7, 17.3
                   and 24.7
    lrd_z6         a little red dot at z = 6
The shapes are band averages of real SEDs through the EAZY filter curves (data/shape_templates.json, made by
scripts/make_shape_templates.py, with their sources and redshifts).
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


def with_priors(bank: Sequence[Template], priors: Mapping[str, float] | None = None,
                line_default: float | None = None) -> list[Template]:
    """The bank with prior weights by template name, for the weighted and Bayesian combinations.

    Default: the measured prior of data/bank_prior.json (scripts/make_bank_prior.py): the share of release-catalog
    sources at a template S/N of 7 to 10 (MINERVA UDS and EGS) that each template describes best, corrected for
    noise. A line template without an estimate gets line_default (default: the median measured line weight); any
    other template without one keeps its prior.
    """
    if priors is None:
        data = json.loads(files("onecat").joinpath("data/bank_prior.json").read_text())
        priors = data["prior"]
        line_default = data["line_default"] if line_default is None else line_default
    out = []
    for t in bank:
        p = priors.get(t.name, line_default if t.name.startswith("line_") and line_default else t.prior)
        out.append(Template(t.name, t.weights, max(float(p), 1e-6)))
    return out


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
    """SED-shape templates from band values; a shape without a value for one of the bands is skipped with a warning,
    and so is a shape with no flux in any of the bands (a dropout template whose break lies redward of them all) and
    a dropout template whose dropout band is not among the bands (without it the template is a plain red continuum)."""
    out = []
    for name, shape in shapes.items():
        lacking = [b for b in bands if b.lower() not in shape]
        if lacking:
            warnings.warn(f"template {name} skipped: no value for {lacking}", stacklevel=2)
            continue
        w = np.array([shape[b.lower()] for b in bands])
        if w.max() < 0.05 * max(shape.values()):                 # only the leak of a dropped band is left
            log.info("template %s skipped: no flux in these bands", name)
            continue
        if name.startswith("dropout_") and name[8:] not in {b.lower() for b in bands}:
            log.info("template %s skipped: its dropout band is not among the bands, so the break cannot show", name)
            continue
        out.append(Template(name, w))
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
    """The line templates, 'flat', then the SED shapes (quiescent_z3, the five dropout templates, lrd_z6)."""
    return line_templates(bands, edges) + continuum_templates(bands) + shape_templates(bands, shapes)
