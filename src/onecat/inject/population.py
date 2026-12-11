"""Static population mix: the SED of an injected source, drawn by its magnitude.

A fixed table of SED classes (a redshift bin and, below z = 4.5, a rest-frame color) with their share of the sources
per F444W AB magnitude bin, and each class's SED as band values (data/population_mix.json, made by
scripts/make_population_mix.py from EAZY fits of deep fields, with its sources). The same table serves every field,
so injections need no photometric-redshift catalog of the field itself.

    mix = PopulationMix.load()
    k = mix.draw(rng, mags)          # class of every injected source
    sed = mix.seds(bands)[k]         # its flux per band, for unit flux in F444W

Brighter than the first magnitude bin and fainter than the last, the shares of that bin are used.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PopulationMix:
    """SED classes and their share of the sources against magnitude.

    Attributes:
        names: class names.
        redshifts: redshift of each class's SED.
        mag_centers: centers of the magnitude bins (AB, in the reference band), increasing.
        fraction: share of each class per magnitude bin, shape (classes, bins); every bin sums to 1.
        shapes: per class, the flux density in each band relative to the reference band.
        reference_band: band of the magnitudes and of the SED normalization.
        provenance: how the table was made.
    """

    names: tuple[str, ...]
    redshifts: np.ndarray
    mag_centers: np.ndarray
    fraction: np.ndarray
    shapes: Mapping[str, Mapping[str, float]]
    reference_band: str = "f444w"
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        frac = np.asarray(self.fraction, float)
        mags = np.asarray(self.mag_centers, float)
        if frac.shape != (len(self.names), mags.size) or np.any(frac < 0):
            raise ValueError("fraction must be non-negative with shape (classes, magnitude bins)")
        if mags.size > 1 and np.any(np.diff(mags) <= 0):
            raise ValueError("mag_centers must increase")
        if not np.allclose(frac.sum(axis=0), 1.0, atol=1e-3):
            raise ValueError("the fractions of every magnitude bin must sum to 1")
        if set(self.shapes) != set(self.names):
            raise ValueError("shapes needs one entry per class")
        object.__setattr__(self, "fraction", frac / frac.sum(axis=0))
        object.__setattr__(self, "mag_centers", mags)
        object.__setattr__(self, "redshifts", np.asarray(self.redshifts, float))

    @classmethod
    def load(cls, path: str | Path | None = None) -> PopulationMix:
        """The packaged table, or one of the same format at `path`."""
        text = files("onecat").joinpath("data/population_mix.json").read_text() if path is None else Path(path).read_text()
        d = json.loads(text)
        edges = np.asarray(d["mag_edges"], float)
        names = tuple(d["classes"])
        return cls(names=names, redshifts=np.array([d["classes"][k]["z"] for k in names]),
                   mag_centers=0.5 * (edges[:-1] + edges[1:]),
                   fraction=np.array([d["classes"][k]["fraction"] for k in names]),
                   shapes={k: d["classes"][k]["bands"] for k in names}, reference_band=d["reference_band"],
                   provenance=d.get("provenance", {}))

    def fractions(self, mag: float | Sequence[float] | np.ndarray) -> np.ndarray:
        """Share of each class at magnitude `mag` (AB, reference band), interpolated linearly between the bin centers
        and held outside them; shape (classes,) for one magnitude, else (len(mag), classes)."""
        m = np.atleast_1d(np.asarray(mag, float))
        out = np.stack([np.interp(m, self.mag_centers, row) for row in self.fraction], axis=1)
        return out[0] if np.ndim(mag) == 0 else out

    def draw(self, rng: np.random.Generator, mags: Sequence[float] | np.ndarray) -> np.ndarray:
        """A class index (into `names`) for every magnitude, drawn with the shares at that magnitude."""
        cdf = np.cumsum(self.fractions(np.asarray(mags, float).ravel()), axis=1)
        u = rng.random(cdf.shape[0])
        return np.minimum((u[:, None] >= cdf).sum(axis=1), len(self.names) - 1).reshape(np.shape(mags))

    def seds(self, bands: Sequence[str], weights: Sequence[float] | None = None) -> np.ndarray:
        """Flux per band of every class, shape (classes, bands).

        Args:
            bands: band names; every one needs a value in the table.
            weights: None: unit flux in the reference band. Band weights w_b of a flux stack: unit flux in the stack,
                sum_b w_b f_b / sum_b w_b = 1 (for injections whose magnitudes are those of the stack).
        """
        low = [b.lower() for b in bands]
        missing = sorted({b for b in low for k in self.names if b not in self.shapes[k]})
        if missing:
            raise KeyError(f"the population mix has no band value for {missing}")
        sed = np.array([[self.shapes[k][b] for b in low] for k in self.names], float)
        if weights is None:
            return sed
        w = np.asarray(weights, float)
        if w.shape != (len(low),) or np.any(w < 0) or not np.any(w > 0):
            raise ValueError("weights needs one non-negative value per band, not all zero")
        stack = sed @ w / w.sum()
        if np.any(stack <= 0):
            raise ValueError(f"classes without flux in the stack: {[k for k, s in zip(self.names, stack) if s <= 0]}")
        return sed / stack[:, None]
