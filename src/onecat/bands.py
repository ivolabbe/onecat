"""Bands on one pixel grid: science and weight images, from arrays or memory-mapped FITS files.

All bands share one PSF (PSF-matched before onecat) and one WCS. Missing data: weight 0 or non-finite.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

log = logging.getLogger(__name__)

# Approximate half-power bandpasses (micron). Extend with Bands.edges or the edges argument of the template functions.
BAND_EDGES: dict[str, tuple[float, float]] = {
    "f435w": (0.361, 0.486), "f475w": (0.393, 0.551), "f555w": (0.458, 0.620), "f606w": (0.470, 0.718),
    "f625w": (0.545, 0.708), "f775w": (0.693, 0.862), "f814w": (0.694, 0.964), "f850lp": (0.832, 1.050),
    "f070w": (0.624, 0.781), "f090w": (0.795, 1.005), "f115w": (1.013, 1.282), "f140m": (1.331, 1.479),
    "f150w": (1.331, 1.668), "f162m": (1.542, 1.713), "f182m": (1.722, 1.968), "f187n": (1.863, 1.884),
    "f200w": (1.755, 2.226), "f210m": (1.992, 2.201), "f250m": (2.412, 2.595), "f277w": (2.416, 3.127),
    "f300m": (2.831, 3.157), "f335m": (3.177, 3.537), "f356w": (3.140, 3.980), "f360m": (3.426, 3.814),
    "f410m": (3.866, 4.302), "f430m": (4.167, 4.398), "f444w": (3.880, 4.986), "f460m": (4.515, 4.747),
    "f470n": (4.683, 4.733), "f480m": (4.662, 4.973),
}


class Bands:
    """Science and weight images of N bands on one grid.

    Use `Bands.from_arrays` or `Bands.from_fits`. Images are read in strips of rows (`read_rows`), so FITS files are
    memory-mapped and never loaded whole except one band at a time (`read_band`).

    A band may carry an exposure region map (integer image on the same grid, -1 outside every region; e.g. a
    rasterized mophongo PSF region map): pixels with the same value are covered by the same set of exposures. The
    detection noise model "regions" (DetectConfig.noise) takes one noise factor per region of it.
    """

    def __init__(self, names: Sequence[str], scis: Sequence, whts: Sequence, wcs: WCS | None = None,
                 regions: Mapping[str, np.ndarray] | None = None) -> None:
        if len(names) != len(scis) or len(names) != len(whts):
            raise ValueError("names, scis and whts must have the same length")
        shapes = {np.shape(a) for a in (*scis, *whts, *(regions or {}).values())}
        if len(shapes) != 1 or len(next(iter(shapes))) != 2:
            raise ValueError(f"all science, weight and region images must be 2D with one shape, got {shapes}")
        self.names = [n.lower() for n in names]
        self._scis = list(scis)
        self._whts = list(whts)
        self.wcs = wcs
        self.regions = {k.lower(): v for k, v in (regions or {}).items()}
        unknown = set(self.regions) - set(self.names)
        if unknown:
            raise ValueError(f"region maps for bands that are not given: {sorted(unknown)}")

    @classmethod
    def from_arrays(cls, scis: Mapping[str, np.ndarray], whts: Mapping[str, np.ndarray] | None = None,
                    rmss: Mapping[str, np.ndarray] | None = None, wcs: WCS | None = None,
                    regions: Mapping[str, np.ndarray] | None = None) -> Bands:
        """Bands from in-memory arrays, with weights or rms images (rms: inf or NaN without data), and optional
        exposure region maps per band."""
        if (whts is None) == (rmss is None):
            raise ValueError("give either whts or rmss")
        names = list(scis)
        if whts is None:
            whts = {b: _rms_to_weight(np.asarray(rmss[b])) for b in names}
        return cls(names, [np.asarray(scis[b]) for b in names], [np.asarray(whts[b]) for b in names], wcs, regions)

    @classmethod
    def from_fits(cls, files: Mapping[str, tuple[str | Path, str | Path]], ext: int = 0,
                  regions: Mapping[str, np.ndarray] | None = None) -> Bands:
        """Bands from (science, weight) FITS files per band, memory-mapped (compressed .gz files are read whole), and
        optional exposure region maps per band."""
        scis, whts, wcs = [], [], None
        for fsci, fwht in files.values():
            for f in (fsci, fwht):
                if str(f).endswith(".gz"):
                    log.warning("%s is compressed: read whole into memory", f)
            scis.append(fits.getdata(fsci, ext=ext, memmap=True))
            whts.append(fits.getdata(fwht, ext=ext, memmap=True))
            if wcs is None:
                wcs = WCS(fits.getheader(fsci, ext=ext))
        return cls(list(files), scis, whts, wcs, regions)

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, columns) of every band."""
        return tuple(np.shape(self._scis[0]))

    def coverage(self, strip_rows: int = 1024) -> np.ndarray:
        """Fraction of the footprint (pixels where any band has weight > 0) that each band covers."""
        n_band, n_any = np.zeros(len(self.names)), 0
        for r0 in range(0, self.shape[0], strip_rows):
            _, whts = self.read_rows(r0, min(r0 + strip_rows, self.shape[0]))
            has = np.array([w > 0 for w in whts])
            n_band += has.sum(axis=(1, 2))
            n_any += int(has.any(axis=0).sum())
        return n_band / max(n_any, 1)

    def read_band(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """(science, weight) of band i, whole, float32; non-finite science set to 0."""
        scis, whts = self.read_rows(0, self.shape[0], bands=[i])
        return scis[0], whts[0]

    def read_rows(self, r0: int, r1: int, bands: Sequence[int] | None = None) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Science and weight rows r0:r1 of the given bands (default all), float32; non-finite science set to 0 and
        non-finite or negative weights to 0."""
        return self.read_window(r0, r1, 0, self.shape[1], bands)

    def read_window(self, r0: int, r1: int, c0: int, c1: int,
                    bands: Sequence[int] | None = None) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Science and weight of rows r0:r1 and columns c0:c1, as read_rows."""
        idx = range(len(self.names)) if bands is None else bands
        scis, whts = [], []
        for i in idx:
            s = np.array(self._scis[i][r0:r1, c0:c1], dtype=np.float32)
            w = np.array(self._whts[i][r0:r1, c0:c1], dtype=np.float32)
            bad = ~np.isfinite(w) | (w < 0)
            w[bad] = 0.0
            s[~np.isfinite(s)] = 0.0
            scis.append(s)
            whts.append(w)
        return scis, whts


    def region_window(self, i: int, r0: int = 0, r1: int | None = None, c0: int = 0,
                      c1: int | None = None) -> np.ndarray | None:
        """The exposure region map of band i in rows r0:r1 and columns c0:c1 (int64), or None without a map."""
        reg = self.regions.get(self.names[i])
        if reg is None:
            return None
        ny, nx = self.shape
        return np.array(reg[r0:ny if r1 is None else r1, c0:nx if c1 is None else c1], dtype=np.int64)


def _rms_to_weight(rms: np.ndarray) -> np.ndarray:
    """1 / rms^2, and 0 where the rms is not finite or not positive."""
    good = np.isfinite(rms) & (rms > 0)
    return np.where(good, 1.0 / np.where(good, rms, 1.0) ** 2, 0.0).astype(np.float32)
