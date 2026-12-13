"""Background of a mosaic as a linear superposition of background maps on a region map.

Every exposure of a drizzled mosaic brings its own pedestal, and a mosaic pixel holds the weighted mean of the
pedestals of the exposures that cover it. The background therefore steps at the edges of the exposure footprints,
where filters and low-order polynomials fail. The model here is linear in a set of maps M_j,

    B(x) = sum_j c_j M_j(x),

fitted by weighted least squares to the pixels without sources. The maps follow from a region map, an integer image
in which pixels with the same value are covered by the same set of exposures (from the WCS of the exposures; see
`footprint_regions`):

    exposure_design     M_e(x) = w_e / sum of w over the exposures that cover x, for every exposure e: one pedestal per
                        exposure (few unknowns; thin slivers between footprints are constrained by their exposures)
    region_design       one level per region (the most general piecewise-constant model)

Maps that are not constant within a region (a gradient, a scattered-light template) are passed as dense maps and
fitted together with the region maps. Sources are kept out with a mask (the grown segmentation map); clipping the
residuals of the fit is an option for images without a deep mask.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.wcs import WCS
from scipy import ndimage

from onecat.logs import check_range

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RegionDesign:
    """Background maps that are constant within the regions of a region map.

    Attributes:
        regions: Integer image, values 0 .. R - 1; negative where the mosaic has no data.
        matrix: (R, J) value of each of the J maps in each of the R regions: M_j(x) = matrix[regions(x), j].
    """

    regions: np.ndarray
    matrix: np.ndarray

    def maps_at(self, coeffs: np.ndarray) -> np.ndarray:
        """The superposition sum_j coeffs_j M_j as an image (0 where there is no region)."""
        levels = self.matrix @ np.asarray(coeffs, float)
        return np.where(self.regions >= 0, levels[np.clip(self.regions, 0, None)], 0.0)


@dataclass(frozen=True)
class BackgroundFit:
    """Result of `fit_background`.

    Attributes:
        model: Background image (0 where there is no region).
        coeffs: Coefficients of the region maps, then of the dense maps.
        n_used: Number of pixels in the last fit.
        sigma: Robust scatter of the noise-normalized residuals of those pixels (1 for a correct weight map).
    """

    model: np.ndarray
    coeffs: np.ndarray
    n_used: int
    sigma: float


def footprint_regions(footprints: Sequence[np.ndarray]) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Region map of a set of exposure footprints: pixels covered by the same exposures share a region.

    Args:
        footprints: One boolean image per exposure, True where the exposure covers the pixel.

    Returns:
        The region map (-1 where no exposure covers the pixel) and, per region, the indices of its exposures.
    """
    rng = np.random.default_rng(0)
    key = np.zeros(np.shape(footprints[0]), np.uint64)
    for f, h in zip(footprints, rng.integers(1, 2 ** 63, size=len(footprints), dtype=np.uint64) | np.uint64(1)):
        key += np.asarray(f, bool).astype(np.uint64) * h            # a random 64-bit code per exposure: the sum names the set
    covered = key != 0
    _, first, inverse = np.unique(key[covered], return_index=True, return_inverse=True)
    regions = np.full(key.shape, -1, np.int64)
    regions[covered] = inverse
    pix = np.flatnonzero(covered.ravel())[first]
    members = [tuple(int(e) for e, f in enumerate(footprints) if np.asarray(f).ravel()[p]) for p in pix]
    return regions, members


def exposure_design(regions: np.ndarray, members: Sequence[Sequence[int]], weights: Sequence[float] | None = None) -> RegionDesign:
    """One map per exposure: its share of the weight in every region it covers.

    Args:
        regions: Region map (negative: no data).
        members: Per region, the indices of the exposures that cover it.
        weights: Weight of each exposure in the mosaic (its exposure time); equal weights by default.
    """
    n_exp = 1 + max(max(m) for m in members if len(m))
    w = np.ones(n_exp) if weights is None else np.asarray(weights, float)
    matrix = np.zeros((len(members), n_exp))
    for r, m in enumerate(members):
        if len(m):
            matrix[r, list(m)] = w[list(m)] / w[list(m)].sum()
    return RegionDesign(np.asarray(regions), matrix)


def region_design(regions: np.ndarray) -> RegionDesign:
    """One map per region: an independent level in every region."""
    regions = np.asarray(regions)
    return RegionDesign(regions, np.eye(int(regions.max()) + 1))


def fit_background(image: np.ndarray, design: RegionDesign, weight: np.ndarray | None = None, mask: np.ndarray | None = None,
                   dense_maps: Sequence[np.ndarray] = (), clip: float = 0.0, grow: int = 3, n_iter: int = 4,
                   prior_sigma: float | None = None, ridge: float = 1e-8) -> BackgroundFit:
    """Fit the background as a linear superposition of maps, on the pixels without sources.

    Weighted least squares of image = sum_j c_j M_j over the region maps of `design` and the dense maps. Region maps
    enter through per-region sums, so the fit costs a few passes over the image whatever the number of maps. With
    `clip` > 0, after each fit pixels whose noise-normalized residual lies more than `clip` robust sigma from zero leave the fit
    (sources below the detection mask) together with their neighbours within `grow` pixels (the wings of those
    sources), and the fit is repeated.

    Args:
        image: Science image.
        design: Region maps.
        weight: Inverse variance per pixel (0: no data); uniform by default.
        mask: True where a pixel must not be used (detected sources, grown).
        dense_maps: Further maps, not constant within regions, fitted together with the region maps.
        clip: Residual clip in robust sigma; 0 (default): no clipping, the mask alone keeps sources out. Clipping
            helps when the mask misses sources, but on a deep mosaic it removes fainter sources where more
            exposures overlap, which lowers the fitted level there (measured on UDS F250M: the scatter of the
            blank-sky means of the regions rose by 60% with clip = 3 and fell by 10% without).
        grow: Clipped pixels are grown by this many pixels.
        n_iter: Number of fits (the clipping acts between them).
        prior_sigma: Expected scatter of the region-map coefficients about their mean, in image units. Real
            mosaics have sets of exposures that the data cannot tell apart except in thin slivers, where an
            unconstrained fit then puts large pedestals of opposite sign; the prior keeps a coefficient at the
            mean unless the data move it. None: no prior.
        ridge: Relative regularization of the normal matrix: maps that the data cannot tell apart (exposures that
            always occur together) share the level instead of making the system singular.

    Returns:
        The model image, the coefficients, the number of pixels used and the residual scatter.
    """
    image = np.asarray(image, float)
    reg = np.asarray(design.regions)
    wht = np.ones(image.shape) if weight is None else np.where(np.isfinite(weight), np.asarray(weight, float), 0.0)
    use = (reg >= 0) & (wht > 0) & np.isfinite(image)
    if mask is not None:
        use &= ~np.asarray(mask, bool)
    dense = [np.asarray(d, float) for d in dense_maps]
    n_reg, n_map = design.matrix.shape
    a = design.matrix
    coeffs, sigma = np.zeros(n_map + len(dense)), 1.0
    for it in range(max(n_iter, 1)):
        r, w, y = reg[use], wht[use], image[use]
        sw = np.bincount(r, weights=w, minlength=n_reg)
        normal = np.zeros((n_map + len(dense),) * 2)
        rhs = np.zeros(n_map + len(dense))
        normal[:n_map, :n_map] = a.T @ (sw[:, None] * a)
        rhs[:n_map] = a.T @ np.bincount(r, weights=w * y, minlength=n_reg)
        for i, d in enumerate(dense):
            di = d[use]
            normal[:n_map, n_map + i] = normal[n_map + i, :n_map] = a.T @ np.bincount(r, weights=w * di, minlength=n_reg)
            rhs[n_map + i] = float((w * di * y).sum())
            for k, e in enumerate(dense[:i + 1]):
                normal[n_map + i, n_map + k] = normal[n_map + k, n_map + i] = float((w * di * e[use]).sum())
        if prior_sigma is not None:                              # penalty on the deviations from the mean coefficient
            normal[:n_map, :n_map] += (np.eye(n_map) - 1.0 / n_map) / prior_sigma ** 2
        scale = np.trace(normal) / len(normal)
        coeffs = np.linalg.solve(normal + ridge * scale * np.eye(len(normal)), rhs)
        model = design.maps_at(coeffs[:n_map]) + sum(c * d for c, d in zip(coeffs[n_map:], dense))
        z = (image[use] - model[use]) * np.sqrt(wht[use])
        sigma = float(1.4826 * np.median(np.abs(z - np.median(z))))
        log.debug("background fit %d: %d pixels, %d maps, residual scatter %.3f", it + 1, int(use.sum()), len(coeffs), sigma)
        if clip <= 0 or it == max(n_iter, 1) - 1:
            break
        out = np.zeros(image.shape, bool)
        out[use] = np.abs(z) > clip * sigma
        if not out.any():
            break
        use &= ~(ndimage.binary_dilation(out, iterations=grow) if grow > 0 else out)
    check_range(log, "background fit: scatter of the noise-normalized residuals", sigma, 0.7, 1.5,
                why="1 for a correct weight map and mask; outside, the weights or the source mask are off")
    return BackgroundFit(np.where(reg >= 0, model, 0.0), coeffs, int(use.sum()), sigma)


def subtract_background(image: np.ndarray, design: RegionDesign, **kwargs) -> tuple[np.ndarray, BackgroundFit]:
    """The image minus its fitted background (see `fit_background` for the arguments), and the fit."""
    fit = fit_background(image, design, **kwargs)
    return np.asarray(image, float) - fit.model, fit


@dataclass(frozen=True)
class RegionRaster:
    """An exposure region map rasterized onto a section (`rasterize_regions`).

    Attributes:
        regions: Integer image of the section, 0 .. R - 1 per region, -1 outside every region.
        frames: Per region, the exposures (file names) that cover it.
    """

    regions: np.ndarray
    frames: list[list[str]]


def rasterize_regions(geojson: str | Path | dict, wcs: WCS, x0: int, y0: int, nx: int, ny: int) -> RegionRaster:
    """Rasterize a mophongo PSF region map (GeoJSON on the sky; every feature one set of overlapping exposures) onto
    the section x0:x0+nx, y0:y0+ny of the mosaic with WCS `wcs` (zero-based pixels).

    Regions are numbered in the order of their features that fall in the section. Each feature is filled within its
    own bounding box (polygons with holes and MultiPolygons included), so the cost follows the area of the regions.
    """
    import json
    import re

    from skimage.draw import polygon

    feats = (json.loads(Path(geojson).read_text()) if not isinstance(geojson, dict) else geojson)["features"]
    reg = np.full((ny, nx), -1, np.int32)
    frames: list[list[str]] = []
    for f in feats:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        rings = []
        for poly in polys:
            rr = []
            for ring in poly:
                a = np.asarray(ring, float)
                px, py = wcs.all_world2pix(a[:, 0], a[:, 1], 0)
                rr.append((px - x0, py - y0))
            rings.append(rr)
        xs = np.concatenate([p[0][0] for p in rings])
        ys = np.concatenate([p[0][1] for p in rings])
        bx0, bx1 = max(int(np.floor(xs.min())), 0), min(int(np.ceil(xs.max())) + 1, nx)
        by0, by1 = max(int(np.floor(ys.min())), 0), min(int(np.ceil(ys.max())) + 1, ny)
        if bx0 >= bx1 or by0 >= by1:
            continue
        m = np.zeros((by1 - by0, bx1 - bx0), bool)
        for p in rings:
            part = np.zeros_like(m)
            r, c = polygon(p[0][1] - by0, p[0][0] - bx0, shape=m.shape)
            part[r, c] = True
            for hx, hy in p[1:]:
                r, c = polygon(hy - by0, hx - bx0, shape=m.shape)
                part[r, c] = False
            m |= part
        if not m.any():
            continue
        reg[by0:by1, bx0:bx1][m] = len(frames)
        frames.append(re.findall(r"([A-Za-z0-9_\-]+\.fits)", str(f["properties"].get("frame_list", ""))))
    log.debug("rasterized %d regions onto %d x %d px at (%d, %d); %.1f%% covered", len(frames), nx, ny, x0, y0,
              100 * float((reg >= 0).mean()))
    return RegionRaster(reg, frames)


def build_region_map(wcs_csv: str | Path, out: str | Path, area_min: float = 100.0,
                     section: tuple[str | Path, int, int, int, int] | None = None, name: str = "band") -> Path:
    """mophongo PSF region map of a mosaic from the WCS of its exposures (grizli *_wcs.csv): one region per distinct set
    of overlapping exposures, written as GeoJSON (rasterize_regions reads it onto a section).

    Needs mophongo (mophongo.psf_map, with the iterative sliver merge of 2026-12-13: before it, one pass left most
    slivers small and dropped GeometryCollection parts, about 10% of the area). mophongo runs in its own environment:
    put onecat on its path (PYTHONPATH=<onecat>/src) and run `onecat region-map` there.

    Args:
        wcs_csv: the exposures' WCS table, next to <root>_drc_sci.fits.
        out: GeoJSON to write.
        area_min: regions smaller than this (arcsec^2) merge into their neighbor with the longest shared edge
            (mophongo's default 100 arcsec^2 = 62,500 px at 40 mas).
        section: (mosaic FITS, x0, y0, width, height): only the exposures that touch this section (5 arcsec margin).
        name: label stored in the map.
    """
    try:
        from mophongo.psf import DrizzlePSF
        from mophongo.psf_map import PSFRegionMap
    except ImportError as e:
        raise ImportError("build_region_map needs mophongo (mophongo.psf_map); run it in mophongo's environment with "
                          "onecat on PYTHONPATH") from e
    wcs_csv = Path(wcs_csv)
    _, _, footprints, _ = DrizzlePSF.read_wcs_csv(str(wcs_csv).replace("_wcs.csv", "_drc_sci.fits"),
                                                  csv_file=str(wcs_csv))
    n_all = len(footprints)
    if section is not None:
        from astropy.io import fits
        from shapely.geometry import Polygon

        mosaic, x0, y0, w, h = section
        mos = WCS(fits.getheader(mosaic))
        box = Polygon(np.column_stack(mos.all_pix2world([x0, x0 + w, x0 + w, x0], [y0, y0, y0 + h, y0 + h], 0)))
        box = box.buffer(5 / 3600)
        footprints = {k: f for k, f in footprints.items() if f.intersects(box)}
    log.info("%s: %d of %d exposures%s", wcs_csv.name, len(footprints), n_all,
             "" if section is None else f" touch the section {section[1:]}")
    rmap = PSFRegionMap.from_footprints(footprints, area_factor=area_min, name=name)
    n_frames = np.array([len(f) for f in rmap.regions["frame_list"]])
    log.info("%d regions (below %.0f arcsec^2 merged into a neighbor); exposures per region: min %d, median %d, max %d",
             len(n_frames), area_min, n_frames.min(), np.median(n_frames), n_frames.max())
    out = Path(out)
    rmap.to_file(str(out))
    return out
