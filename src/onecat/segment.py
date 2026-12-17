"""SEP on a pre-smoothed detection image: the catalog's segmentation, repeated where onecat needs it.

Segmentation and deblending belong to the catalog pipeline (SEP in aperpy). onecat runs the same SEP call only to
repeat the detection experiment itself: completeness simulations (onecat.inject) and the negated-data purity
(onecat.purity). The image is already smoothed, so SEP runs without a filter, at an absolute threshold (G is
unit-normal, so the threshold is in sigma).

The alternative backend "saddle" (SegmentConfig.backend) splits sources by saddle points, as the Legacy Surveys
detection does. Every local maximum above the threshold is a candidate peak. Going from the brightest to the faintest,
a candidate becomes a source only if the image drops by at least max(saddle_min, saddle_fraction * peak) on every path
to a brighter source; otherwise it belongs to that source. A watershed of the pixels above the threshold, seeded at the
accepted peaks, then gives each source its segment. Unlike SEP's multi-threshold deblending, the split depends on
absolute saddle depths in sigma, so noise peaks on the wings of a bright source do not become separate sources.

saddle_peaks reimplements the peak test of sed_matched_detection in py/legacypipe/detection.py of legacypipe
(Lang et al., DESI Legacy Imaging Surveys; https://github.com/legacysurvey/legacypipe, commit ce11c33,
BSD-3-Clause license).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from astropy.table import Table
from scipy import ndimage

from onecat.config import SegmentConfig

log = logging.getLogger(__name__)

SADDLE_RADIUS = 50      # px; as legacypipe, a candidate is compared only with sources within this box half-width


@dataclass
class Segmentation:
    """Segmentation map (0 background, labels 1..n) and objects (row i has label i + 1)."""

    segmap: np.ndarray
    objects: Table

    def __len__(self) -> int:
        return len(self.objects)


def segment(image: np.ndarray, thresh: float, cfg: SegmentConfig = SegmentConfig()) -> Segmentation:
    """Segmentation of a pre-smoothed image at an absolute threshold; non-finite pixels are masked.

    cfg.backend "sep": sep.extract without a filter (the release). "saddle": saddle-point peaks (saddle_peaks) and a
    watershed of the pixels above the threshold. These are the detection segments; cfg.thresh_seg is not applied here
    (the catalog's segments grow in onecat.pipeline.make_catalog, grow_segmentation).
    """
    if cfg.backend == "saddle":
        return _segment_saddle(image, thresh, cfg)
    if cfg.backend == "sep":
        return _segment_sep(image, thresh, cfg)
    raise ValueError(f"unknown segmentation backend {cfg.backend!r} (sep or saddle)")


def _segment_sep(image: np.ndarray, thresh: float, cfg: SegmentConfig) -> Segmentation:
    """sep.extract on the pre-smoothed image, no filter."""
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


def grow_segmentation(image: np.ndarray, seg: Segmentation, thresh_seg: float, thresh: float,
                      shape_image: np.ndarray | None = None) -> Segmentation:
    """Grow every segment down to thresh_seg: a watershed of -image from the segments, over the pixels >= thresh_seg.

    Detection and deblending stay at `thresh`: the labels, their number and their order are unchanged, and a blob
    above thresh_seg without a segment gets no label. Two neighbors split at the saddle between them. The pixels of
    the original segments stay in them. x, y, a, b, theta and npix of the objects are measured on the grown segments
    with the pixel values of shape_image (default `image`; a linear image such as the S/N of the winning template
    avoids the compression of G at low values), as SEP does; the other columns (flux, peak, ...) stay those of the
    detection segment.
    """
    from skimage.segmentation import watershed

    if not thresh_seg < thresh:
        raise ValueError(f"thresh_seg {thresh_seg} must be below the detection threshold {thresh}")
    finite = np.isfinite(image)
    with np.errstate(invalid="ignore"):
        mask = (finite & (image >= thresh_seg)) | (seg.segmap > 0)
    segmap = watershed(-np.where(finite, image, 0.0), seg.segmap, mask=mask, connectivity=2).astype(np.int32)
    shape = image if shape_image is None else shape_image
    peaks = np.column_stack([seg.objects["ypeak"], seg.objects["xpeak"]]).astype(np.int64)
    new = _saddle_objects(np.where(np.isfinite(shape), shape, 0.0), thresh_seg, segmap, peaks)
    objects = seg.objects.copy()
    for col in ("x", "y", "a", "b", "theta", "npix"):
        objects[col] = new[col].astype(objects[col].dtype)
    log.debug("grown to %.2f sigma: %d segments, %d -> %d pixels", thresh_seg, len(objects),
              np.count_nonzero(seg.segmap), np.count_nonzero(segmap))
    return Segmentation(segmap=segmap, objects=objects)


def gaussian_acf(kernel_fwhm: float, r: int | None = None) -> np.ndarray:
    """Noise autocorrelation of white noise smoothed with a Gaussian of FWHM kernel_fwhm (px): exp(-d^2 / (4 sigma^2)),
    (2r + 1)^2 lags, 1 at lag 0; r defaults to 3 sigma of the autocorrelation (2 sqrt(2) sigma). The model when no
    measured autocorrelation (noise.pixel_autocorrelation on the map's blank sky) is at hand."""
    s = kernel_fwhm / 2.3548
    r = int(np.ceil(3 * np.sqrt(2) * s)) if r is None else int(r)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return np.exp(-(xx**2 + yy**2) / (4 * s**2))


def sum_variance(mask: np.ndarray, acf: np.ndarray) -> float:
    """Variance of the sum of a unit-variance noise image over the pixels in mask, for noise with autocorrelation acf
    (odd square, 1 at its center): sum_ij rho(x_i - x_j) = sum over the mask of (mask correlated with rho)."""
    from scipy.signal import fftconvolve

    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return 0.0
    r = acf.shape[0] // 2
    box = mask[max(ys.min() - r, 0):ys.max() + r + 1, max(xs.min() - r, 0):xs.max() + r + 1].astype(np.float64)
    return float((fftconvolve(box, acf, mode="same") * box).sum())


def grow_rings(image: np.ndarray, seg: Segmentation, thresh: float, ring_snr: float = 2.0,
               acf: np.ndarray | None = None, ring_npix: int | None = None, max_dist: float = 200.0,
               shape_image: np.ndarray | None = None, psf_profile: np.ndarray | None = None,
               psf_level: float = 1.0) -> Segmentation:
    """Grow every segment ring by ring while each ring is significant: the source's support.

    `image` is a significance map (unit noise per pixel, e.g. G or a smoothed S/N image). Every finite pixel goes to the
    basin of one segment (a watershed of -image from the segments over the whole map, so neighbors split at the saddle
    between them); the segment's own pixels stay in it. Each segment then takes the pixels of its basin in shells of
    equal distance from the segment (distance_transform_edt), whole shells at a time until a ring holds at least
    ring_npix pixels: a ring is added while sum(image over the ring) / sqrt(var) >= ring_snr, with var the variance of
    that sum for noise with autocorrelation acf (sum_variance, so the correlation of the smoothed map's pixels is
    included); the first ring below it stops the growth. The rings are fixed by geometry, not by the pixel values, so a
    ring of pure noise sums to zero on average; a ring averages over many pixels, so noise fingers do not pass; and the
    support grows with the brightness of the source: the curve of growth, read as a significance. Detection and
    deblending stay at `thresh`: labels, their number and order are unchanged.

    With psf_profile (the PSF convolved with the map's kernel, peak 1, odd square, centered), every segment first takes
    the pixels of its basin where a point source of its peak value nu would still be above psf_level: nu * P(x - peak)
    >= psf_level. That is the support its peak alone implies (larger for brighter sources, out to the PSF wings), and
    the rings start from it and add the resolved light.

    Args:
        image: significance map, unit noise per pixel.
        seg: the detection segmentation of image at thresh.
        thresh: the detection threshold (the segments' own level).
        ring_snr: the significance a ring must reach (sigma).
        acf: noise autocorrelation of image (odd square, 1 at the center); default the white-noise model of a 4 px
            Gaussian kernel (gaussian_acf).
        ring_npix: pixels per ring at least; default twice the noise correlation area sum(acf) (about two independent
            elements of the map).
        max_dist: no growth beyond this distance from the detection segment (px).
        shape_image: the image x, y, a, b, theta, npix are measured on (default image).
        psf_profile: PSF convolved with the map's kernel, normalized to peak 1 (see above); None: no PSF support.
        psf_level: the level of image (sigma) the PSF support reaches down to.
    """
    from skimage.segmentation import watershed

    acf = gaussian_acf(4.0) if acf is None else np.asarray(acf, np.float64)
    if acf.ndim != 2 or acf.shape[0] != acf.shape[1] or acf.shape[0] % 2 != 1:
        raise ValueError(f"acf must be an odd square array, not {acf.shape}")
    n_ring = int(ring_npix) if ring_npix else max(4, round(2 * float(acf.sum())))
    finite = np.isfinite(image)
    img = np.where(finite, image, 0.0)
    segmap = seg.segmap.copy()
    n_rings = np.zeros(len(seg) + 1, np.int64)
    if len(seg):
        basins = watershed(-img, seg.segmap, mask=finite, connectivity=2).astype(np.int32)
        if psf_profile is not None:
            _add_psf_support(segmap, basins, img, seg.objects, np.asarray(psf_profile, np.float64), psf_level)
        dist = ndimage.distance_transform_edt(segmap == 0)
        slices = ndimage.find_objects(basins)
        for lab, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            b = basins[sl] == lab
            d = np.where(b & (segmap[sl] == 0), np.ceil(dist[sl]), 0).astype(np.int64)
            counts = np.bincount(d.ravel(), minlength=2)
            shell, top = 1, min(int(max_dist), len(counts) - 1)
            while shell <= top:
                end, n = shell, counts[shell]
                while n < n_ring and end < top:                    # whole shells until the ring is large enough
                    end += 1
                    n += counts[end]
                ring = (d >= shell) & (d <= end)
                if n < n_ring // 2:
                    break
                if img[sl][ring].sum() / np.sqrt(sum_variance(ring, acf)) < ring_snr:
                    break
                segmap[sl][ring] = lab
                n_rings[lab] += 1
                shell = end + 1
    # moments weighted by the positive part: ring pixels include negative noise, which threshold segments never hold
    shape = img if shape_image is None else np.where(np.isfinite(shape_image), shape_image, 0.0)
    peaks = np.column_stack([seg.objects["ypeak"], seg.objects["xpeak"]]).astype(np.int64)
    new = _saddle_objects(np.clip(shape, 0.0, None), thresh, segmap, peaks)
    objects = seg.objects.copy()
    for col in ("x", "y", "a", "b", "theta", "npix"):
        objects[col] = new[col].astype(objects[col].dtype)
    objects["n_rings"] = n_rings[1:]
    log.debug("grown by rings (>= %d px, %.1f sigma): %d segments, %d -> %d pixels", n_ring, ring_snr, len(objects),
              np.count_nonzero(seg.segmap), np.count_nonzero(segmap))
    return Segmentation(segmap=segmap, objects=objects)


def _add_psf_support(segmap: np.ndarray, basins: np.ndarray, img: np.ndarray, objects: Table, profile: np.ndarray,
                     level: float) -> None:
    """In place: every object takes the unlabeled pixels of its basin where its peak times the profile is >= level."""
    if profile.ndim != 2 or profile.shape[0] != profile.shape[1] or profile.shape[0] % 2 != 1:
        raise ValueError(f"psf_profile must be an odd square array, not {profile.shape}")
    profile = profile / profile.max()
    r = profile.shape[0] // 2
    ny, nx = img.shape
    for lab, (py, px) in enumerate(zip(objects["ypeak"], objects["xpeak"], strict=True), start=1):
        nu = float(img[py, px])
        y0, y1, x0, x1 = max(py - r, 0), min(py + r + 1, ny), max(px - r, 0), min(px + r + 1, nx)
        stamp = nu * profile[y0 - py + r:y1 - py + r, x0 - px + r:x1 - px + r] >= level
        win = (slice(y0, y1), slice(x0, x1))
        take = stamp & (basins[win] == lab) & (segmap[win] == 0)
        segmap[win][take] = lab


def saddle_peaks(image: np.ndarray, thresh: float, saddle_min: float = 2.0, saddle_fraction: float = 0.1) -> np.ndarray:
    """Peaks above thresh separated from every brighter source by a saddle; (n, 2) int (row, column), brightest first.

    Candidates are the pixels above thresh that are >= their 8 neighbors (border pixels excluded). For a candidate of
    height Y, the level is Y - max(saddle_min, saddle_fraction * Y). Its region is the 4-connected region above that
    level of the image grey-dilated with a 4-connected footprint, restricted to the candidate's connected region at
    the lowest saddle level thresh - saddle_min, to the box within SADDLE_RADIUS px, and with its holes filled. The
    candidate is rejected if its region holds an accepted peak. Either way the region joins a veto map: later
    (fainter) candidates inside it are rejected without a test. Non-finite pixels count as below the threshold.
    """
    if not saddle_min > 0:
        raise ValueError(f"saddle_min must be positive, got {saddle_min}")
    img = np.where(np.isfinite(image), image, -np.inf)
    cand = (img > thresh) & (img >= ndimage.maximum_filter(img, size=3))
    cand[0, :] = cand[-1, :] = cand[:, 0] = cand[:, -1] = False

    four = ndimage.generate_binary_structure(2, 1)
    dil = ndimage.grey_dilation(img, footprint=four)
    lowest = ndimage.binary_dilation(dil > thresh - saddle_min, structure=four)  # 1 px margin, as legacypipe
    blobs, _ = ndimage.label(lowest)
    slices = ndimage.find_objects(blobs)

    py, px = np.nonzero(cand)
    order = np.argsort(-img[py, px], kind="stable")
    py, px = py[order], px[order]
    keep = np.zeros(len(py), bool)
    veto = np.zeros(img.shape, bool)
    accepted = np.zeros(img.shape, bool)
    r = SADDLE_RADIUS
    n_veto = 0
    for i, (y, x) in enumerate(zip(py, px)):
        if veto[y, x]:
            n_veto += 1
            continue
        peak = float(img[y, x])
        level = peak - max(saddle_min, saddle_fraction * peak)
        blob = blobs[y, x]
        sy, sx = slices[blob - 1]
        y0, x0 = max(y - r, sy.start), max(x - r, sx.start)
        win = (slice(y0, min(y + r + 1, sy.stop)), slice(x0, min(x + r + 1, sx.stop)))
        regions, _ = ndimage.label((dil[win] > level) & (blobs[win] == blob))
        region = ndimage.binary_fill_holes(regions == regions[y - y0, x - x0])
        keep[i] = not np.any(accepted[win] & region)
        veto[win] |= region
        accepted[y, x] = keep[i]
    log.debug("saddle peaks: %d candidates, %d in the veto map, %d cut by the saddle test, %d kept",
              len(py), n_veto, len(py) - n_veto - np.count_nonzero(keep), np.count_nonzero(keep))
    return np.column_stack([py[keep], px[keep]]).astype(np.int64)


def _segment_saddle(image: np.ndarray, thresh: float, cfg: SegmentConfig) -> Segmentation:
    """Saddle peaks as markers of a watershed on -image over the pixels >= thresh.

    The mask keeps 8-connected components of at least cfg.minarea pixels. Labels 1..n follow the peaks (brightest
    first); a component whose peaks all lost the saddle test to a source outside it stays unlabeled (0).
    """
    from skimage.segmentation import watershed

    finite = np.isfinite(image)
    with np.errstate(invalid="ignore"):
        above = finite & (image >= thresh)
    comps, n_comp = ndimage.label(above, structure=np.ones((3, 3), bool))
    npix_comp = np.bincount(comps.ravel(), minlength=n_comp + 1)
    mask = above & (npix_comp[comps] >= cfg.minarea)

    peaks = saddle_peaks(image, thresh, cfg.saddle_min, cfg.saddle_fraction)
    peaks = peaks[mask[peaks[:, 0], peaks[:, 1]]]
    n = len(peaks)
    markers = np.zeros(image.shape, np.int32)
    markers[peaks[:, 0], peaks[:, 1]] = np.arange(1, n + 1)
    segmap = watershed(-np.where(finite, image, 0.0), markers, mask=mask, connectivity=2).astype(np.int32)
    return Segmentation(segmap=segmap, objects=_saddle_objects(image, thresh, segmap, peaks))


def _saddle_objects(image: np.ndarray, thresh: float, segmap: np.ndarray, peaks: np.ndarray) -> Table:
    """x, y, a, b, theta, npix, peak, xpeak, ypeak per label 1..n; moments weighted by the pixel value, as SEP.

    a, b, theta follow SEP: a and b are the rms along the major and minor axes, theta = 0.5 atan2(2 xy, x2 - y2) in
    radians from the x axis, and a segment with nearly singular moments (x2 y2 - xy^2 < 1/144) gets 1/12 px^2 added
    to x2 and y2. x, y are zero-based pixel coordinates.
    """
    n = len(peaks)
    sel = np.flatnonzero(segmap)
    lab = segmap.ravel()[sel] - 1
    rows, cols = np.divmod(sel, segmap.shape[1])
    w = image.ravel()[sel].astype(np.float64)
    dx = (cols - peaks[lab, 1]).astype(np.float64)             # relative to the peak: no round-off on large images
    dy = (rows - peaks[lab, 0]).astype(np.float64)
    sw = np.bincount(lab, w, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx = np.bincount(lab, w * dx, n) / sw
        my = np.bincount(lab, w * dy, n) / sw
        x2 = np.bincount(lab, w * dx * dx, n) / sw - mx**2
        y2 = np.bincount(lab, w * dy * dy, n) / sw - my**2
        xy = np.bincount(lab, w * dx * dy, n) / sw - mx * my
    singular = x2 * y2 - xy**2 < 1.0 / 144.0
    x2 = np.where(singular, x2 + 1.0 / 12.0, x2)
    y2 = np.where(singular, y2 + 1.0 / 12.0, y2)
    half = 0.5 * (x2 + y2)
    root = np.sqrt(0.25 * (x2 - y2) ** 2 + xy**2)
    return Table({"x": peaks[:, 1] + mx, "y": peaks[:, 0] + my,
                  "a": np.sqrt(half + root), "b": np.sqrt(np.maximum(half - root, 0.0)),
                  "theta": 0.5 * np.arctan2(2.0 * xy, x2 - y2),
                  "npix": np.bincount(lab, minlength=n).astype(np.int64),
                  "peak": image[peaks[:, 0], peaks[:, 1]].astype(np.float64),
                  "xpeak": peaks[:, 1], "ypeak": peaks[:, 0]})
