"""One detection run end to end: the detection image, its threshold from the negated data, SEP once, and a simple
catalog (detection columns and one circular aperture per band), written next to G.

    1. G at a low scan threshold (DetectConfig, scan_sigma).
    2. The negated bands through the same detection: the catalog threshold is the lowest det_snr at which the negated
       detections are at most max_false of the data detections in the faintest factor of two (onecat.purity).
    3. G with that threshold (same noise factors, sigma_k and K_eff; the flag map follows the new single-template
       threshold), SEP once with the release settings (SegmentConfig), detection columns (onecat.catalog).
    4. One circular aperture per band on the bands as given (PSF-matched for colors), errors from the rescaled rms
       (pixel correlations ignored). Totals and the full photometry stay with aperpy.

Products, for G at <name>.fits: <name>.fits, _template.fits, _flags.fits, _meta.json (onecat.io), <name>_segmap.fits
(labels 1..n = catalog rows), <name>_objects.fits (SEP's object table, unchanged: what aperpy reads instead of running
SEP), <name>_cat.fits (the catalog) and <name>_purity.ecsv (data and negated counts per det_snr bin).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table, hstack

from onecat.bands import Bands
from onecat.catalog import detection_columns
from onecat.config import DetectConfig, SegmentConfig
from onecat.detimage import DetectionImage
from onecat.io import sibling, write_detection
from onecat.noise import NoiseFactors, rescaled_rms
from onecat.purity import negated_snr, purity_table, threshold_for_purity
from onecat.segment import segment
from onecat.significance import gaussianize
from onecat.templates import Template

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CatalogConfig:
    """Threshold and photometry of the simple catalog.

    Attributes:
        max_false: largest false fraction (negated / data detections) allowed in the faintest factor of two in det_snr.
        scan_sigma: threshold on G of the scan from which the purity threshold is chosen (below the expected result).
        aper_diam_pix: diameter (px) of the one circular aperture (8 px: 0.32" at 0.04"/px).
    """

    max_false: float = 0.1
    scan_sigma: float = 3.0
    aper_diam_pix: float = 8.0


@dataclass
class CatalogRun:
    """The products of make_catalog."""

    det: DetectionImage
    segmap: np.ndarray
    catalog: Table
    purity: Table


def purity_threshold(bands: Bands, bank: list[Template], cfg: DetectConfig = DetectConfig(),
                     seg_cfg: SegmentConfig = SegmentConfig(),
                     cat_cfg: CatalogConfig = CatalogConfig(), kernels: list[np.ndarray] | None = None,
                     corr: np.ndarray | None = None) -> tuple[DetectionImage, float, Table]:
    """(scan image, threshold on G, purity table): the lowest threshold with at most max_false negated detections in the
    faintest factor of two (det_snr; exact filter: G), from detections at scan_sigma in the data and the negated data.
    kernels, corr: exact filter (DetectionImage.build)."""
    scan = DetectionImage.build(bands, bank, replace(cfg, thresh_sigma=cat_cfg.scan_sigma), kernels=kernels, corr=corr)
    if scan.filter == "exact":
        # the statistic of a weighted or Bayesian combination is not a function of det_snr alone: the purity bins and
        # the threshold are on G (det_peak), whose scale is unit normal on noise
        neg = DetectionImage.build(bands, bank, negate=True, like=scan)
        snr_data, snr_neg = (np.asarray(detection_columns(segment(img.g, scan.thresh_sigma, seg_cfg).segmap, img,
                                                          seg_cfg.minarea)["det_peak"]) for img in (scan, neg))
        t_g = threshold_for_purity(snr_data, snr_neg, scan.thresh_sigma, cat_cfg.max_false)
        t_snr = t_g
    else:
        snr_data, snr_neg = negated_snr(bands, scan, seg_cfg)
        t_snr = threshold_for_purity(snr_data, snr_neg, scan.thresh_flag, cat_cfg.max_false)
        t_g = float(gaussianize(np.array([t_snr]), scan.k_eff)[0])
    tab = purity_table(snr_data, snr_neg, t_snr)
    tab.meta.update(threshold_det_snr=t_snr, threshold_sigma=t_g, scan_sigma=cat_cfg.scan_sigma, max_false=cat_cfg.max_false)
    log.info("purity threshold: det_snr %.3f (G %.3f sigma) for at most %.0f%% false in the faintest x2",
             t_snr, t_g, 100 * cat_cfg.max_false)
    return scan, t_g, tab


def aperture_photometry(bands: Bands, noise: list[NoiseFactors], x: np.ndarray, y: np.ndarray, diam_pix: float) -> Table:
    """f_<band>, e_<band>: flux in one circular aperture (image units) and its error from the rescaled rms; NaN where the
    aperture center has no data. x, y zero-based."""
    import sep

    out = Table()
    x, y = np.asarray(x, float), np.asarray(y, float)
    for i, b in enumerate(bands.names):
        sci, wht = bands.read_band(i)
        rms = rescaled_rms(wht, noise[i])
        bad = ~np.isfinite(rms)
        f, e, _ = sep.sum_circle(np.ascontiguousarray(sci, np.float64), x, y, diam_pix / 2,
                                 err=np.ascontiguousarray(np.where(bad, 0.0, rms), np.float64), mask=bad, subpix=5)
        iy = np.clip(np.round(y).astype(int), 0, bad.shape[0] - 1)
        ix = np.clip(np.round(x).astype(int), 0, bad.shape[1] - 1)
        out[f"f_{b}"] = np.where(bad[iy, ix], np.nan, f)
        out[f"e_{b}"] = np.where(bad[iy, ix], np.nan, e)
    return out


def make_catalog(bands: Bands, bank: list[Template], cfg: DetectConfig = DetectConfig(),
                 seg_cfg: SegmentConfig = SegmentConfig(), cat_cfg: CatalogConfig = CatalogConfig(),
                 path: str | Path | None = None, header: fits.Header | None = None,
                 kernels: list[np.ndarray] | None = None, corr: np.ndarray | None = None) -> CatalogRun:
    """Detection image, purity threshold, SEP once, detection columns and aperture fluxes; written next to `path` (G)
    if given (header: e.g. the WCS). kernels, corr: exact filter (DetectionImage.build)."""
    scan, t_g, pur = purity_threshold(bands, bank, cfg, seg_cfg, cat_cfg, kernels, corr)
    det = DetectionImage.build(bands, bank, like=replace(scan, thresh_sigma=t_g))
    seg = segment(det.g, det.thresh_sigma, seg_cfg)
    o = seg.objects
    cat = Table({"id": np.arange(1, len(o) + 1, dtype=np.int32), "x": o["x"], "y": o["y"], "a": o["a"], "b": o["b"],
                 "theta": o["theta"], "npix": o["npix"]})
    if bands.wcs is not None and bands.wcs.has_celestial:
        cat["ra"], cat["dec"] = bands.wcs.celestial.all_pix2world(np.asarray(o["x"]), np.asarray(o["y"]), 0)
    cat = hstack([cat, detection_columns(seg.segmap, det, seg_cfg.minarea, cfg.use_snr),
                  aperture_photometry(bands, det.noise, o["x"], o["y"], cat_cfg.aper_diam_pix)], join_type="exact")
    cat.meta.update(THRESH=round(det.thresh_sigma, 4), SNRTHR=round(float(det.thresh_flag), 4), KEFF=round(det.k_eff, 4),
                    MAXFALSE=cat_cfg.max_false, APERDIAM=cat_cfg.aper_diam_pix,
                    NTEMPL=len(det.bank), TEMPLS=",".join(det.names))
    log.info("catalog: %d sources at %.3f sigma on G (det_snr %.3f); faint false fraction at the scan %.3f",
             len(cat), det.thresh_sigma, det.thresh_flag, pur.meta["faint_false_fraction"])
    if path is not None:
        write_detection(det, path, header=header)
        fits.PrimaryHDU(seg.segmap, header).writeto(sibling(path, "_segmap.fits"), overwrite=True)
        seg.objects.write(sibling(path, "_objects.fits"), overwrite=True)
        cat.write(sibling(path, "_cat.fits"), overwrite=True)
        pur.write(sibling(path, "_purity.ecsv"), overwrite=True)
        log.info("wrote %s and its segmap, catalog and purity table", path)
    return CatalogRun(det=det, segmap=seg.segmap, catalog=cat, purity=pur)
