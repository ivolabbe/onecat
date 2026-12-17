"""One detection run end to end: the detection image, its threshold from the negated data, SEP once, and a simple
catalog (detection columns and one circular aperture per band), written next to G.

    1. G at a low scan threshold (DetectConfig, scan_sigma).
    2. The negated bands through the same detection: the catalog threshold is the det_snr above which p_astro, one
       minus the negated over the data detections in a slice around the threshold, stays at or above 0.8
       (CatalogConfig.rule "pastro", onecat.purity.threshold_for_pastro; rule "faint_fraction": the lowest det_snr with
       at most max_false negated over data detections in the faintest factor of two).
    3. G with that threshold (same noise factors, sigma_k and K_eff; the flag map follows the new single-template
       threshold), SEP once with the release settings (SegmentConfig), detection columns (onecat.catalog).
    4. One circular aperture per band on the bands as given (PSF-matched for colors), errors from the rescaled rms
       (pixel correlations ignored). Totals and the full photometry stay with aperpy.

Products, for G at <name>.fits: <name>.fits, _template.fits, _flags.fits, _meta.json (onecat.io), <name>_segmap.fits
(labels 1..n = catalog rows; grown by rings at 3 sigma per ring by default, SegmentConfig.ring_snr), <name>_objects.fits
(SEP's object table of the detection segments, plus npix_seg and n_rings of the grown map: what aperpy reads instead of
running SEP), <name>_cat.fits (the catalog) and <name>_purity.ecsv (data and negated counts per det_snr bin).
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
from onecat.logs import step
from onecat.noise import NoiseFactors, rescaled_rms
from onecat.parallel import describe, n_band_threads, thread_map
from onecat.purity import negated_snr, purity_table, threshold_for_pastro, threshold_for_purity
from onecat.segment import grow_rings, grow_segmentation, segment
from onecat.significance import gaussianize
from onecat.templates import Template

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CatalogConfig:
    """Threshold and photometry of the simple catalog.

    Attributes:
        rule: "pastro" (default): the faintest catalog entries are real with probability p_astro; "faint_fraction":
            at most max_false negated over data detections in the faintest factor of two.
        p_astro: target of the "pastro" rule (purity.threshold_for_pastro).
        max_false: largest false fraction (negated / data detections) allowed in the faintest factor of two in det_snr
            ("faint_fraction" rule).
        scan_sigma: threshold on G of the scan from which the purity threshold is chosen (below the expected result).
        aper_diam_pix: diameter (px) of the one circular aperture (8 px: 0.32" at 0.04"/px).
        noise_qa: the noise QA written next to G (onecat.noiseqa.detection_qa): "off" (default: run it afterwards on
            its own, onecat noise-qa), "sample" (two 4096 px windows with the most overlap regions; an image no larger
            than that: all of it) or "full".
        debug_products: also write the intermediate images (onecat.debug: G of the negated data, G's blank-sky mask, per
            band the matched-filter S/N after the noise model, the noise factor and the sky) into <G>_debug/.
    """

    rule: str = "pastro"
    p_astro: float = 0.8
    max_false: float = 0.1
    scan_sigma: float = 3.0
    aper_diam_pix: float = 8.0
    noise_qa: str = "off"
    debug_products: bool = False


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
        with step(log, "SEP on the data and the negated data, purity"):
            snr_data, snr_neg = (np.asarray(detection_columns(segment(img.g, scan.thresh_sigma, seg_cfg).segmap, img,
                                                              seg_cfg.minarea)["det_peak"]) for img in (scan, neg))
        t_g = _threshold(snr_data, snr_neg, scan.thresh_sigma, cat_cfg)
        t_snr = t_g
    else:
        snr_data, snr_neg = negated_snr(bands, scan, seg_cfg)
        t_snr = _threshold(snr_data, snr_neg, scan.thresh_flag, cat_cfg)
        t_g = float(gaussianize(np.array([t_snr]), scan.k_eff)[0])
    tab = purity_table(snr_data, snr_neg, t_snr)
    tab.meta.update(threshold_det_snr=t_snr, threshold_sigma=t_g, scan_sigma=cat_cfg.scan_sigma, rule=cat_cfg.rule,
                    p_astro=cat_cfg.p_astro, max_false=cat_cfg.max_false)
    log.info("purity threshold (%s): det_snr %.3f (G %.3f sigma)", cat_cfg.rule, t_snr, t_g)
    return scan, t_g, tab


def _threshold(score_data: np.ndarray, score_neg: np.ndarray, scan: float, cat_cfg: CatalogConfig) -> float:
    """The catalog threshold on the detections' score (det_snr, or G for the exact filter) by the rule of cat_cfg;
    scan: the scan threshold in the same units."""
    if cat_cfg.rule == "pastro":
        return threshold_for_pastro(score_data, score_neg, cat_cfg.p_astro, scan)
    if cat_cfg.rule == "faint_fraction":
        return threshold_for_purity(score_data, score_neg, scan, cat_cfg.max_false)
    raise ValueError(f"CatalogConfig.rule must be 'pastro' or 'faint_fraction', not {cat_cfg.rule!r}")


def aperture_photometry(bands: Bands, noise: list[NoiseFactors], x: np.ndarray, y: np.ndarray, diam_pix: float) -> Table:
    """f_<band>, e_<band>: flux in one circular aperture (image units) and its error from the rescaled rms; NaN where the
    aperture center has no data. x, y zero-based."""
    import sep

    out = Table()
    x, y = np.asarray(x, float), np.asarray(y, float)

    def band_fluxes(i: int) -> tuple[np.ndarray, np.ndarray]:
        sci, wht = bands.read_band(i)                                   # the sky subtraction is for detection only
        rms = rescaled_rms(wht, noise[i], bands.region_window(i))      # bad pixels (Bands.bad): inf, masked
        bad = ~np.isfinite(rms)
        f, e, _ = sep.sum_circle(np.ascontiguousarray(sci, np.float32), x, y, diam_pix / 2,     # sums in float64
                                 err=np.ascontiguousarray(np.where(bad, 0.0, rms), np.float32), mask=bad, subpix=5)
        iy = np.clip(np.round(y).astype(int), 0, bad.shape[0] - 1)
        ix = np.clip(np.round(x).astype(int), 0, bad.shape[1] - 1)
        return np.where(bad[iy, ix], np.nan, f), np.where(bad[iy, ix], np.nan, e)

    for b, (f, e) in zip(bands.names, thread_map(band_fluxes, range(len(bands.names)), n_band_threads(bands.npix)), strict=True):
        out[f"f_{b}"], out[f"e_{b}"] = f, e
    return out


def g_autocorrelation(g: np.ndarray, r: int = 12) -> np.ndarray:
    """Noise autocorrelation of G at lags up to r px, on its blank sky (noise.blank_sky over the finite pixels):
    the variance of a ring's sum in segment.grow_rings."""
    from onecat.noise import blank_sky, pixel_autocorrelation

    bs = blank_sky(g, np.isfinite(g))
    return pixel_autocorrelation(np.where(np.isfinite(g), g, 0.0), bs.mask, r=r)


def make_catalog(bands: Bands, bank: list[Template], cfg: DetectConfig = DetectConfig(),
                 seg_cfg: SegmentConfig = SegmentConfig(), cat_cfg: CatalogConfig = CatalogConfig(),
                 path: str | Path | None = None, header: fits.Header | None = None,
                 kernels: list[np.ndarray] | None = None, corr: np.ndarray | None = None,
                 support_profile: np.ndarray | None = None) -> CatalogRun:
    """Detection image, purity threshold, SEP once, detection columns and aperture fluxes; written next to `path` (G)
    if given (header: e.g. the WCS), with the noise QA in <name>_noise_qa/ (onecat.noiseqa). kernels, corr: exact
    filter (DetectionImage.build). support_profile: with seg_cfg.ring_snr, the PSF convolved with the detection kernel
    on G's grid (odd square, peak 1), for the PSF support of each peak (segment.grow_rings)."""
    if seg_cfg.thresh_seg is not None and seg_cfg.ring_snr is not None:
        raise ValueError("SegmentConfig: thresh_seg and ring_snr are two ways to grow the segments; set one "
                         "(ring_snr=None for thresh_seg)")
    log.info("compute: %s", describe(bands.npix, len(bands.names)))
    scan, t_g, pur = purity_threshold(bands, bank, cfg, seg_cfg, cat_cfg, kernels, corr)
    like = replace(scan, thresh_sigma=t_g, g=None, kmax=None, smax=None, bits=None)   # its meta: frees the scan's
    del scan                                                                           # images before the build
    det = DetectionImage.build(bands, bank, like=like)
    with step(log, "SEP at the threshold"):
        det_seg = segment(det.g, det.thresh_sigma, seg_cfg)
    seg = det_seg
    if seg_cfg.thresh_seg is not None:
        # the segmentation map grows down to thresh_seg; detection, the shapes and the det_* columns stay on det_seg
        with step(log, f"segments grown to {seg_cfg.thresh_seg:g} sigma on G"):
            seg = grow_segmentation(det.g, det_seg, seg_cfg.thresh_seg, det.thresh_sigma, det.smax)
        log.info("segments grown to %g sigma: %d -> %d pixels (x %.2f); median npix %.0f -> %.0f",
                 seg_cfg.thresh_seg, np.count_nonzero(det_seg.segmap), np.count_nonzero(seg.segmap),
                 np.count_nonzero(seg.segmap) / max(np.count_nonzero(det_seg.segmap), 1),
                 np.median(det_seg.objects["npix"]) if len(det_seg) else 0,
                 np.median(seg.objects["npix"]) if len(seg) else 0)
    if seg_cfg.ring_snr is not None:
        with step(log, f"segments grown by rings at {seg_cfg.ring_snr:g} sigma on G"):
            acf = g_autocorrelation(det.g)
            seg = grow_rings(det.g, det_seg, det.thresh_sigma, seg_cfg.ring_snr, acf, seg_cfg.ring_npix,
                             shape_image=det.smax, psf_profile=support_profile, psf_level=seg_cfg.psf_level)
        log.info("segments grown by rings (%g sigma%s; G's noise correlation area %.1f px): %d -> %d pixels (x %.2f); "
                 "median npix %.0f -> %.0f", seg_cfg.ring_snr,
                 "" if support_profile is None else f", PSF support to {seg_cfg.psf_level:g} sigma", acf.sum(),
                 np.count_nonzero(det_seg.segmap), np.count_nonzero(seg.segmap),
                 np.count_nonzero(seg.segmap) / max(np.count_nonzero(det_seg.segmap), 1),
                 np.median(det_seg.objects["npix"]) if len(det_seg) else 0,
                 np.median(seg.objects["npix"]) if len(seg) else 0)
    # positions and shapes from the detection segments (best totals and centroids, validation/seg_thresh_kron.py);
    # the grown map only adds pixels for masks and template footprints
    o = det_seg.objects.copy()
    if seg is not det_seg:
        o["npix_seg"] = seg.objects["npix"]
        if "n_rings" in seg.objects.colnames:
            o["n_rings"] = seg.objects["n_rings"]
    cat = Table({"id": np.arange(1, len(o) + 1, dtype=np.int32), "x": o["x"], "y": o["y"], "a": o["a"], "b": o["b"],
                 "theta": o["theta"], "npix": o["npix"]})
    if "npix_seg" in o.colnames:
        cat["npix_seg"] = o["npix_seg"]
    if bands.wcs is not None and bands.wcs.has_celestial:
        cat["ra"], cat["dec"] = bands.wcs.celestial.all_pix2world(np.asarray(o["x"]), np.asarray(o["y"]), 0)
    with step(log, "detection columns and aperture photometry"):
        cat = hstack([cat, detection_columns(det_seg.segmap, det, seg_cfg.minarea, cfg.use_snr),
                      aperture_photometry(bands, det.noise, o["x"], o["y"], cat_cfg.aper_diam_pix)], join_type="exact")
    cat.meta.update(THRESH=round(det.thresh_sigma, 4), SNRTHR=round(float(det.thresh_flag), 4), FILTER=det.filter,
                    COMBINE=det.combine, THRRULE=cat_cfg.rule, PASTRO=cat_cfg.p_astro, MAXFALSE=cat_cfg.max_false, APERDIAM=cat_cfg.aper_diam_pix,
                    NTEMPL=len(det.bank), TEMPLS=",".join(det.names))
    if seg_cfg.thresh_seg is not None:
        cat.meta["THRSEG"] = round(float(seg_cfg.thresh_seg), 4)   # segments grown to this G; det_* on the detection ones
    if seg_cfg.ring_snr is not None:
        cat.meta["RINGSNR"] = round(float(seg_cfg.ring_snr), 4)    # segments grown by rings at this significance
        if support_profile is not None:
            cat.meta["PSFLEVEL"] = round(float(seg_cfg.psf_level), 4)
    if np.isfinite(det.k_eff):                                   # the "mc" null of the exact filter has no K_eff
        cat.meta["KEFF"] = round(det.k_eff, 4)
    log.info("catalog: %d sources at %.3f sigma on G (det_snr %.3f); faint false fraction at the threshold %.3f",
             len(cat), det.thresh_sigma, det.thresh_flag, pur.meta["faint_false_fraction"])
    if path is not None:
        write_detection(det, path, header=header)
        fits.PrimaryHDU(seg.segmap, header).writeto(sibling(path, "_segmap.fits"), overwrite=True)
        o.write(sibling(path, "_objects.fits"), overwrite=True)
        cat.write(sibling(path, "_cat.fits"), overwrite=True)
        pur.write(sibling(path, "_purity.ecsv"), overwrite=True)
        log.info("wrote %s and its segmap, catalog and purity table", path)
        from onecat.noiseqa import detection_qa

        if cat_cfg.debug_products:
            from onecat.debug import write_debug_products

            with step(log, "debug products"):
                write_debug_products(bands, det, sibling(path, "_debug"), header)
        with step(log, f"noise QA ({cat_cfg.noise_qa})"):
            detection_qa(bands, det, sibling(path, "_noise_qa"), mode=cat_cfg.noise_qa)
    return CatalogRun(det=det, segmap=seg.segmap, catalog=cat, purity=pur)
