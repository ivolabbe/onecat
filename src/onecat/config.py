"""Settings of a detection run, as frozen dataclasses. Segmentation defaults: the MINERVA v1.4 release.

MINERVA v1.4 DETECTION_PARAMS (aperpy commit b1ee9dd, 2026-12-04): thresh 1.2 on the image filtered with a Gaussian
of FWHM 3.5 px, minarea 3, deblend_nthresh 64, deblend_cont 1e-5, clean False, clean_param 1.0. onecat's Gaussian
kernel is wider (FWHM 4 px, from 2026-12-13): the closest Gaussian of a NIRCam SW PSF convolved with an exponential
source of r_e = 0.07" (docs/method.md, "Kernels").
"""
from __future__ import annotations

from dataclasses import dataclass

NOISE = ("overlap_regions", "classes", "weight", "aperpy")      # DetectConfig.noise


@dataclass(frozen=True)
class DetectConfig:
    """How the detection image is built.

    Attributes:
        kernel_fwhm: FWHM (px) of the Gaussian kernel (exact filter: of every band, unless kernels are passed;
            stack filter: of every template). The MINERVA release filters with 3.5 px.
        thresh_sigma: catalog threshold on the significance image G, in units of its noise. 4.0 is close to the
            MINERVA release threshold (SEP thresh 1.2 on a native band filtered with the 3.5 px kernel: 4.04 on UDS);
            set it from the purity of the data (onecat.purity).
        strip_rows: rows per strip when building the image (memory; does not change the result).
        grid_pixels: approximate number of pixels of the global grid on which sigma_k and K_eff are measured.
        use_snr: det_snr at or above which a source gets use_det = True.
        min_coverage: a template is kept only if its main band covers at least this fraction of the footprint (0.1:
            keeps the UDS medium bands F335M and F480M, 16% of the field)
            (templates.covered_bank); patchy bands still count in every other template.
        filter: "exact" (default): every native band correlated with its own kernel and weighted by its inverse
            variance, then combined per template (onecat.matched; Lang & Hogg 2026); bands keep their own PSF.
            "stack": the bands PSF-matched to one PSF, each template's per-pixel S/N stack smoothed with the one
            Gaussian (the default until 2026-12-13).
        combine: exact filter only: "union" (maximum S/N over the templates), "weighted" (union with a threshold per
            template from its prior weight) or "bayes" (marginal likelihood ratio over the templates and an
            exponential flux prior).
        null: "mc" (default): G from the distribution of the statistic on Gaussian noise (onecat.matched.null_table;
            exact filter only). "keff": G = Phi^-1(Phi(S_max)^K_eff) (union only; the stack filter's).
        noise: exact filter: how the weight-map rms 1 / sqrt(wht) of every band is rescaled to its measured noise.
            "overlap_regions" (default): one factor per overlap region (the band's region map, Bands.regions: sets of
            exposures; a band without a map is one region): spatial, every set of exposures its own factor.
            "classes": one factor per depth class, noise_classes multi-Otsu classes of the weight (noise.weight_classes;
            wht tracks the exposure time); every pixel of a class shares the factor, wherever it lies. Both measure
            the factor of a region or class as the lower-half width of the band's S/N on blank sky, at the scale of
            noise_scale, with no absolute scale of the weights (detimage.measure_region_noise). "weight":
            1 / sqrt(wht) as it is. "aperpy": aperpy's current renormalization, tracked upstream (onecat.aperpy_sync;
            at ff13c26: noise_classes weight classes, Gaussian fit to the negative half of the pixel histogram, pixel
            scale; noise.aperpy_factors). The stack filter always takes the weight-map rms. Remove bad native pixels
            from the bands first (Bands.remove_bad_pixels).
        noise_scale: "kernel" (default): overlap_regions and the classes measure their factors on the matched-filter
            S/N of the band's detection kernel, which includes the pixel correlations at that kernel (drizzle, PSF).
            "pixel": on the S/N of single pixels (no correlations; for comparison: at the 4 px kernel the noise of UDS
            LW is 1.8 x and of F250M 2.1 x what the pixel scale gives).
        noise_classes: classes of "classes" and "aperpy" (aperpy's driver default: 2).
        region_min_pixels: overlap_regions and the classes: blank pixels a region or class needs for its own
            factor and sky (fewer: those of its nearest measured region). 40000 keeps the sampling error of a factor
            near 2.5%.
        subtract_sky: overlap_regions and the classes: subtract the sky of every region or class (RegionNoise.sky:
            the median of its blank sky at the scale of noise_scale) in every detection build from these noise
            factors, so that a sky shared by the bands does not add up in G (10 bands with +0.03 sigma each: +0.1
            sigma). Detection only; the photometry takes the science pixels as they are.
        flux_snr: bayes: scale of the exponential flux prior, in units of each template's median flux error.
        null_draws: noise draws per sample pixel for the "mc" null (4000 sample pixels at most).
    """

    kernel_fwhm: float = 4.0
    thresh_sigma: float = 4.0
    strip_rows: int = 1024
    grid_pixels: float = 1e6
    use_snr: float = 5.0
    min_coverage: float = 0.1
    filter: str = "exact"
    combine: str = "union"
    null: str = "mc"
    flux_snr: float = 1.0
    null_draws: int = 500
    noise: str = "overlap_regions"
    noise_scale: str = "kernel"
    noise_classes: int = 2
    region_min_pixels: int = 40000
    subtract_sky: bool = True

    def __post_init__(self) -> None:
        renamed = {"regions": "overlap_regions", "weight_classes": "classes"}
        if self.noise in renamed:
            raise ValueError(f'DetectConfig.noise "{self.noise}" is now {renamed[self.noise]}')
        if self.noise not in NOISE:
            raise ValueError(f"DetectConfig.noise must be one of {NOISE}, not {self.noise!r}")
        if self.noise_scale not in ("kernel", "pixel"):
            raise ValueError(f'DetectConfig.noise_scale must be "kernel" or "pixel", not {self.noise_scale!r}')


STACK = DetectConfig(filter="stack", null="keff")              # the PSF-matched stack filter (default until 2026-12-13)


@dataclass(frozen=True)
class SegmentConfig:
    """SEP settings of the catalog's segmentation (aperpy DETECTION_PARAMS without thresh and filter).

    Attributes:
        minarea: minimum number of connected pixels above the threshold (both backends).
        deblend_nthresh: number of deblending thresholds (SEP).
        deblend_cont: minimum contrast for deblending (SEP).
        clean: SEP cleaning (MINERVA: off).
        clean_param: SEP cleaning parameter.
        backend: "sep" (sep.extract with multi-threshold deblending, the release) or "saddle" (legacypipe saddle-point
            peaks, then a watershed of the pixels above the threshold; segment.saddle_peaks).
        saddle_min: saddle backend: a peak is a separate source only if the image drops by at least
            max(saddle_min, saddle_fraction * peak) between it and every brighter source (in sigma of G).
        saddle_fraction: saddle backend: the drop as a fraction of the peak height.
        thresh_seg: None (default): no growth to a fixed level. A threshold on G (sigma) below the detection
            threshold: the segmentation map grows down to it (segment.grow_segmentation, in pipeline.make_catalog).
            Needs ring_snr=None. Detection, deblending, the catalog's x, y, a, b, theta, npix, the det_* columns, the
            purity threshold and the injections stay at the detection threshold; the catalog adds npix_seg.
        ring_snr: 3.0 (default): the segmentation map grows ring by ring while each ring of G is significant at this
            level (segment.grow_rings; ring variance from G's noise autocorrelation, measured on its blank sky), the
            source's support. The written map is what aperpy masks neighbors with and mophongo cuts templates from;
            the catalog's positions and shapes (and so aperpy's Kron ellipses, from <name>_objects.fits) stay those
            of the detection segments, which give the best totals and centroids (validation/seg_thresh_kron.py,
            seg_uses.py). 3 sigma per ring keeps nearly all of the masking gain of 2 sigma and has the smallest
            template color bias. None: the detection segments.
        ring_npix: ring_snr: pixels per ring (default: twice G's noise correlation area).
        psf_level: ring_snr with a PSF profile given to make_catalog (support_profile): each segment first takes the
            pixels where its peak times the profile stays above this level of G (sigma), then the rings.
    """

    minarea: int = 3
    deblend_nthresh: int = 64
    deblend_cont: float = 1e-5
    clean: bool = False
    clean_param: float = 1.0
    backend: str = "sep"
    saddle_min: float = 2.0
    saddle_fraction: float = 0.1
    thresh_seg: float | None = None
    ring_snr: float | None = 3.0
    ring_npix: int | None = None
    psf_level: float = 1.0
