"""Settings of a detection run, as frozen dataclasses. Defaults: the MINERVA v1.4 release.

MINERVA v1.4 DETECTION_PARAMS (aperpy commit b1ee9dd, 2026-12-04): thresh 1.2 on the image filtered with a Gaussian
of FWHM 3.5 px, minarea 3, deblend_nthresh 64, deblend_cont 1e-5, clean False, clean_param 1.0.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DetectConfig:
    """How the detection image is built.

    Attributes:
        kernel_fwhm: FWHM (px) of the one Gaussian that smooths every template.
        thresh_sigma: catalog threshold on the significance image G, in units of its noise. 4.0 is close to the
            MINERVA release threshold (SEP thresh 1.2 on a native band filtered with the 3.5 px kernel: 4.04 on UDS);
            set it from the purity of the data (onecat.purity).
        n_regions: number of weight regions for the per-band noise factors.
        strip_rows: rows per strip when building the image (memory; does not change the result).
        grid_pixels: approximate number of pixels of the global grid on which sigma_k and K_eff are measured.
        use_snr: det_snr at or above which a source gets use_det = True.
        min_coverage: a template is kept only if its main band covers at least this fraction of the footprint (0.1:
            keeps the UDS medium bands F335M and F480M, 16% of the field)
            (templates.covered_bank); patchy bands still count in every other template.
    """

    kernel_fwhm: float = 3.5
    thresh_sigma: float = 4.0
    n_regions: int = 3
    strip_rows: int = 1024
    grid_pixels: float = 1e6
    use_snr: float = 5.0
    min_coverage: float = 0.1


@dataclass(frozen=True)
class SegmentConfig:
    """SEP settings of the catalog's segmentation (aperpy DETECTION_PARAMS without thresh and filter).

    Attributes:
        minarea: minimum number of connected pixels above the threshold.
        deblend_nthresh: number of deblending thresholds.
        deblend_cont: minimum contrast for deblending.
        clean: SEP cleaning (MINERVA: off).
        clean_param: SEP cleaning parameter.
    """

    minarea: int = 3
    deblend_nthresh: int = 64
    deblend_cont: float = 1e-5
    clean: bool = False
    clean_param: float = 1.0
