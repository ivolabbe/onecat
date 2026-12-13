"""onecat: one catalog is all you need.

One detection image, one segmentation map, one catalog.
SED-matched multi-band detection (max-matched over a bank of SED templates), with the template bits needed to select
and simulate a sample on one template after the fact, and the purity measured on the negated data.
"""
from onecat.background import (
                           BackgroundFit,
                           RegionDesign,
                           exposure_design,
                           fit_background,
                           footprint_regions,
                           region_design,
                           subtract_background,
)
from onecat.bands import BAND_EDGES, Bands
from onecat.catalog import annulus_contrast, detection_columns, template_flags
from onecat.chimean import ChiMeanImage, chi2_significance, chi_mean, chi_moments, smoothed_snr
from onecat.config import DetectConfig, SegmentConfig
from onecat.detimage import DetectionImage, smoothed_max
from onecat.inject import (
                           InjectConfig,
                           PopulationMix,
                           block_ids,
                           completeness,
                           empty_positions,
                           induced_detections,
                           logistic_fit,
                           outskirt_fraction,
                           render_source,
                           render_unit_pair,
                           train_test_split,
                           uniform_positions,
)
from onecat.io import read_detection, write_detection
from onecat.matched import (
                           NullTable,
                           band_correlation,
                           band_maps,
                           gaussian_kernels,
                           null_table,
                           profile_kernels,
                           statistic,
                           template_snr,
)
from onecat.noise import NoiseFactors, noise_factors, rescaled_rms, white_noise
from onecat.pipeline import CatalogConfig, CatalogRun, aperture_photometry, make_catalog, purity_threshold
from onecat.purity import (
                           calibrate_threshold,
                           faint_false_fraction,
                           negated_snr,
                           pastro,
                           pastro_at,
                           purity_table,
                           threshold_for_count,
                           threshold_for_pastro,
                           threshold_for_purity,
)
from onecat.segment import Segmentation, saddle_peaks, segment
from onecat.select import template_selection
from onecat.significance import flag_threshold, gaussian_kernel, gaussianize, kernel_norm, smooth, snr_from_significance
from onecat.stack import flux_stack, matched_stack
from onecat.templates import (
                           SHAPE_TEMPLATES,
                           Template,
                           continuum_templates,
                           covered_bank,
                           default_bank,
                           identity_bank,
                           line_templates,
                           log_priors,
                           shape_templates,
                           with_priors,
)
from onecat.totals import nircam_1_5um_weights, total_image, write_total_image

__version__ = "0.1.0.dev0"

__all__ = [
                           "BAND_EDGES",
                           "SHAPE_TEMPLATES",
                           "BackgroundFit",
                           "Bands",
                           "CatalogConfig",
                           "CatalogRun",
                           "ChiMeanImage",
                           "DetectConfig",
                           "DetectionImage",
                           "InjectConfig",
                           "NoiseFactors",
                           "NullTable",
                           "PopulationMix",
                           "RegionDesign",
                           "SegmentConfig",
                           "Segmentation",
                           "Template",
                           "annulus_contrast",
                           "aperture_photometry",
                           "band_correlation",
                           "band_maps",
                           "block_ids",
                           "calibrate_threshold",
                           "chi2_significance",
                           "chi_mean",
                           "chi_moments",
                           "completeness",
                           "continuum_templates",
                           "covered_bank",
                           "default_bank",
                           "detection_columns",
                           "empty_positions",
                           "exposure_design",
                           "faint_false_fraction",
                           "fit_background",
                           "flag_threshold",
                           "flux_stack",
                           "footprint_regions",
                           "gaussian_kernel",
                           "gaussian_kernels",
                           "gaussianize",
                           "identity_bank",
                           "induced_detections",
                           "kernel_norm",
                           "line_templates",
                           "log_priors",
                           "logistic_fit",
                           "make_catalog",
                           "matched_stack",
                           "negated_snr",
                           "nircam_1_5um_weights",
                           "noise_factors",
                           "null_table",
                           "outskirt_fraction",
                           "pastro",
                           "pastro_at",
                           "profile_kernels",
                           "purity_table",
                           "purity_threshold",
                           "read_detection",
                           "region_design",
                           "render_source",
                           "render_unit_pair",
                           "rescaled_rms",
                           "saddle_peaks",
                           "segment",
                           "shape_templates",
                           "smooth",
                           "smoothed_max",
                           "smoothed_snr",
                           "snr_from_significance",
                           "statistic",
                           "subtract_background",
                           "template_flags",
                           "template_selection",
                           "template_snr",
                           "threshold_for_count",
                           "threshold_for_pastro",
                           "threshold_for_purity",
                           "total_image",
                           "train_test_split",
                           "uniform_positions",
                           "white_noise",
                           "with_priors",
                           "write_detection",
                           "write_total_image",
]
