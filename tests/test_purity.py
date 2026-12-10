"""V7: the negated-data purity; equal-purity calibration on white noise."""
import numpy as np
import pytest

from onecat import (
    DetectConfig,
    DetectionImage,
    calibrate_threshold,
    default_bank,
    faint_false_fraction,
    negated_snr,
    purity_table,
    threshold_for_purity,
)

from conftest import BANDS, mock_bands


def test_on_symmetric_noise_data_and_negated_detections_agree():
    rng = np.random.default_rng(11)
    bands, _ = mock_bands(rng, (500, 500))
    det = DetectionImage.build(bands, default_bank(BANDS), DetectConfig(thresh_sigma=3.2))
    data, neg = negated_snr(bands, det)
    assert len(data) > 20
    assert abs(len(data) - len(neg)) < 3 * np.sqrt(len(data) + len(neg))     # Poisson


def test_with_sources_the_false_fraction_falls_with_snr():
    rng = np.random.default_rng(12)
    xs = np.linspace(20, 480, 12)
    sources = [(x, y, [rng.uniform(5, 80)] * len(BANDS)) for x in xs for y in xs]
    bands, _ = mock_bands(rng, (500, 500), sources=sources)
    det = DetectionImage.build(bands, default_bank(BANDS), DetectConfig(thresh_sigma=3.2))
    data, neg = negated_snr(bands, det)
    tab = purity_table(data, neg, det.thresh_flag, area_arcmin2=(500 * 0.04 / 60) ** 2)
    assert tab["false_fraction"][0] > tab["false_fraction"][-1]
    assert tab.meta["faint_false_fraction"] == pytest.approx(faint_false_fraction(data, neg, det.thresh_flag))
    t = threshold_for_purity(data, neg, det.thresh_flag, max_false=0.1)
    assert t >= det.thresh_flag and faint_false_fraction(data, neg, t) <= 0.1


def test_calibrate_threshold_gives_the_target_count():
    from onecat import segment

    g = np.random.default_rng(13).normal(0, 1, (400, 400)).astype(np.float32)
    from scipy.ndimage import gaussian_filter
    g = gaussian_filter(g, 1.5)
    g /= g.std()
    t = calibrate_threshold(g, 10, 1.0, 8.0)
    assert abs(len(segment(g, t)) - 10) <= 1
