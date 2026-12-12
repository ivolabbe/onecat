"""Saddle-point peaks (legacypipe) and the saddle segmentation backend; the SEP backend is unchanged."""
import numpy as np
import pytest
import sep
from scipy.ndimage import gaussian_filter, maximum_filter

from onecat import SegmentConfig, segment
from onecat.segment import saddle_peaks


def blobs(shape, sources, sigma=2.0):
    """Sum of circular Gaussians (x, y, peak height) on a zero background."""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    img = np.zeros(shape)
    for x, y, amp in sources:
        img += amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
    return img


def test_deep_saddle_gives_two_peaks_and_shallow_saddle_one():
    deep = blobs((64, 96), [(40, 32, 20.0), (47, 32, 20.0)])      # dip to ~9: deeper than max(2, 0.1 * 20)
    assert deep[32, 43] > 4.0                                     # one component above the threshold
    peaks = saddle_peaks(deep, 4.0)
    assert len(peaks) == 2
    assert sorted(peaks[:, 1].tolist()) == [40, 47]

    shallow = blobs((64, 96), [(40, 32, 20.0), (44.5, 32, 20.0)])  # two local maxima, dip < 1
    assert np.count_nonzero((shallow >= maximum_filter(shallow, size=3)) & (shallow > 4.0)) == 2
    assert len(saddle_peaks(shallow, 4.0)) == 1


def test_no_peaks_in_noise_above_a_high_threshold():
    g = gaussian_filter(np.random.default_rng(3).normal(size=(200, 200)), 1.5)
    g /= g.std()
    assert saddle_peaks(g, 8.0).shape == (0, 2)


def test_saddle_backend_labels_and_centroids():
    truth = [(20.3, 18.7, 30.0), (60.6, 22.2, 15.0), (35.4, 55.9, 8.0), (80.0, 60.5, 50.0)]
    img = blobs((80, 100), truth) + np.random.default_rng(4).normal(0, 0.05, (80, 100))
    img[0, :5] = np.nan
    seg = segment(img, 1.0, SegmentConfig(backend="saddle"))
    assert len(seg) == len(truth)
    assert seg.segmap.max() == len(seg) and seg.segmap.dtype == np.int32
    for i, row in enumerate(seg.objects):
        assert seg.segmap[row["ypeak"], row["xpeak"]] == i + 1
        assert np.count_nonzero(seg.segmap == i + 1) == row["npix"]
    assert np.all(np.diff(seg.objects["peak"]) <= 0)                # brightest first
    for x, y, _ in truth:
        d = np.hypot(seg.objects["x"] - x, seg.objects["y"] - y)
        assert d.min() < 0.5
    # circular Gaussian: a = b, close to sigma for a segment much larger than sigma
    bright = seg.objects[0]
    assert bright["a"] == pytest.approx(bright["b"], rel=0.05)
    assert 1.5 < bright["a"] < 2.1


def test_saddle_backend_minarea_and_empty():
    img = blobs((40, 40), [(20, 20, 3.0)], sigma=0.5)              # one pixel above 1.0
    assert len(segment(img, 1.0, SegmentConfig(backend="saddle", minarea=3))) == 0
    assert len(segment(img, 1.0, SegmentConfig(backend="saddle", minarea=1))) == 1
    empty = segment(np.zeros((30, 30)), 1.0, SegmentConfig(backend="saddle"))
    assert len(empty) == 0 and empty.segmap.max() == 0
    assert {"x", "y", "a", "b", "theta", "npix", "peak", "xpeak", "ypeak"} <= set(empty.objects.colnames)


def test_unknown_backend_raises():
    with pytest.raises(ValueError):
        segment(np.zeros((10, 10)), 1.0, SegmentConfig(backend="nope"))


def test_sep_backend_is_the_plain_sep_call():
    g = gaussian_filter(np.random.default_rng(5).normal(size=(200, 200)), 1.5)
    g = (g / g.std()).astype(np.float32)
    g[:3, :3] = np.nan
    cfg = SegmentConfig()
    seg = segment(g, 3.0)
    bad = ~np.isfinite(g)
    objects, segmap = sep.extract(np.where(bad, 0.0, g).astype(np.float32), 3.0, err=None, mask=bad,
                                  minarea=cfg.minarea, filter_kernel=None, deblend_nthresh=cfg.deblend_nthresh,
                                  deblend_cont=cfg.deblend_cont, clean=cfg.clean, clean_param=cfg.clean_param,
                                  segmentation_map=True)
    assert len(seg) == len(objects) > 5
    assert np.array_equal(seg.segmap, segmap)
    assert np.array_equal(seg.objects["x"], objects["x"])
    assert np.array_equal(segment(g, 3.0, SegmentConfig(backend="sep")).segmap, seg.segmap)
