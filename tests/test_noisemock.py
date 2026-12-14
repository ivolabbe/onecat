import numpy as np

from onecat.noise import lower_half_sigma
from onecat.noisemock import make_noise_mock


def width(v: np.ndarray) -> float:
    return lower_half_sigma(v)[1]


def test_layers_float32_and_reproducible():
    a = make_noise_mock(n=256, seed=3)
    b = make_noise_mock(n=256, seed=3)
    for layer in ("noise", "sources", "bad"):
        assert getattr(a, layer).dtype == np.float32
        assert np.array_equal(getattr(a, layer), getattr(b, layer))
    assert not np.array_equal(a.noise, make_noise_mock(n=256, seed=4).noise)


def test_truth_and_kappa():
    m = make_noise_mock(n=1024, source_density=0.0, bad_fraction=0.0)
    z = m.smoothed(m.native())
    assert abs(width(z[m.inner]) - 1.0) < 0.01
    assert abs(np.median(z[m.inner])) < 0.02
    # pixel noise 0.55 x the large-scale noise and kappa 1.8, as on UDS F356W and F444W
    assert 1.7 < m.kappa < 1.9


def test_bad_pixels_and_sources():
    m = make_noise_mock(n=1024, bad_fraction=0.003)
    assert np.mean(m.bad < 0) == np.round(0.003 * 1024**2) / 1024**2
    assert m.bad.min() >= -100.0 and m.bad[m.bad < 0].max() <= -5.0
    cover = np.mean(m.smoothed(m.sources)[m.inner] > 1.0)
    assert 0.05 < cover < 0.20  # 11% at the default density, as the 10-15% masked on the UDS 2k section


def test_sources_and_bad_pixels_bias_a_plain_width():
    """Why the mock exists: faint sources widen the lower-half width, bad pixels widen it more once smoothed."""
    m = make_noise_mock(n=1024)
    clean = width(m.smoothed(m.native(sources=False, bad=False))[m.inner])
    with_sources = width(m.smoothed(m.native(bad=False))[m.inner])
    with_bad = width(m.smoothed(m.native(sources=False))[m.inner])
    assert with_sources > clean * 1.02
    assert with_bad > clean * 1.02
