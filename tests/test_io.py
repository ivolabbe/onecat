"""write_detection / read_detection round trip."""
import numpy as np
import pytest

from onecat import STACK, DetectConfig, DetectionImage, default_bank, read_detection, write_detection

from conftest import BANDS, mock_bands


@pytest.mark.parametrize("cfg", [DetectConfig(), DetectConfig(combine="bayes"), STACK], ids=["exact", "bayes", "stack"])
def test_round_trip(tmp_path, cfg):
    bands, _ = mock_bands(np.random.default_rng(10), (80, 90), sources=[(40, 40, [20.0] * len(BANDS))])
    det = DetectionImage.build(bands, default_bank(BANDS), cfg)
    path = tmp_path / "det.fits"
    write_detection(det, path)
    back = read_detection(path)
    assert np.array_equal(back.g, det.g) and np.array_equal(back.kmax, det.kmax) and np.array_equal(back.bits, det.bits)
    assert back.names == det.names and back.bands == det.bands and np.allclose(back.sigmas, det.sigmas)
    assert np.array_equal(back.k_eff, det.k_eff, equal_nan=True) and back.thresh_flag == det.thresh_flag
    assert back.filter == det.filter and back.combine == det.combine
    if det.filter == "exact":
        assert np.allclose(back.kappa, det.kappa) and np.allclose(back.null_union.stat, det.null_union.stat)
    assert all(np.allclose(a.factors, b.factors) for a, b in zip(back.noise, det.noise))
    again = DetectionImage.build(bands, back.bank, like=back)
    assert np.array_equal(again.g, det.g)
