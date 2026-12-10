"""write_detection / read_detection round trip."""
import numpy as np

from onecat import DetectionImage, default_bank, read_detection, write_detection

from conftest import BANDS, mock_bands


def test_round_trip(tmp_path):
    bands, _ = mock_bands(np.random.default_rng(10), (80, 90), sources=[(40, 40, [20.0] * len(BANDS))])
    det = DetectionImage.build(bands, default_bank(BANDS))
    path = tmp_path / "det.fits"
    write_detection(det, path)
    back = read_detection(path)
    assert np.array_equal(back.g, det.g) and np.array_equal(back.kmax, det.kmax) and np.array_equal(back.bits, det.bits)
    assert back.names == det.names and back.bands == det.bands and np.allclose(back.sigmas, det.sigmas)
    assert back.k_eff == det.k_eff and back.thresh_flag == det.thresh_flag
    assert all(np.allclose(a.factors, b.factors) for a, b in zip(back.noise, det.noise))
    again = DetectionImage.build(bands, back.bank, like=back)
    assert np.array_equal(again.g, det.g)
