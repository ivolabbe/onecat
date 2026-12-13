"""V3: strips give the same image as one block; V5: sources pick their own templates; builds that reuse the meta."""
from dataclasses import replace

import numpy as np
import pytest

from onecat import STACK, DetectConfig, DetectionImage, default_bank, snr_from_significance
from onecat.templates import SHAPE_TEMPLATES

from conftest import BANDS, mock_bands


@pytest.mark.parametrize("cfg", [DetectConfig(), STACK], ids=["exact", "stack"])
def test_strips_give_the_same_image_as_one_block(cfg):
    rng = np.random.default_rng(4)
    bands, _ = mock_bands(rng, (260, 200), sources=[(50.3, 60.1, [30.0] * len(BANDS)), (120, 129, [0] * 7 + [40, 0, 0, 0])])
    bank = default_bank(BANDS)
    one = DetectionImage.build(bands, bank, replace(cfg, strip_rows=10_000))
    many = DetectionImage.build(bands, bank, replace(cfg, strip_rows=37))
    assert np.array_equal(one.sigmas, many.sigmas) and one.thresh_flag == many.thresh_flag
    assert np.array_equal(one.kmax, many.kmax) and np.array_equal(one.bits, many.bits)
    if cfg.filter == "stack":
        assert one.k_eff == many.k_eff and np.array_equal(one.g, many.g)
    else:
        assert all(np.array_equal(a.factors, b.factors) for a, b in zip(one.noise, many.noise, strict=True))
        assert np.allclose(one.g, many.g, rtol=1e-5, atol=1e-5)


def winning_snr(det, bands, x, y):
    """S/N of every template at (x, y), sorted (template name, S_k)."""
    vals = [(t.name, float(det.template_image(bands, t.name)[y, x])) for t in det.bank]
    return sorted(vals, key=lambda v: -v[1])


@pytest.mark.parametrize("kind", ["line_f335m", "lrd_z6"])
def test_a_source_picks_its_own_template(kind):
    rng = np.random.default_rng(5)
    bank = default_bank(BANDS)
    if kind == "lrd_z6":
        sed = np.array([SHAPE_TEMPLATES["lrd_z6"][b] for b in BANDS]) * 60.0
    else:
        sed = next(t.weights for t in bank if t.name == kind)
        sed = sed / sed.max() * 40.0
    bands, _ = mock_bands(rng, (120, 120), sources=[(60, 60, sed)])
    det = DetectionImage.build(bands, bank)
    ranked = winning_snr(det, bands, 60, 60)
    assert ranked[0][0] == kind
    assert ranked[0][1] > 1.1 * ranked[1][1]
    assert det.names[det.kmax[60, 60]] == kind


def test_template_images_reproduce_the_maximum():
    rng = np.random.default_rng(6)
    bands, _ = mock_bands(rng, (100, 100), sources=[(50, 50, [20.0] * len(BANDS))])
    det = DetectionImage.build(bands, default_bank(BANDS), STACK)
    smax = np.max([det.template_image(bands, n) for n in det.names], axis=0)
    assert np.allclose(snr_from_significance(det.g, det.k_eff), smax, rtol=1e-4, atol=1e-3)
    det = DetectionImage.build(bands, default_bank(BANDS))                  # exact filter: S_max is kept as it is
    smax = np.max([det.template_image(bands, n) for n in det.names], axis=0)
    assert np.allclose(det.smax, smax, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("cfg", [DetectConfig(), STACK], ids=["exact", "stack"])
def test_negated_build_reuses_the_data_meta(cfg):
    rng = np.random.default_rng(7)
    bands, _ = mock_bands(rng, (100, 100), sources=[(50, 50, [30.0] * len(BANDS))])
    bank = default_bank(BANDS)
    det = DetectionImage.build(bands, bank, cfg)
    with pytest.raises(ValueError, match="like="):
        DetectionImage.build(bands, bank, cfg, negate=True)
    neg = DetectionImage.build(bands, bank, negate=True, like=det)
    assert np.array_equal(neg.sigmas, det.sigmas) and neg.thresh_flag == det.thresh_flag and neg.noise is det.noise
    assert neg.filter == det.filter and neg.null is det.null
    assert neg.g[50, 50] < 0 < det.g[50, 50]


def test_flag_bits_sit_at_the_union_threshold_under_every_combination():
    """Bit k where S_k >= the union's threshold on the S/N: the same flag map whichever combination detects."""
    rng = np.random.default_rng(8)
    bands, _ = mock_bands(rng, (160, 160), sources=[(50, 50, [12.0] * len(BANDS)), (110, 100, [0] * 7 + [60, 0, 0, 0])])
    bank = default_bank(BANDS)
    dets = {c: DetectionImage.build(bands, bank, DetectConfig(combine=c)) for c in ("union", "weighted", "bayes")}
    u = dets["union"]
    assert u.null_union is u.null and u.thresh_flag == pytest.approx(u.null.from_sigma(u.thresh_sigma))
    assert u.bits[50, 50] != 0 and u.bits[100, 110] != 0
    for c in ("weighted", "bayes"):
        d = dets[c]
        assert d.thresh_flag == pytest.approx(u.thresh_flag, rel=1e-6)
        assert np.array_equal(d.bits, u.bits)
        assert not np.allclose(d.g, u.g)                                   # the detection statistic differs
