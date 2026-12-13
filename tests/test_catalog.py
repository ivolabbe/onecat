"""V4: detection columns from a SEP segmentation; det_flag agrees with the single-template test."""
import numpy as np

from onecat import DetectionImage, default_bank, detection_columns, segment, template_selection
from onecat.templates import SHAPE_TEMPLATES

from conftest import BANDS, mock_bands


def mixed_field(seed=8, n=48, shape=(400, 400)):
    """Sources on a grid: flat, an F090W dropout, lrd_z6 and a line in F335M, at S/N from faint to bright."""
    rng = np.random.default_rng(seed)
    bank = default_bank(BANDS)
    line = next(t.weights for t in bank if t.name == "line_f335m")
    seds = {"flat": np.ones(len(BANDS)), "line_f335m": line / line.max(),
            "dropout_f090w": np.array([SHAPE_TEMPLATES["dropout_f090w"][b] for b in BANDS]),
            "lrd_z6": np.array([SHAPE_TEMPLATES["lrd_z6"][b] for b in BANDS])}
    names = list(seds)
    sources, truth = [], []
    xs = np.linspace(30, shape[1] - 30, 8)
    ys = np.linspace(30, shape[0] - 30, n // 8)
    for i, (y, x) in enumerate((y, x) for y in ys for x in xs):
        kind = names[i % 4]
        amp = rng.uniform(4, 40)
        sources.append((x + rng.uniform(-0.5, 0.5), y + rng.uniform(-0.5, 0.5), amp * seds[kind]))
        truth.append(kind)
    bands, _ = mock_bands(rng, shape, sources=sources)
    return bands, bank, sources, truth


def test_detection_columns_match_the_segmentation_and_the_single_template_test():
    bands, bank, _, _ = mixed_field()
    det = DetectionImage.build(bands, bank)
    seg = segment(det.g, det.thresh_sigma)
    cols = detection_columns(seg.segmap, det, 3)
    assert len(cols) == len(seg) > 20
    assert np.allclose(cols["det_peak"], [det.g[seg.segmap == i + 1].max() for i in range(len(seg))])
    assert np.all(cols["det_snr"] >= det.thresh_flag - 1e-4)        # every source passes some template
    assert np.array_equal(cols["use_det"], cols["det_snr"] >= 5.0)
    agree, n = 0, 0
    for k, name in enumerate(det.names):
        s = det.template_image(bands, name)
        _, sel = template_selection(s, seg.objects["x"], seg.objects["y"], det.thresh_flag, 3)
        flag = (np.asarray(cols["det_flag"]) >> k) & 1 == 1
        agree += np.count_nonzero(flag == sel)
        n += len(sel)
    assert agree / n >= 0.98


def test_bright_sources_get_their_own_template_bit():
    bands, bank, sources, truth = mixed_field(seed=9)
    det = DetectionImage.build(bands, bank)
    seg = segment(det.g, det.thresh_sigma)
    cols = detection_columns(seg.segmap, det, 3)
    hit = 0
    for (x, y, sed), kind in zip(sources, truth):
        d = np.hypot(seg.objects["x"] - x, seg.objects["y"] - y)
        j = int(np.argmin(d))
        if d[j] < 2 and cols["det_snr"][j] > 10:
            hit += (int(cols["det_flag"][j]) >> det.names.index(kind)) & 1
            assert det.names[cols["det_template"][j]] in (kind, "flat") or kind == "flat"
    assert hit > 5
