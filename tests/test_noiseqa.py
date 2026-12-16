"""Noise validation of a detection build (onecat.noiseqa)."""
import json

import numpy as np
import pytest

from onecat import Bands, DetectConfig, DetectionImage, default_bank
from onecat.noiseqa import detection_qa, noise_qa

NAMES = ("f277w", "f356w", "f444w")


def qa_bands(n: int = 384, seed: int = 3) -> Bands:
    """Three regions: left top unit noise, right half 1.3 x noisier than its weight says with a sky of 0.2 (science
    units, 0.9 sigma at the 4 px kernel), left bottom half the weight."""
    rng = np.random.default_rng(seed)
    regions = np.zeros((n, n), np.int64)
    regions[:, n // 2:] = 1
    regions[n // 2:, :n // 2] = 2
    wht = np.where(regions == 2, 0.5, 1.0).astype(np.float32)
    sigma = np.where(regions == 1, 1.3, 1.0) / np.sqrt(wht)
    scis = {b: (rng.normal(size=(n, n)) * sigma + np.where(regions == 1, 0.2, 0.0)).astype(np.float32) for b in NAMES}
    return Bands.from_arrays(scis, whts={b: wht for b in NAMES}, regions={b: regions for b in NAMES})


def test_noise_qa_shows_what_the_model_corrects_per_region_and_weight():
    bands = qa_bands()
    det = DetectionImage.build(bands, default_bank(NAMES), DetectConfig(null_draws=100, region_min_pixels=5000))
    qa = noise_qa(bands, det.noise, det.kernels, det.g, tile=64, min_pixels=3000)
    assert [r.name for r in qa.rows] == [*NAMES, "stack", "G"]
    r = qa.row("f356w")
    i1 = list(r.after.ids).index(1)
    assert r.before.width[i1] == pytest.approx(1.3, abs=0.05) and r.before.offset[i1] > 0.6   # what the weights miss
    assert np.allclose(r.after.width, 1.0, atol=0.04) and np.all(np.abs(r.after.offset) < 0.1)
    assert r.factor[i1] / r.factor[list(r.after.ids).index(0)] == pytest.approx(1.3, abs=0.05)
    assert r.sky[i1] == pytest.approx(0.9, abs=0.1)
    assert r.wht_region[list(r.after.ids).index(2)] == pytest.approx(0.5)
    s = qa.row("stack").summary()
    assert s["regions"]["width_median"] == pytest.approx(1.0, abs=0.04)
    # pure noise after the model: the tile scatter is statistical
    assert s["tiles"]["width_rms_pct"] < 1.5 * s["stat"]["tiles"]["width_pct"]


def test_detection_qa_writes_figures_and_tables(tmp_path):
    bands = qa_bands(n=256)
    det = DetectionImage.build(bands, default_bank(NAMES), DetectConfig(null_draws=100, region_min_pixels=3000))
    paths = detection_qa(bands, det, tmp_path / "qa", tile=64)
    assert {p.name for p in paths} == {"noise_qa_maps.png", "noise_qa_wht.png", "noise_qa.ecsv", "noise_qa.json",
                                       *(f"noise_qa_{n}.png" for n in (*NAMES, "stack", "G"))}
    doc = json.loads((tmp_path / "qa" / "noise_qa.json").read_text())
    assert set(doc["rows"]) == {*NAMES, "stack", "G"}
    from astropy.table import Table

    t = Table.read(tmp_path / "qa" / "noise_qa.ecsv")
    assert set(t["kind"]) == {"region", "tile"} and np.isfinite(t["width_before"][t["name"] == "f444w"]).all()


def test_sampled_noise_qa_takes_the_windows_with_most_regions(tmp_path):
    """qa_bands has 3 regions: the 128 px windows on the region boundaries hold 2 or 3 of them, the others 1.
    mode "sample" writes one folder per window, "off" nothing."""
    from onecat.noiseqa import qa_windows

    bands = qa_bands(n=384)
    wins = qa_windows(bands, size=128, n=2, step=4)
    assert wins == [(128, 128), (0, 128)]                  # around the center: 3 regions, then 2 (ties: first origin)
    assert qa_windows(bands, size=384) == [(0, 0)]
    det = DetectionImage.build(bands, default_bank(NAMES), DetectConfig(null_draws=100, region_min_pixels=5000))
    paths = detection_qa(bands, det, tmp_path / "qa", tile=32, size=128, n=2)
    assert {p.parent.name for p in paths} == {"y128_x128", "y0_x128"}
    assert json.loads((tmp_path / "qa" / "y128_x128" / "noise_qa.json").read_text())["window"] == [128, 256, 128, 256]
    assert detection_qa(bands, det, tmp_path / "off", mode="off") == [] and not (tmp_path / "off").exists()


def test_noise_qa_leaves_out_a_band_without_data():
    """A section can miss a band entirely (UDS F430M at 13500, 13500): the QA leaves it out instead of failing."""
    from onecat.noise import NoiseFactors

    bands = qa_bands(n=256)
    det = DetectionImage.build(bands, default_bank(NAMES), DetectConfig(null_draws=100, region_min_pixels=3000))
    scis, whts = zip(*(bands.read_band(i) for i in range(len(NAMES))))
    empty = Bands.from_arrays({**dict(zip(NAMES, scis)), "f410m": np.zeros_like(scis[0])},
                              whts={**dict(zip(NAMES, whts)), "f410m": np.zeros_like(whts[0])},
                              regions={**{b: bands.region_window(i) for i, b in enumerate(NAMES)},
                                       "f410m": np.full(scis[0].shape, -1)})
    noise = [*det.noise, NoiseFactors(np.array([]), np.array([1.0]))]
    qa = noise_qa(empty, noise, [*det.kernels, det.kernels[0]], det.g, tile=64, min_pixels=3000)
    assert [r.name for r in qa.rows] == [*NAMES, "stack", "G"]
    assert qa.row("stack").summary()["regions"]["width_median"] is not None    # joint regions without the empty band


def test_joint_regions_where_a_band_covers_part_of_the_image():
    """A band that covers only part of the image (a medium band) splits the joint regions where it has data and leaves
    the rest to the other bands, so the stack has per-region statistics everywhere."""
    bands = qa_bands(n=256)
    det = DetectionImage.build(bands, default_bank(NAMES), DetectConfig(null_draws=100, region_min_pixels=3000))
    scis, whts = zip(*(bands.read_band(i) for i in range(len(NAMES))))
    part = np.zeros_like(whts[0])
    part[:, :96] = whts[0][:, :96]                     # the third band covers the left 96 columns only
    sub = Bands.from_arrays(dict(zip(NAMES, scis)), whts={NAMES[0]: whts[0], NAMES[1]: whts[1], NAMES[2]: part},
                            regions={b: bands.region_window(i) for i, b in enumerate(NAMES)})
    qa = noise_qa(sub, det.noise, det.kernels, det.g, tile=64, min_pixels=1500)
    ids = qa.row("stack").after.ids
    assert len(ids) > 3          # the bands' three regions, split by the third band's edge
