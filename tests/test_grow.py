"""Growing the detection segments down to thresh_seg: extent and shapes change, detection and deblending do not
(segment.grow_segmentation, and its use in pipeline.make_catalog and the aperpy adapter)."""
import numpy as np
import pytest

from onecat import SegmentConfig, segment
from onecat.segment import grow_segmentation


def blobs(shape, sources, sigma):
    """Sum of circular Gaussians (x, y, peak height) on a zero background."""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    img = np.zeros(shape)
    for x, y, amp in sources:
        img += amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
    return img


SIGMA = 2.1                                      # px; FWHM 5 px
SOURCES = [(30.0, 30.0, 5.0), (80.0, 30.0, 12.0), (89.0, 30.0, 12.0), (30.0, 80.0, 25.0)]
NOISE_BUMP = [(80.0, 80.0, 2.6)]                 # above thresh_seg, below the detection threshold: no source


def test_growth_keeps_labels_and_enlarges_segments():
    img = blobs((110, 130), SOURCES + NOISE_BUMP, SIGMA)
    base = segment(img, 4.0, SegmentConfig(minarea=1, deblend_cont=1e-3))
    grown = grow_segmentation(img, base, 1.5, 4.0)
    assert len(grown) == len(base) == 4                        # the pair at x = 80 and 89 is separate at 4 sigma, joined at 1.5; the bump is not detected
    np.testing.assert_array_equal(grown.objects["xpeak"], base.objects["xpeak"])
    assert np.all((base.segmap > 0) <= (grown.segmap > 0))     # the original pixels stay
    np.testing.assert_array_equal(grown.segmap[base.segmap > 0], base.segmap[base.segmap > 0])
    assert np.all(grown.objects["npix"] > base.objects["npix"])
    assert grown.segmap[80, 80] == 0                           # the bump has no segment of its own
    assert grown.segmap[30, 82] != 0 and grown.segmap[30, 82] != grown.segmap[30, 87]   # the pair splits at the saddle


def test_faint_source_shape_follows_the_profile():
    """Peak S/N 5, detection at 4: the segment alone has a/true = 0.33 (analytic); grown to 1.5 it is 0.70."""
    img = blobs((60, 60), [(30.0, 30.0, 5.0)], SIGMA)
    base = segment(img, 4.0, SegmentConfig(minarea=1))
    a_base = base.objects["a"][0]
    a_grown = grow_segmentation(img, base, 1.5, 4.0).objects["a"][0]
    assert a_base / SIGMA == pytest.approx(0.33, abs=0.05)
    assert a_grown / SIGMA == pytest.approx(0.70, abs=0.05)


def test_thresh_seg_must_be_below_thresh():
    img = blobs((40, 40), [(20.0, 20.0, 9.0)], SIGMA)
    seg = segment(img, 4.0, SegmentConfig(minarea=1))
    with pytest.raises(ValueError, match="below the detection threshold"):
        grow_segmentation(img, seg, 4.0, 4.0)


def test_segment_itself_never_grows():
    """thresh_seg acts in make_catalog only: segment() gives the detection segments with or without it."""
    img = blobs((110, 130), SOURCES, SIGMA)
    assert SegmentConfig().thresh_seg is None
    a = segment(img, 4.0, SegmentConfig(minarea=1))
    b = segment(img, 4.0, SegmentConfig(minarea=1, thresh_seg=1.5))
    np.testing.assert_array_equal(a.segmap, b.segmap)


@pytest.fixture(scope="module")
def catalogs(tmp_path_factory):
    """make_catalog on one mock with and without thresh_seg."""
    from onecat import CatalogConfig, DetectConfig, default_bank, make_catalog

    from conftest import BANDS, mock_bands

    rng = np.random.default_rng(11)
    pos = rng.uniform(30, 290, (25, 2))
    flux = np.geomspace(6, 60, 25)
    bands, _ = mock_bands(rng, (320, 320), sources=[(x, y, [f] * len(BANDS)) for (x, y), f in zip(pos, flux, strict=True)])
    out = {}
    for name, ts in (("det", None), ("grown", 1.5)):      # ring_snr=None: the fixed level alone
        path = tmp_path_factory.mktemp(name) / "g.fits"
        out[name] = (make_catalog(bands, default_bank(bands.names), DetectConfig(null_draws=100),
                                  SegmentConfig(thresh_seg=ts, ring_snr=None), CatalogConfig(noise_qa="off"),
                                  path=path), path)
    return out


def test_make_catalog_grows_the_segments_and_keeps_the_detections(catalogs):
    from astropy.io import fits
    from astropy.table import Table

    (det, _), (grown, path) = catalogs["det"], catalogs["grown"]
    assert len(grown.catalog) == len(det.catalog) > 10
    for col in ("det_peak", "det_snr", "det_template", "det_flag", "use_det"):       # detection columns unchanged
        np.testing.assert_array_equal(grown.catalog[col], det.catalog[col])
    for col in ("x", "y", "a", "b", "theta", "npix"):                                # shapes: the detection segments
        np.testing.assert_array_equal(grown.catalog[col], det.catalog[col])
    assert np.all(grown.catalog["npix_seg"] >= det.catalog["npix"]) and np.sum(grown.segmap > 0) > np.sum(det.segmap > 0)
    np.testing.assert_array_equal(grown.segmap[det.segmap > 0], det.segmap[det.segmap > 0])
    on_disk = fits.getdata(path.with_name("g_segmap.fits"))
    np.testing.assert_array_equal(on_disk, grown.segmap)                             # what aperpy reads is grown
    assert Table.read(path.with_name("g_cat.fits")).meta["THRSEG"] == 1.5
    assert "THRSEG" not in det.catalog.meta


def test_thresh_seg_from_the_aperpy_group_config(tmp_path):
    """DETECTION_GROUPS[...]['onecat_thresh_seg'] grows the written segmap; an explicit thresh_seg wins."""
    from astropy.io import fits
    from astropy.table import Table

    from onecat.adapters.aperpy import build

    from test_aperpy import write_aperpy_field

    write_aperpy_field(tmp_path)
    d = tmp_path / "catalogs" / "ALL_onecat"
    build(tmp_path, "ALL", ring_snr="off")
    n0 = np.count_nonzero(fits.getdata(d / "ALL_onecat_segmap.fits"))
    cfg = (tmp_path / "config.py").read_text().replace("'method': 'onecat'}", "'method': 'onecat', 'onecat_thresh_seg': 1.5}")
    (tmp_path / "config.py").write_text(cfg)
    build(tmp_path, "ALL")
    assert np.count_nonzero(fits.getdata(d / "ALL_onecat_segmap.fits")) > n0
    meta = Table.read(d / "ALL_onecat_cat.fits").meta
    assert meta["THRSEG"] == 1.5 and "RINGSNR" not in meta                         # a fixed level replaces the rings
    build(tmp_path, "ALL", thresh_seg=2.0)
    assert Table.read(d / "ALL_onecat_cat.fits").meta["THRSEG"] == 2.0
