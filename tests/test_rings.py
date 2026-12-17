"""Ring-wise growth (segment.grow_rings): the support grows with the source's brightness, noise fingers do not pass,
the ring variance includes the map's pixel correlation, neighbors split at the saddle, detections stay as they are."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from onecat import SegmentConfig, segment
from onecat.segment import gaussian_acf, grow_rings, grow_segmentation, sum_variance

FWHM = 4.0
S = FWHM / 2.3548


def smoothed_noise(shape, seed):
    """White noise smoothed with the 4 px Gaussian, scaled to unit variance."""
    z = gaussian_filter(np.random.default_rng(seed).normal(size=shape), S)
    return z / z.std()


def source(shape, x, y, peak, sigma):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return peak * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))


def test_sum_variance_matches_simulated_sums():
    """var(sum over a ring) from the autocorrelation model equals the scatter of that sum over noise draws."""
    acf = gaussian_acf(FWHM)
    yy, xx = np.mgrid[:64, :64]
    ring = (np.hypot(xx - 32, yy - 32) >= 8) & (np.hypot(xx - 32, yy - 32) < 10)
    sums = [smoothed_noise((64, 64), s)[ring].sum() for s in range(400)]
    assert sum_variance(ring, acf) == pytest.approx(np.var(sums), rel=0.15)
    assert sum_variance(ring, acf) > 3 * ring.sum()          # correlated pixels: far above N


def test_support_grows_with_brightness_and_stops_in_noise():
    shape = (160, 160)
    noise = smoothed_noise(shape, 1)
    npix = []
    for peak in (8.0, 40.0, 400.0):
        img = noise + source(shape, 80, 80, peak, 3.0)
        seg = segment(img, 4.0, SegmentConfig(minarea=1))
        g = grow_rings(img, seg, 4.0, 2.0, gaussian_acf(FWHM))
        lab = g.segmap[80, 80]
        npix.append(int((g.segmap == lab).sum()))
        np.testing.assert_array_equal(g.segmap[seg.segmap > 0], seg.segmap[seg.segmap > 0])
    assert npix[0] < npix[1] < npix[2]
    assert npix[2] < 0.1 * shape[0] * shape[1]               # stops: not the whole basin


def test_rings_take_far_less_noise_than_a_low_threshold():
    """On a faint source in noise, growth to 1 sigma per pixel takes noise fingers; rings at 2 sigma do not."""
    shape = (200, 200)
    taken_t, taken_r = [], []
    for seed in range(8):
        img = smoothed_noise(shape, 10 + seed) + source(shape, 100, 100, 6.0, 2.5)
        seg = segment(img, 4.0, SegmentConfig(minarea=1))
        lab = seg.segmap[100, 100]
        if lab == 0:
            continue
        far = np.hypot(*np.mgrid[:200, :200] - 100) > 12          # pixels where the source has < 0.1% of its peak
        taken_t.append(int(((grow_segmentation(img, seg, 1.0, 4.0).segmap == lab) & far).sum()))
        taken_r.append(int(((grow_rings(img, seg, 4.0, 2.0, gaussian_acf(FWHM)).segmap == lab) & far).sum()))
    assert len(taken_r) >= 5
    assert np.median(taken_r) < 0.25 * np.median(taken_t)


def test_neighbors_split_at_the_saddle_and_labels_stay():
    shape = (120, 160)
    img = smoothed_noise(shape, 3) + source(shape, 60, 60, 60.0, 3.0) + source(shape, 90, 60, 40.0, 3.0)
    seg = segment(img, 4.0, SegmentConfig(minarea=1, deblend_cont=1e-3))
    g = grow_rings(img, seg, 4.0, 2.0, gaussian_acf(FWHM))
    assert len(g) == len(seg) and "n_rings" in g.objects.colnames
    a, b = g.segmap[60, 60], g.segmap[60, 90]
    assert a and b and a != b
    row = g.segmap[60, 60:91]
    assert np.all(np.diff((row == b).astype(int)) >= 0)       # one boundary between them, no interleaving


def test_bad_acf_is_refused():
    img = smoothed_noise((40, 40), 0)
    seg = segment(img, 4.0, SegmentConfig(minarea=1))
    with pytest.raises(ValueError, match="odd square"):
        grow_rings(img, seg, 4.0, acf=np.ones((4, 4)))


def test_psf_support_grows_with_the_peak_and_respects_basins():
    """With psf_profile a point source takes at least the footprint its peak implies: more pixels for a brighter one."""
    shape = (160, 160)
    noise = smoothed_noise(shape, 4)
    yy, xx = np.mgrid[-20:21, -20:21]
    prof = np.exp(-(xx**2 + yy**2) / (2 * 2.2**2))                       # a PSF * kernel model, peak 1
    sizes = []
    for peak in (10.0, 1000.0):
        img = noise + source(shape, 80, 80, peak, 2.2)
        seg = segment(img, 4.0, SegmentConfig(minarea=1))
        g = grow_rings(img, seg, 4.0, 50.0, gaussian_acf(FWHM), psf_profile=prof, psf_level=1.0)   # rings off (50 sigma)
        lab = g.segmap[80, 80]
        r_expect = 2.2 * np.sqrt(2 * np.log(peak))                        # peak * prof >= 1
        got = (g.segmap == lab).sum()
        assert got >= 0.7 * np.pi * r_expect**2
        sizes.append(got)
    assert sizes[1] > 2 * sizes[0]


def test_shapes_stay_finite_with_negative_ring_pixels():
    """Ring segments hold negative noise pixels; the shapes are weighted by the positive part and stay finite."""
    shape = (160, 160)
    img = smoothed_noise(shape, 21) + source(shape, 80, 80, 30.0, 6.0)
    seg = segment(img, 4.0, SegmentConfig(minarea=1))
    g = grow_rings(img, seg, 4.0, 1.0, gaussian_acf(FWHM))
    lab = g.segmap[80, 80]
    assert (img[g.segmap == lab] < 0).any()
    o = g.objects
    assert np.all(np.isfinite(o["a"])) and np.all(np.isfinite(o["b"])) and np.all(np.asarray(o["a"]) > 0)


def test_make_catalog_rings_keep_detections_and_write_the_grown_segmap(tmp_path):
    from astropy.io import fits
    from astropy.table import Table

    from onecat import CatalogConfig, DetectConfig, default_bank, make_catalog

    from conftest import BANDS, mock_bands

    rng = np.random.default_rng(12)
    pos = rng.uniform(30, 250, (20, 2))
    bands, _ = mock_bands(rng, (280, 280), sources=[(x, y, [f] * len(BANDS)) for (x, y), f in
                                                    zip(pos, np.geomspace(8, 80, 20), strict=True)])
    runs = {}
    assert SegmentConfig().ring_snr == 3.0                                       # rings at 3 sigma by default
    for name, sc in (("det", SegmentConfig(ring_snr=None)), ("rings", SegmentConfig())):
        path = tmp_path / name / "g.fits"
        path.parent.mkdir()
        runs[name] = make_catalog(bands, default_bank(bands.names), DetectConfig(null_draws=100), sc,
                                  CatalogConfig(noise_qa="off"), path=path)
    det, rings = runs["det"], runs["rings"]
    assert len(rings.catalog) == len(det.catalog)
    for col in ("det_peak", "det_snr", "det_template", "det_flag", "x", "y", "a", "b", "theta", "npix"):
        np.testing.assert_array_equal(rings.catalog[col], det.catalog[col])
    assert np.sum(rings.segmap > 0) > np.sum(det.segmap > 0)
    assert np.all(rings.catalog["npix_seg"] >= rings.catalog["npix"]) and "npix_seg" not in det.catalog.colnames
    np.testing.assert_array_equal(fits.getdata(tmp_path / "rings" / "g_segmap.fits"), rings.segmap)
    assert Table.read(tmp_path / "rings" / "g_cat.fits").meta["RINGSNR"] == 3.0
    objects = Table.read(tmp_path / "rings" / "g_objects.fits")                  # aperpy's Kron ellipses: detection
    for col in ("x", "y", "a", "b", "theta", "npix"):
        np.testing.assert_array_equal(objects[col], Table.read(tmp_path / "det" / "g_objects.fits")[col])
    assert {"npix_seg", "n_rings"} <= set(objects.colnames)


def test_rings_and_thresh_seg_together_are_refused():
    from onecat import CatalogConfig, DetectConfig, default_bank, make_catalog

    from conftest import BANDS, mock_bands

    bands, _ = mock_bands(np.random.default_rng(1), (80, 80), sources=[(40, 40, [20.0] * len(BANDS))])
    with pytest.raises(ValueError, match="set one"):
        make_catalog(bands, default_bank(bands.names), DetectConfig(null_draws=50),
                     SegmentConfig(thresh_seg=1.5, ring_snr=2.0), CatalogConfig(noise_qa="off"))


def test_ring_options_from_the_aperpy_group_config(tmp_path):
    """'onecat_ring_snr' grows the segments; 'onecat_ring_psf' adds the PSF support (the match band's PSF)."""
    from astropy.io import fits
    from astropy.table import Table

    from onecat.adapters.aperpy import build

    from test_aperpy import write_aperpy_field

    write_aperpy_field(tmp_path)
    d = tmp_path / "catalogs" / "ALL_onecat"
    build(tmp_path, "ALL")
    assert Table.read(d / "ALL_onecat_cat.fits").meta["RINGSNR"] == 3.0                # the default
    build(tmp_path, "ALL", ring_snr="off")
    assert "RINGSNR" not in Table.read(d / "ALL_onecat_cat.fits").meta
    n0 = np.count_nonzero(fits.getdata(d / "ALL_onecat_segmap.fits"))
    cfg = (tmp_path / "config.py").read_text().replace(
        "'method': 'onecat'}", "'method': 'onecat', 'onecat_ring_snr': 2.0, 'onecat_ring_psf': True}")
    (tmp_path / "config.py").write_text(cfg)
    build(tmp_path, "ALL")
    meta = Table.read(d / "ALL_onecat_cat.fits").meta
    assert meta["RINGSNR"] == 2.0 and meta["PSFLEVEL"] == 1.0
    assert np.count_nonzero(fits.getdata(d / "ALL_onecat_segmap.fits")) > n0
