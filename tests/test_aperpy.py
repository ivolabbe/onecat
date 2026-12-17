"""A1: the aperpy adapter builds G from an aperpy config's PSF-matched images, at aperpy's detection-image path; SEP
on it, as aperpy's source_extract.py will run it (no filter, header threshold), equals onecat's own call."""
import subprocess
import sys

import numpy as np
import pytest
from astropy.io import fits

from onecat import SegmentConfig, read_detection, segment
from onecat.adapters.aperpy import build

from conftest import BANDS, gaussian_source, mock_bands


def write_aperpy_field(root):
    """Mock aperpy layout: native science names in DETECTION_IMAGES, PSF-matched files in DIR_OUTPUT."""
    rng = np.random.default_rng(16)
    bands, _ = mock_bands(rng, (150, 160), sources=[(70, 80, [30.0] * len(BANDS)), (30, 40, [0] * 7 + [40, 0, 0, 0])])
    (root / "images").mkdir()
    (root / "output").mkdir()
    (root / "catalogs").mkdir()
    (root / "psfs").mkdir()
    det_images = {}
    for i, b in enumerate(bands.names):
        sci, wht = bands.read_band(i)
        native = root / "images" / f"uds_{b}_sci.fits"
        det_images[b] = str(native)
        fits.PrimaryHDU(sci).writeto(native)
        fits.PrimaryHDU(wht).writeto(root / "images" / f"uds_{b}_wht.fits")
        fits.PrimaryHDU(sci).writeto(root / "output" / f"uds_{b}_sci_f444w-matched.fits")
        fits.PrimaryHDU(wht).writeto(root / "output" / f"uds_{b}_wht_f444w-matched.fits")
        fits.PrimaryHDU(gaussian_source((25, 25), 12, 12)).writeto(root / "psfs" / f"{b}_psf.fits")
    (root / "config.py").write_text(
        f"DIR_IMAGES = {str(root / 'images')!r}\nDIR_OUTPUT = {str(root / 'output')!r}\n"
        f"DIR_CATALOGS = {str(root / 'catalogs')!r}\nSKYEXT = ''\nIS_COMPRESSED = False\nMATCH_BAND = 'f444w'\n"
        f"DIR_PSFS = {str(root / 'psfs')!r}\nPIXEL_SCALE = 0.04\nWHT_REPLACE = ('sci', 'wht')\n"
        f"DETECTION_GROUPS = {{'ALL': {{'filters': {tuple(bands.names)!r}, 'method': 'onecat'}}}}\n"
        f"DETECTION_IMAGES = {det_images!r}\n")


@pytest.mark.parametrize("mode", ["exact", "exact_psf", "stack"])
def test_adapter_writes_g_at_the_aperpy_path_and_sep_reproduces(tmp_path, mode):
    """exact: native images, one Gaussian; exact_psf: native images, every band's PSF as its kernel (the mock's
    sources are points); stack: PSF-matched images."""
    from onecat import STACK, DetectConfig
    write_aperpy_field(tmp_path)
    out = build(tmp_path, "ALL", cfg=STACK if mode == "stack" else DetectConfig(),
                kernels="psf" if mode == "exact_psf" else "gauss", re_arcsec=0.0)
    assert out == tmp_path / "catalogs" / "ALL_onecat" / "ALL_onecat.fits"
    head = fits.getheader(out)
    det = read_detection(out)
    assert det.filter == mode.split("_")[0]
    if mode == "exact_psf":
        assert det.kernels[0].shape == (25, 25) and not np.allclose(det.kernels[0], det.kernels[0][12, 12])
    import sep

    data = np.ascontiguousarray(fits.getdata(out), np.float32)
    cfg = SegmentConfig()
    objects, segmap = sep.extract(data, head["DETTHR"], err=None, minarea=cfg.minarea, filter_kernel=None,
                                  deblend_nthresh=cfg.deblend_nthresh, deblend_cont=cfg.deblend_cont, clean=False,
                                  clean_param=1.0, segmentation_map=True)
    ours = segment(det.g, det.thresh_sigma, cfg)
    assert len(objects) == len(ours) >= 2 and np.array_equal(segmap, ours.segmap)
    # the products aperpy reads instead of running SEP: the same segmentation map and one catalog row per label
    from astropy.table import Table

    from onecat.io import sibling
    written = fits.getdata(sibling(out, "_segmap.fits"))   # grown by rings (default): SEP's labels on SEP's pixels
    assert np.array_equal(written[segmap > 0], segmap[segmap > 0]) and written.max() == segmap.max()
    assert np.count_nonzero(written) >= np.count_nonzero(segmap)
    assert len(Table.read(sibling(out, "_cat.fits"))) == segmap.max()
    objs = Table.read(sibling(out, "_objects.fits"))       # aperpy: catalog = Table(objects), FLAG_DEBLEND from 'flag'
    assert {"x", "y", "a", "b", "theta", "flag", "npix"} <= set(objs.colnames) and len(objs) == segmap.max()
    for col in ("x", "y", "a", "b", "theta", "npix"):      # the Kron ellipses: SEP's detection shapes
        np.testing.assert_allclose(objs[col], objects[col], rtol=1e-5)


def test_adapter_takes_sep_settings_from_the_aperpy_config(tmp_path):
    from types import SimpleNamespace

    from onecat import DetectConfig
    from onecat.adapters.aperpy import detection_params
    acfg = SimpleNamespace(DETECTION_PARAMS={"thresh": 1.2, "minarea": 5, "kernelfwhm": 3.0, "deblend_nthresh": 32,
                                             "deblend_cont": 1e-4, "clean_param": 1.0, "clean": False})
    cfg, seg = detection_params(acfg, DetectConfig(), SegmentConfig())
    assert (cfg.kernel_fwhm, seg.minarea, seg.deblend_nthresh, seg.deblend_cont) == (3.0, 5, 32, 1e-4)
    assert cfg.thresh_sigma == DetectConfig().thresh_sigma      # the threshold is onecat's, not thresh = 1.2


def test_kernel_fwhm_config_rules_and_the_argument_overrides_it(tmp_path):
    """The config's DETECTION_PARAMS kernelfwhm replaces onecat's default; build's kernel_fwhm and the command line's
    --kernel-fwhm replace the config's value."""
    import json

    write_aperpy_field(tmp_path)
    with (tmp_path / "config.py").open("a") as f:
        f.write("DETECTION_PARAMS = {'thresh': 1.2, 'minarea': 3, 'kernelfwhm': 3.0, 'deblend_nthresh': 64, "
                "'deblend_cont': 1e-5, 'clean_param': 1.0, 'clean': False}\n")
    assert read_detection(build(tmp_path, "ALL", cat_cfg=None)).kernel_fwhm == 3.0
    assert read_detection(build(tmp_path, "ALL", cat_cfg=None, kernel_fwhm=5.0)).kernel_fwhm == 5.0
    meta = tmp_path / "catalogs" / "ALL_onecat" / "ALL_onecat_meta.json"
    for args, fwhm in (([], 3.0), (["--kernel-fwhm", "4.5"], 4.5)):
        run = subprocess.run([sys.executable, "-m", "onecat.cli", "aperpy", str(tmp_path), "ALL", "--image-only", *args],
                             capture_output=True, check=False, text=True)
        assert run.returncode == 0, run.stderr
        assert json.loads(meta.read_text())["kernel_fwhm"] == fwhm


def test_cli(tmp_path):
    write_aperpy_field(tmp_path)
    run = subprocess.run([sys.executable, "-m", "onecat.cli", "aperpy", str(tmp_path), "ALL"], capture_output=True, check=False,
                         text=True)
    assert run.returncode == 0, run.stderr
    assert (tmp_path / "catalogs" / "ALL_onecat" / "ALL_onecat_meta.json").exists()



def test_jwst_flat_bank_stacks_the_jwst_bands_with_one_template(tmp_path):
    """--bank jwst_flat: only the bands in the config's WEBB_FILTERS, one flat f_nu template; the default bank keeps
    every band and the SED bank."""
    import json

    write_aperpy_field(tmp_path)
    with (tmp_path / "config.py").open("a") as f:
        f.write(f"WEBB_FILTERS = {[b.upper() for b in BANDS[2:]]!r}\n")
    meta = tmp_path / "catalogs" / "ALL_onecat" / "ALL_onecat_meta.json"
    build(tmp_path, "ALL", cat_cfg=None)
    sed = json.loads(meta.read_text())
    build(tmp_path, "ALL", cat_cfg=None, bank="jwst_flat")
    flat = json.loads(meta.read_text())
    assert sed["bands"] == list(BANDS) and len(sed["templates"]) > 1
    assert flat["bands"] == list(BANDS[2:])
    assert [t["name"] for t in flat["templates"]] == ["jwst_flat"]
    run = subprocess.run([sys.executable, "-m", "onecat.cli", "aperpy", str(tmp_path), "ALL", "--image-only", "--bank",
                          "jwst_flat"], capture_output=True, check=False, text=True)
    assert run.returncode == 0, run.stderr
    assert json.loads(meta.read_text())["bands"] == list(BANDS[2:])


def test_noise_qa_on_its_own_equals_the_pipelines(tmp_path):
    """onecat noise-qa after a run without the QA writes the same QA as the run with it (from G and its meta)."""
    import json

    from onecat.adapters.aperpy import noise_qa
    from onecat.pipeline import CatalogConfig

    write_aperpy_field(tmp_path)
    qa_dir = tmp_path / "catalogs" / "ALL_onecat" / "ALL_onecat_noise_qa"
    build(tmp_path, "ALL", cat_cfg=CatalogConfig(noise_qa="full"))
    inline = json.loads((qa_dir / "noise_qa.json").read_text())
    (qa_dir / "noise_qa.json").unlink()
    build(tmp_path, "ALL", cat_cfg=CatalogConfig(noise_qa="off"))
    assert not (qa_dir / "noise_qa.json").exists()
    paths = noise_qa(tmp_path, "ALL", mode="full")
    assert qa_dir / "noise_qa.json" in paths
    assert json.loads((qa_dir / "noise_qa.json").read_text()) == inline
    run = subprocess.run([sys.executable, "-m", "onecat.cli", "noise-qa", str(tmp_path), "ALL", "--out",
                          str(tmp_path / "qa_cli")], capture_output=True, check=False, text=True)
    assert run.returncode == 0, run.stderr
    assert json.loads((tmp_path / "qa_cli" / "noise_qa.json").read_text()) == inline


def test_section_total_image_and_bank_from_the_config(tmp_path):
    """--region writes a section into its own directory; --total-image the flux stack and its error; the group's
    'onecat_bank' in the config chooses the bank when none is passed."""
    import json

    write_aperpy_field(tmp_path)
    cfg = (tmp_path / "config.py").read_text().replace("'method': 'onecat'}", "'method': 'onecat', 'onecat_bank': 'jwst_flat'}")
    (tmp_path / "config.py").write_text(cfg + f"WEBB_FILTERS = {[b.upper() for b in BANDS[2:]]!r}\n")
    out = build(tmp_path, "ALL", region=(20, 30, 100, 90), total_image=True)
    assert out == tmp_path / "catalogs" / "ALL_onecat_x20_y30_100x90" / "ALL_onecat.fits"
    assert fits.getdata(out).shape == (90, 100)
    meta = json.loads((out.parent / "ALL_onecat_meta.json").read_text())
    assert meta["bands"] == list(BANDS[2:]) and [t["name"] for t in meta["templates"]] == ["jwst_flat"]
    tot, err = fits.getdata(out.parent / "ALL_onecat_total.fits"), fits.getdata(out.parent / "ALL_onecat_total_err.fits")
    assert tot.shape == err.shape == (90, 100) and np.all(err[np.isfinite(err)] > 0)
    assert fits.getheader(out.parent / "ALL_onecat_total.fits")["TOTBANDS"] == ",".join(BANDS[2:])
    full = build(tmp_path, "ALL", cat_cfg=None, bank="sed")                  # an explicit bank wins over the config
    assert len(json.loads(sibling_meta(full).read_text())["templates"]) > 1


def sibling_meta(g):
    from onecat.io import sibling
    return sibling(g, "_meta.json")


def test_kron_image_is_aperpys_stack_with_onecats_noise(tmp_path):
    """--kron-image: sum(sci / rms^2) / sum(1 / rms^2) of the PSF-matched Kron bands, rms = 1/sqrt(wht) times each
    band's noise factor of G (aperpy's noise_equalized with onecat's noise), at the path source_extract.py reads."""
    from onecat.io import read_detection

    write_aperpy_field(tmp_path)
    kron = list(BANDS[6:])
    with (tmp_path / "config.py").open("a") as f:
        f.write(f"KRON_COMBINED_BANDS = {{'ALL': {tuple(kron)!r}}}\n")
    g = build(tmp_path, "ALL", cat_cfg=None, kron_image=True, regions=None)
    base = tmp_path / "catalogs" / "ALL_onecat" / "f444w" / "ALL_KRON_Kf444w"
    avg, err = fits.getdata(f"{base}_optavg.fits"), fits.getdata(f"{base}_opterr.fits")
    det = read_detection(g)
    num = den = 0.0
    for b in kron:
        sci = fits.getdata(tmp_path / "output" / f"uds_{b}_sci_f444w-matched.fits").astype(float)
        wht = fits.getdata(tmp_path / "output" / f"uds_{b}_wht_f444w-matched.fits").astype(float)
        f = det.noise[det.bands.index(b)].factors[0]
        num, den = num + sci * wht / f**2, den + wht / f**2
    good = den > 0
    assert np.allclose(avg[good], (num / den)[good], rtol=1e-5, atol=1e-6)
    assert np.allclose(err[good], (1 / np.sqrt(den))[good], rtol=1e-5)
    assert fits.getheader(f"{base}_optavg.fits")["KRONBND"] == ",".join(kron)


def test_kron_image_from_the_group_config(tmp_path):
    """DETECTION_GROUPS[...]['onecat_kron_image'] = True: build with the config alone (as aperpy's build_detection.py
    calls it) writes the Kron image too."""
    write_aperpy_field(tmp_path)
    cfg = (tmp_path / "config.py").read_text().replace("'method': 'onecat'}", "'method': 'onecat', 'onecat_kron_image': True}")
    (tmp_path / "config.py").write_text(cfg + f"KRON_COMBINED_BANDS = {{'ALL': {tuple(BANDS[6:])!r}}}\n")
    build(tmp_path, "ALL", cat_cfg=None, regions=None)
    assert (tmp_path / "catalogs" / "ALL_onecat" / "f444w" / "ALL_KRON_Kf444w_optavg.fits").exists()


def test_p_astro_from_the_group_config(tmp_path):
    """DETECTION_GROUPS[...]['onecat_p_astro']: a stricter purity gives a higher threshold; an explicit p_astro wins."""
    from astropy.table import Table

    write_aperpy_field(tmp_path)
    meta = tmp_path / "catalogs" / "ALL_onecat" / "ALL_onecat_purity.ecsv"
    build(tmp_path, "ALL")
    t08 = Table.read(meta).meta["threshold_sigma"]
    cfg = (tmp_path / "config.py").read_text().replace("'method': 'onecat'}", "'method': 'onecat', 'onecat_p_astro': 0.99}")
    (tmp_path / "config.py").write_text(cfg)
    build(tmp_path, "ALL")
    t099 = Table.read(meta)
    assert t099.meta["p_astro"] == 0.99 and t099.meta["threshold_sigma"] >= t08
    build(tmp_path, "ALL", p_astro=0.8)
    assert Table.read(meta).meta["p_astro"] == 0.8
