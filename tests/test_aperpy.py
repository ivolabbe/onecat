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
    assert np.array_equal(fits.getdata(sibling(out, "_segmap.fits")), segmap)
    assert len(Table.read(sibling(out, "_cat.fits"))) == segmap.max()
    objs = Table.read(sibling(out, "_objects.fits"))       # aperpy: catalog = Table(objects), FLAG_DEBLEND from 'flag'
    assert {"x", "y", "a", "b", "theta", "flag", "npix"} <= set(objs.colnames) and len(objs) == segmap.max()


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
