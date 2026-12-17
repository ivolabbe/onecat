"""onecat run: the TOML route writes the same detection image, segmentation map and catalog as the aperpy route on
the same images and settings; the config maps its sections onto onecat's dataclasses and refuses unknown keys."""
import subprocess
import sys

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from onecat.adapters.aperpy import build
from onecat.run import RunConfig, run

from conftest import BANDS
from test_aperpy import write_aperpy_field


def write_toml(root, extra: str = "") -> RunConfig:
    (root / "onecat.toml").write_text(
        'name = "mock"\nout = "toml_run"\n\n[data]\nsci = "images/uds_{band}_sci.fits"\n'
        f'wht = "images/uds_{{band}}_wht.fits"\nbands = {[b for b in BANDS]!r}\n'.replace("'", '"') + extra)
    return RunConfig.load(root / "onecat.toml")


def test_toml_route_equals_the_aperpy_route(tmp_path):
    write_aperpy_field(tmp_path)
    g_aperpy = build(tmp_path, "ALL", regions=None)
    g_toml = run(write_toml(tmp_path))
    assert g_toml == tmp_path / "toml_run" / "mock.fits"
    assert np.array_equal(fits.getdata(g_toml), fits.getdata(g_aperpy), equal_nan=True)
    seg = lambda g: fits.getdata(str(g).replace(".fits", "_segmap.fits"))
    assert np.array_equal(seg(g_toml), seg(g_aperpy)) and seg(g_toml).max() > 0
    cat = lambda g: Table.read(str(g).replace(".fits", "_cat.fits"))
    a, b = cat(g_toml), cat(g_aperpy)
    assert a.colnames == b.colnames and len(a) == len(b) > 0
    assert all(np.array_equal(np.asarray(a[c]), np.asarray(b[c]), equal_nan=np.asarray(a[c]).dtype.kind == "f")
               for c in a.colnames)


def test_sections_map_onto_the_dataclasses(tmp_path):
    cfg = write_toml(tmp_path, '\n[detect]\nkernel_fwhm = 3.5\n\n[segment]\nring_snr = "off"\nminarea = 5\n\n'
                               '[catalog]\np_astro = 0.9\n')
    assert cfg.detect.kernel_fwhm == 3.5 and cfg.segment.ring_snr is None and cfg.segment.minarea == 5
    assert cfg.catalog.p_astro == 0.9 and cfg.bands == {b: b for b in BANDS} and cfg.regions is None
    assert cfg.sci == str(tmp_path / "images" / "uds_{band}_sci.fits")
    assert cfg.bank == "sed" and len(cfg.templates()) > 1                # the SED bank by default


def test_flat_bank_and_unknown_keys(tmp_path):
    text = 'name = "m"\nout = "o"\nbank = "flat"\n[data]\nsci = "s_{band}.fits"\nwht = "w_{band}.fits"\nbands = ["f444w"]\n'
    (tmp_path / "a.toml").write_text(text)
    t = RunConfig.load(tmp_path / "a.toml").templates()
    assert [x.name for x in t] == ["flat"] and np.array_equal(t[0].weights, [1.0])
    (tmp_path / "b.toml").write_text(text + "[segment]\nring = 3\n")
    with pytest.raises(ValueError, match=r"\[segment\]: unknown keys \['ring'\]"):
        RunConfig.load(tmp_path / "b.toml")
    (tmp_path / "c.toml").write_text(text.replace('bank = "flat"', 'bank = "jwst"'))
    with pytest.raises(ValueError, match="bank must be one of"):
        RunConfig.load(tmp_path / "c.toml")
    (tmp_path / "d.toml").write_text(text + "colour = 1\n")
    with pytest.raises(ValueError, match="unknown keys"):
        RunConfig.load(tmp_path / "d.toml")


def test_cli_run_writes_the_products_and_the_log(tmp_path):
    write_aperpy_field(tmp_path)
    write_toml(tmp_path)
    r = subprocess.run([sys.executable, "-m", "onecat.cli", "run", str(tmp_path / "onecat.toml"), "-q"],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    for ext in (".fits", "_segmap.fits", "_objects.fits", "_cat.fits", "_meta.json"):
        assert (tmp_path / "toml_run" / f"mock{ext}").exists(), ext
    assert "onecat run mock" in (tmp_path / "toml_run" / "onecat_mock.log").read_text()
