"""onecat's reimplementation of aperpy's detection noise against the upstream code (onecat.aperpy_sync).

The upstream tests run when ONECAT_APERPY_SRC names aperpy's src/build_detection.py (a checkout of the main branch);
they fail when aperpy changed the functions onecat reimplements, or when the two chi-mean images differ.
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from onecat import Bands
from onecat.aperpy_sync import APERPY_SOURCE, check_sync, chi_mean_image, source_hashes

UPSTREAM = os.environ.get("ONECAT_APERPY_SRC")
needs_aperpy = pytest.mark.skipif(not UPSTREAM, reason="ONECAT_APERPY_SRC (aperpy's src/build_detection.py) not set")


def test_source_hashes_ignore_trailing_blanks_and_see_changes(tmp_path):
    f = tmp_path / "build_detection.py"
    f.write_text("import os\n\ndef scaled_chi_mean(a):  \n    return a\n")
    h = source_hashes(f)
    assert h["chi_mean_moments"] is None and len(h["scaled_chi_mean"]) == 16
    f.write_text("import os\n\ndef scaled_chi_mean(a):\n    return a\n")
    assert source_hashes(f)["scaled_chi_mean"] == h["scaled_chi_mean"]
    f.write_text("import os\n\ndef scaled_chi_mean(a):\n    return 2 * a\n")
    assert source_hashes(f)["scaled_chi_mean"] != h["scaled_chi_mean"]
    assert not any(check_sync(f).values())


def mosaic(tmp_path: Path, n: int = 300) -> tuple[Bands, dict, dict]:
    """Three bands with two weight levels whose noise departs from the weights by 1.2 and 0.9, as FITS files."""
    rng = np.random.default_rng(21)
    wht = np.where(np.arange(n)[None, :] < n // 2, 1.0, 4.0) * np.ones((n, 1))
    wht[:10] = 0.0
    sigma = np.where(wht >= 4.0, 0.9, 1.2) / np.sqrt(np.where(wht > 0, wht, 1.0))
    sci, whts, files_s, files_w = {}, {}, {}, {}
    for b in ("f277w", "f356w", "f444w"):
        s = np.where(wht > 0, rng.normal(size=(n, n)) * sigma, 0.0).astype(np.float32)
        sci[b], whts[b] = s, wht.astype(np.float32)
        files_s[b], files_w[b] = str(tmp_path / f"{b}_sci.fits"), str(tmp_path / f"{b}_wht.fits")
        fits.writeto(files_s[b], s, overwrite=True)
        fits.writeto(files_w[b], whts[b], overwrite=True)
    return Bands.from_arrays(sci, whts=whts), files_s, files_w


@needs_aperpy
def test_upstream_aperpy_matches_the_recorded_source():
    assert check_sync(UPSTREAM) == {n: True for n in APERPY_SOURCE}, \
        "aperpy changed scaled_chi_mean or chi_mean_moments: re-sync onecat (onecat.aperpy_sync)"


@needs_aperpy
@pytest.mark.parametrize("positive", [False, True])
def test_onecat_reproduces_aperpys_chi_mean_image(tmp_path, positive):
    import matplotlib

    matplotlib.use("Agg")
    spec = importlib.util.spec_from_file_location("aperpy_build_detection", UPSTREAM)
    bd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bd)
    bands, fs, fw = mosaic(tmp_path)
    names = list(fs)
    bd.scaled_chi_mean(names, str(tmp_path / "det"), fs, fw, outpath=str(tmp_path), nreg=2, positive_only=positive,
                       is_compressed=False, save_plots=False, overwrite=True)
    up = fits.getdata(tmp_path / "det_chi-mean.fits")
    mine, n = chi_mean_image(bands, n_classes=2, positive=positive)
    has = n > 0
    assert np.allclose(mine[has], up[has], atol=1e-4)
