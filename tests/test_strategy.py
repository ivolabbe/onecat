"""Detection-strategy test (onecat.strategy) end to end on a small mock field, and its library parts."""
import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from onecat.noise import colored_noise, coloring_kernel, pixel_autocorrelation
from onecat.psfmatch import matched_noise_factor, matching_kernels
from onecat.section import cut_section
from onecat.strategy import StrategyConfig, run

from conftest import gaussian_source

BANDS = ("f115w", "f200w", "f277w", "f444w")
PSF_SIGMA = {"f115w": 0.9, "f200w": 1.1, "f277w": 1.4, "f444w": 1.7}


def write_field(root, shape=(420, 440), seed=3):
    """Mosaics (white noise of rms 1, 30 point sources with each band's PSF), PSFs, SEDs and the TOML file."""
    rng = np.random.default_rng(seed)
    (root / "mosaics").mkdir()
    (root / "psfs").mkdir()
    src = [(rng.uniform(30, shape[1] - 30), rng.uniform(30, shape[0] - 30), rng.uniform(15, 80)) for _ in range(30)]
    for b in BANDS:
        img = rng.normal(0, 1, shape)
        for x, y, f in src:
            img += f * gaussian_source(shape, x, y, PSF_SIGMA[b])
        fits.PrimaryHDU(img.astype(np.float32)).writeto(root / "mosaics" / f"field-{b}-clear_sci.fits")
        fits.PrimaryHDU(np.ones(shape, np.float32)).writeto(root / "mosaics" / f"field-{b}-clear_wht.fits")
        fits.PrimaryHDU(gaussian_source((33, 33), 16, 16, PSF_SIGMA[b])).writeto(root / "psfs" / f"{b}_psf.fits")
    (root / "seds.json").write_text(json.dumps({
        "seds": {"flat_fnu": [dict.fromkeys(BANDS, 1.0)], "red": [{"f115w": 0.1, "f200w": 0.3, "f277w": 0.6, "f444w": 1.0}]},
        "norm": {"flat_fnu": "f444w", "red": "brightest band"}, "mags": {"flat_fnu": [-4.0, -1.0], "red": [-4.5, -1.5]}}))
    keys = "\n".join(f'{b} = "{b}-clear"' for b in BANDS)
    (root / "run.toml").write_text(f"""
name = "mock"
out = "run"
cache = "cache"
seed = 2

[data]
sci = "{root}/mosaics/field-{{key}}_sci.fits"
wht = "{root}/mosaics/field-{{key}}_wht.fits"
psf = "{root}/psfs/{{band}}_psf.fits"
zeropoint = 0.0
region = [10, 8, 400, 384]
match_band = "f444w"
required = ["f200w", "f277w", "f444w"]

[data.bands]
{keys}

[threshold]
p_astro = 0.8
reference = "union_gauss"

[inject]
seds = "seds.json"
mag_step = 0.5
n_positions = 16
window = 64
re_arcsec = 0.0

[[method]]
name = "union_gauss"

[[method]]
name = "union_psf"
kernels = "psf"

[[method]]
name = "bayes_gauss"
combine = "bayes"

[[method]]
name = "stack"
kind = "stack"

[[method]]
name = "chi_pos"
kind = "chi_mean"

[[method]]
name = "chi_mean"
kind = "chi_mean"
positive = false
false_from = "noise"
""")
    return root / "run.toml"


def test_strategy_run_writes_thresholds_injections_and_summary(tmp_path):
    cfg = StrategyConfig.load(write_field(tmp_path))
    assert cfg.out == tmp_path / "run" and cfg.region == (10, 8, 400, 384) and len(cfg.methods) == 6
    run(cfg, "all")
    prep = json.loads((cfg.out / "prepare.json").read_text())
    assert prep["bands"] == list(BANDS) and len(prep["positions"]) == 16
    assert all(abs(k - 1) < 0.05 for k in prep["noise"]["kappa_gauss"].values())        # white noise
    mf, kg = prep["noise"]["matched_rms_factor"], prep["noise"]["kappa_gauss"]
    assert mf["f444w"] == pytest.approx(kg["f444w"], abs=0.02)     # the target band: a delta kernel, kappa only
    assert mf["f115w"] < 0.9                                       # smoothed by its matching kernel
    n_ref = prep["common_false_count"]
    for name, m in prep["methods"].items():
        assert m["pastro"]["n_data"] >= 15, name                                         # most of the 30 sources
        assert m["equal_false"]["n_false"] <= n_ref, name
        assert (cfg.out / "images" / f"{name}.fits").exists() and (cfg.out / "catalogs" / f"{name}_false.fits").exists()
    tab = Table.read(cfg.out / "injections_flat_fnu.ecsv")
    assert set(tab["stack"]) == set(prep["methods"]) and set(tab["rule"]) == {"pastro", "equal_false"}
    assert len(tab) == 16 * 7 * 6 * 2                                                   # positions x mags x methods x rules
    bright, faint = tab[tab["mag"] == tab["mag"].min()], tab[tab["mag"] == tab["mag"].max()]
    assert bright["detected"].mean() > 0.9 and faint["detected"].mean() < 0.5
    res = json.loads((cfg.out / "results.json").read_text())
    m50 = res["m50"]["equal_false"]
    assert set(m50["union_gauss"]) == {"flat_fnu", "red"}
    # 16 positions resolve m50 to about 0.1 mag: the methods agree within 0.5 mag on point sources in white noise
    assert max(abs(m50[n]["flat_fnu"] - m50["union_gauss"]["flat_fnu"]) for n in m50) < 0.5
    assert "| union_gauss |" in (cfg.out / "results.md").read_text()
    again = cut_section({b: (tmp_path / "x", tmp_path / "y") for b in BANDS}, cfg.region, cfg.cache)   # from the cache
    assert again.shape == (384, 400)
    with pytest.raises(ValueError, match="another|holds the cuts"):
        cut_section({b: (tmp_path / "x", tmp_path / "y") for b in BANDS}, (0, 0, 400, 384), cfg.cache)


def test_colored_noise_has_the_requested_autocorrelation():
    rng = np.random.default_rng(1)
    c = np.outer([0.2, 0.6, 0.2], [0.2, 0.6, 0.2])
    rho = np.zeros((13, 13))
    from scipy.signal import fftconvolve
    a = fftconvolve(c, c[::-1, ::-1])
    rho[4:9, 4:9] = a / a.max()
    k = coloring_kernel(rho)
    assert (k ** 2).sum() == pytest.approx(1.0)
    noise = colored_noise(rng, [np.full((700, 700), 2.0, np.float32)], [k])[0]
    assert noise.std() == pytest.approx(2.0, rel=0.02)
    got = pixel_autocorrelation(noise / 2.0, np.ones(noise.shape, bool))
    assert np.abs(got - rho).max() < 0.02


def test_matching_kernels_and_noise_factor():
    psfs = [gaussian_source((41, 41), 20, 20, s) for s in (1.0, 1.7)]
    k = matching_kernels(psfs, 1)
    assert k[1][20, 20] == 1.0 and k[1].sum() == 1.0 and k[0].sum() == pytest.approx(1.0)
    from scipy.signal import fftconvolve
    out = fftconvolve(psfs[0], k[0], mode="same")
    assert np.abs(out - psfs[1]).max() < 0.02 * psfs[1].max()
    from onecat import gaussian_kernel
    assert matched_noise_factor(gaussian_kernel(3.5), k[1], None) == pytest.approx(1.0)
    assert matched_noise_factor(gaussian_kernel(3.5), k[0], None) < 1.0
