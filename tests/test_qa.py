"""Smoke tests of the catalog quality tests: per-source statistics separate real sources from noise, the equal-count
comparison cuts catalogs to one size, and the report writes its figure, stamp pages and numbers."""
import json

import numpy as np
import pytest
from astropy.table import Table

from onecat import default_bank, make_catalog
from onecat.qa import compare, equal_count, near_limit, qa_report, quality_summary, source_stats

from conftest import BANDS, mock_bands

pytest.importorskip("matplotlib")


def fake_catalog(rng, n_real, n_noise, n_bands=20):
    """Real sources: det_snr uniform in 5-20, every band at det_snr / sqrt(n_bands) (stack S/N = det_snr); noise entries
    near the limit (det_snr 5-6.5) with fluxes drawn around zero. Errors 1."""
    det = np.r_[rng.uniform(5, 20, n_real), rng.uniform(5, 6.5, n_noise)]
    mean = np.r_[det[:n_real] / np.sqrt(n_bands), np.zeros(n_noise)]
    f = rng.normal(mean[:, None], 1, (n_real + n_noise, n_bands))
    cat = Table({"id": np.arange(1, n_real + n_noise + 1), "det_snr": det})
    for j in range(n_bands):
        cat[f"f_b{j}"], cat[f"e_b{j}"] = f[:, j], np.ones(n_real + n_noise)
    return cat


def test_statistics_separate_real_sources_from_noise():
    rng = np.random.default_rng(1)
    s = source_stats(fake_catalog(rng, 500, 500))
    real, noise = s[:500], s[500:]
    assert np.median(real["stack_snr"]) == pytest.approx(12.5, abs=1.0)
    assert np.std(noise["stack_snr"]) == pytest.approx(1.0, abs=0.1)
    assert np.mean(noise["neg_frac"]) == pytest.approx(0.5, abs=0.03)
    q = quality_summary(s)
    assert q["n_sources"] == 1000
    assert q["stack_snr_lt_2_pct"] == pytest.approx(50 * 0.977, abs=1.5)     # P(N(0,1) < 2) of the noise half
    assert q["neg_bands_ge_40pct_pct"] == pytest.approx(50 * 0.87, abs=3)    # binomial(20, 0.5) >= 8 of the noise half


def test_equal_count_and_compare():
    """Same field, two catalogs of 510 entries: one all real, one with 200 noise entries near the limit. At equal count
    the faintest 100 of the second are mostly noise, of the first all real."""
    rng = np.random.default_rng(2)
    clean, junky = fake_catalog(rng, 510, 0), fake_catalog(rng, 310, 200)
    ranks = {"clean": "det_snr", "junky": "det_snr"}
    cut = equal_count({"clean": clean, "junky": junky}, ranks)
    assert len(cut["clean"]) == len(cut["junky"]) == 510
    assert len(near_limit(cut["junky"], 100)) == 100
    tab = compare({"clean": clean, "junky": junky}, ranks, n=100)
    faint = {r["catalog"]: r for r in tab if r["sample"].startswith("faintest")}
    assert faint["junky"]["stack_snr_lt_2_pct"] > 60 and faint["clean"]["stack_snr_lt_2_pct"] < 5


def test_report_writes_figure_stamps_and_numbers(tmp_path):
    rng = np.random.default_rng(3)
    pos = rng.uniform(30, 270, (12, 2))
    bands, _ = mock_bands(rng, (300, 300), sources=[(x, y, [20.0] * len(BANDS)) for x, y in pos])
    run = make_catalog(bands, default_bank(list(BANDS)))
    other = run.catalog.copy()
    res = qa_report(bands, run.det.g, run.segmap, run.catalog, tmp_path, run.det.noise, n=25,
                    others={"copy": (other, "det_snr")}, min_bands=5)
    assert (tmp_path / "qa_stats.png").exists() and (tmp_path / "qa.json").exists()
    assert res["stamp_pages"] and all((tmp_path / p).exists() for p in res["stamp_pages"])
    saved = json.loads((tmp_path / "qa.json").read_text())
    assert saved["all"]["n_sources"] == len(run.catalog) and len(saved["equal_count"]) == 4
