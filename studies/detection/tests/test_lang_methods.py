"""v22 exact-filter methods of the injection driver (lang_methods.py) on a synthetic 19-band section."""
from __future__ import annotations

import json

import numpy as np
import study_env  # noqa: F401  (study paths on sys.path)
from study_env import STUDY


def _section(n: int = 320, seed: int = 0):
    rng = np.random.default_rng(seed)
    bank = json.loads((STUDY / "runs/v19_bank.json").read_text())
    bands = ["f435w", "f606w", "f814w", "f090w", "f115w", "f140m", "f150w", "f162m", "f182m", "f200w", "f210m",
             "f250m", "f277w", "f300m", "f356w", "f360m", "f410m", "f444w", "f460m"]
    rms = [np.full((n, n), v, np.float32) for v in rng.uniform(0.5, 1.5, len(bands))]
    rms[0][:, : n // 4] = np.inf                                   # partial coverage in one band
    scis = [np.where(np.isfinite(r), rng.standard_normal((n, n)) * np.where(np.isfinite(r), r, 0), 0).astype(np.float32)
            for r in rms]
    y, x = np.mgrid[-12:13, -12:13]
    prof = {}
    for i, b in enumerate(bands):
        s = 1.0 + 0.08 * i
        p = np.exp(-0.5 * (x * x + y * y) / s ** 2)
        prof[b] = p / p.sum()
        scis[i][150 - 12:150 + 13, 200 - 12:200 + 13] += 60.0 * prof[b]
    return scis, rms, np.array(bank["weights"], float), bank["names"], bands, prof


def test_lang_setup_images_and_window():
    import lang_methods as lm
    scis, rms, w, names, bands, prof = _section()
    lg = lm.setup(scis, rms, w, names, bands, prof, sky=None, draws=60)
    assert np.isclose(lg["prior"].sum(), 1.0)
    assert np.isclose(sum(p for n, p in zip(names, lg["prior"]) if n.startswith("line_")), lm.LINE_SHARE)
    full = lm.images(scis, rms, lg)
    assert set(full) == set(lm.METHODS)
    for m, g in full.items():
        assert np.isfinite(g).all() and g[150, 200] > 8, m
        assert abs(np.median(g[200:, :100])) < 0.6, m              # noise region near zero
    win = (slice(150 - 64, 150 + 64), slice(200 - 64, 200 + 64))
    part = lm.images([s[win] for s in scis], [r[win] for r in rms], lg)
    inner = (slice(20, -20), slice(20, -20))
    for m in lm.METHODS:
        assert np.allclose(part[m][inner], full[m][win][inner], atol=1e-4), m
    assert json.dumps(lm.summary(lg))
