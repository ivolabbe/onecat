"""Deblending on injected pairs: SEP (minarea 3, MINERVA), SEP with minarea 1, and the saddle backend.

    PYTHONPATH=<onecat>/src python seg_pairs.py <section dir> <output dir> [n per cell]

The detection map D as in seg_thresh_kron.py (real F444W noise of the central 1024^2 of the UDS n3.0 section, smoothed
with the 4 px detection kernel, unit noise). Pairs: two exponentials (re 0.5 or 2 px, round, F444W STDPSF at 40 mas,
seg_methods.py) at separation 2-16 px, flux ratio 1, 0.3, 0.1, the brighter at peak S/N 10, 30, 100 on D. Singles: one
exponential of re 1, 4, 10 px, q 1 or 0.3, S/N 10-300 (over-splitting). Each backend segments D at T = 4. A pair is
resolved when exactly two objects lie within sep/2 + 2 px of the pair's center region and each source has an object
within max(1.5, sep/2) px; a single is split when more than one object lies within 2 re + 4 px of it. Objects already
in the window without the injection (real neighbors, noise peaks; within 2 px) are not counted.
Writes pairs.ecsv, singles.ecsv and summary.json.
"""
from __future__ import annotations

import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.signal import fftconvolve
from seg_methods import T_DET, prepare
from seg_thresh_kron import HALF

BACKENDS = {"sep_minarea3": {}, "sep_minarea1": {"minarea": 1}, "saddle": {"backend": "saddle"}}
SEPS = [2, 3, 4, 6, 8, 12, 16]
RATIOS = [1.0, 0.3, 0.1]
SNR_PAIR = [10, 30, 100]
RE_PAIR = [0.5, 2.0]
SINGLE = [(re, q, s) for re in (1.0, 4.0, 10.0) for q in (1.0, 0.3) for s in (10, 30, 100, 300)]
log = logging.getLogger("seg_pairs")
_G: dict = {}


def _init(section: str) -> None:
    _G.update(prepare(Path(section)))


def _objects(d: np.ndarray) -> dict[str, np.ndarray]:
    from onecat import SegmentConfig
    from onecat.segment import segment

    out = {}
    for name, kw in BACKENDS.items():
        o = segment(d, T_DET, SegmentConfig(**kw)).objects
        out[name] = np.column_stack([np.asarray(o["x"], float), np.asarray(o["y"], float)]) if len(o) else np.zeros((0, 2))
    return out


def _new_objects(d: np.ndarray, d0: np.ndarray) -> dict[str, np.ndarray]:
    """Per backend, the objects of d that are not in the window without the injection d0 (none of d0's objects within
    2 px): the injection's own detections, not the real neighbors and noise peaks already there."""
    with_inj, without = _objects(d), _objects(d0)
    out = {}
    for name, xy in with_inj.items():
        old = without[name]
        keep = np.ones(len(xy), bool)
        for k, (x, y) in enumerate(xy):
            keep[k] = not (len(old) and np.min(np.hypot(old[:, 0] - x, old[:, 1] - y)) <= 2.0)
        out[name] = xy[keep]
    return out


def _render(sources: list[tuple[float, float, float, float, float]], x0: float, y0: float) -> tuple[np.ndarray, int, int]:
    """D in the window around (x0, y0) with the sources (dx, dy, re, q, unit-peak scale on D) added."""
    from onecat.inject.render import render_source

    ix, iy, n = int(x0), int(y0), 2 * HALF + 1
    img = _G["sci"][iy - HALF:iy + HALF + 1, ix - HALF:ix + HALF + 1].copy()
    for dx, dy, re, q, snr in sources:
        src = render_source(_G["psf"], (n, n), HALF + x0 - ix + dx, HALF + y0 - iy + dy, re, 1.0, q, 0.6)
        sd = fftconvolve(src, _G["kernel"], mode="same") / _G["sigmap"][iy - HALF:iy + HALF + 1, ix - HALF:ix + HALF + 1]
        img += src * snr / sd.max()
    return fftconvolve(img, _G["kernel"], mode="same") / _G["sigmap"][iy - HALF:iy + HALF + 1, ix - HALF:ix + HALF + 1], ix, iy


def _empty(x0: float, y0: float) -> np.ndarray:
    ix, iy = int(x0), int(y0)
    img = _G["sci"][iy - HALF:iy + HALF + 1, ix - HALF:ix + HALF + 1]
    return fftconvolve(img, _G["kernel"], mode="same") / _G["sigmap"][iy - HALF:iy + HALF + 1, ix - HALF:ix + HALF + 1]


def pair(job: tuple) -> list[dict]:
    i, x0, y0, sep, ratio, snr, re = job
    d, ix, iy = _render([(-sep / 2, 0, re, 1.0, snr), (sep / 2, 0, re, 1.0, snr * ratio)], x0, y0)
    c = np.array([HALF + x0 - ix, HALF + y0 - iy])
    p1, p2 = c + [-sep / 2, 0], c + [sep / 2, 0]
    rows = []
    for name, xy in _new_objects(d, _empty(x0, y0)).items():
        near = np.hypot(*(xy - c).T) <= sep / 2 + 2 + 2 * re
        r = max(1.5, sep / 2)
        hit1 = bool(np.any(np.hypot(*(xy - p1).T) <= r))
        hit2 = bool(np.any(np.hypot(*(xy - p2).T) <= r))
        rows.append({"i": i, "sep": sep, "ratio": ratio, "snr": snr, "re": re, "backend": name, "n_near": int(near.sum()),
                         "resolved": bool(near.sum() == 2 and hit1 and hit2), "primary_found": hit1})
    return rows


def single(job: tuple) -> list[dict]:
    i, x0, y0, re, q, snr = job
    d, ix, iy = _render([(0.0, 0.0, re, q, snr)], x0, y0)
    c = np.array([HALF + x0 - ix, HALF + y0 - iy])
    rows = []
    for name, xy in _new_objects(d, _empty(x0, y0)).items():
        n = int((np.hypot(*(xy - c).T) <= 2 * re + 4).sum())
        rows.append({"i": i, "re": re, "q": q, "snr": snr, "backend": name, "n_near": n, "split": n > 1, "found": n >= 1})
    return rows


def main() -> None:
    section, out = Path(sys.argv[1]), Path(sys.argv[2])
    per = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "seg_pairs.log", mode="w")])
    from onecat import SegmentConfig
    from onecat.inject.design import empty_positions
    from onecat.segment import segment

    prep = prepare(section)
    wht = prep["wht"]
    seg = segment(prep["d"], T_DET, SegmentConfig())
    rng = np.random.default_rng(5)
    pcells = [(s, r, n, e) for s in SEPS for r in RATIOS for n in SNR_PAIR for e in RE_PAIR]
    pos = empty_positions(rng, seg.segmap, wht > 0, per * (len(pcells) + len(SINGLE)), margin=HALF + 2, min_dist=12.0)
    pjobs = [(k, *pos[k], *cell) for k, cell in enumerate(c for c in pcells for _ in range(per))]
    sjobs = [(k, *pos[len(pjobs) + k], *cell) for k, cell in enumerate(c for c in SINGLE for _ in range(per))]
    with ProcessPoolExecutor(6, initializer=_init, initargs=(str(section),)) as pool:
        pt = Table(rows=[r for rs in pool.map(pair, pjobs, chunksize=16) for r in rs])
        st = Table(rows=[r for rs in pool.map(single, sjobs, chunksize=8) for r in rs])
    pt.write(out / "pairs.ecsv", overwrite=True)
    st.write(out / "singles.ecsv", overwrite=True)
    res = {"pairs": {}, "singles": {}}
    for b in BACKENDS:
        p = pt[pt["backend"] == b]
        res["pairs"][b] = {f"ratio {r:g}": {f"sep {s}": round(float(np.mean(p["resolved"][(p["sep"] == s) & (p["ratio"] == r)])), 3)
                                            for s in SEPS} for r in RATIOS}
        res["pairs"][b]["resolved_all"] = round(float(np.mean(p["resolved"])), 3)
        s = st[st["backend"] == b]
        res["singles"][b] = {"split_fraction": round(float(np.mean(s["split"])), 4),
                             "split_by_re": {f"{re:g}": round(float(np.mean(s["split"][s["re"] == re])), 3) for re in (1.0, 4.0, 10.0)},
                             "split_by_snr": {f"{v}": round(float(np.mean(s["split"][s["snr"] == v])), 3) for v in (10, 30, 100, 300)}}
        log.info("%s: pairs resolved %.3f; singles split %.4f", b, res["pairs"][b]["resolved_all"], res["singles"][b]["split_fraction"])
    (out / "summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
