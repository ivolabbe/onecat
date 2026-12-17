"""Fixed circular aperture fluxes at each segment method's centroid: does segment growth move the position enough to
cost small sources flux?

    PYTHONPATH=<onecat>/src:<onecat>/validation python seg_apertures.py <section dir> <output dir> [n per cell]

Same detection map, PSF and methods as seg_methods.py (real F444W noise of a UDS n3.0 section, by default the 4096^2, F444W STDPSF at 40
mas, T = 4). Sersic sources (n 1, 2, 4) of S/N 5-300 (peak of D), re 0.1-4 px, q 1 or 0.4, at empty positions. For each
method: x, y of its segment (value-weighted moments, as the catalog's), and the flux in circular apertures of 0.16,
0.24, 0.32, 0.48 arcsec diameter (4, 6, 8, 12 px; sep.sum_circle, exact overlap) at that position, over the flux in
the same aperture at the true position in the same noisy image: the centroid error alone, 1 for a perfect position.
Also the same ratio for the peak pixel (xpeak, ypeak) and for a centroid refined in a 2 px Gaussian window on D
(sep.winpos-like, one iteration) as references.
Writes apertures.ecsv and summary.json.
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
from seg_methods import METHODS, T_DET, prepare, segmentations

HALF = 60
DIAMS = (4.0, 6.0, 8.0, 12.0)                 # px (0.16, 0.24, 0.32, 0.48 arcsec)
SNR = (5, 7, 10, 20, 50, 300)
RE = (0.1, 0.5, 1.0, 2.0, 4.0)
Q = (1.0, 0.4)
N_SERSIC = (1.0, 2.0, 4.0)
log = logging.getLogger("seg_apertures")
_G: dict = {}


def _init(section: str) -> None:
    _G.update(prepare(Path(section)))


def apflux(img: np.ndarray, x: float, y: float, diam: float) -> float:
    import sep

    f, _, _ = sep.sum_circle(np.ascontiguousarray(img, np.float64), np.array([x]), np.array([y]), diam / 2, subpix=0)
    return float(f[0])


def winpos(d: np.ndarray, x: float, y: float, sig: float = 2.0) -> tuple[float, float]:
    """One step of a Gaussian-windowed centroid on D around (x, y) (sigma sig px, 3 sigma box)."""
    r = int(3 * sig) + 1
    iy, ix = round(y), round(x)
    yy, xx = np.mgrid[iy - r:iy + r + 1, ix - r:ix + r + 1]
    w = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig**2)) * d[iy - r:iy + r + 1, ix - r:ix + r + 1]
    return float((w * xx).sum() / w.sum()), float((w * yy).sum() / w.sum())


def one(job: tuple) -> list[dict]:
    from onecat import SegmentConfig
    from onecat.inject.render import render_source
    from onecat.segment import segment

    i, x0, y0, snr, re, q, sersic, theta = job
    ix, iy, n = int(x0), int(y0), 2 * HALF + 1
    xs, ys = HALF + x0 - ix, HALF + y0 - iy
    src = render_source(_G["psf"], (n, n), xs, ys, re, sersic, q, theta)
    flux = snr / (fftconvolve(src, _G["kernel"], mode="same") / _G["sigmap"][iy - HALF:iy + HALF + 1, ix - HALF:ix + HALF + 1]).max()
    img = _G["sci"][iy - HALF:iy + HALF + 1, ix - HALF:ix + HALF + 1] + flux * src
    d = fftconvolve(img, _G["kernel"], mode="same") / _G["sigmap"][iy - HALF:iy + HALF + 1, ix - HALF:ix + HALF + 1]
    seg = segment(d, T_DET, SegmentConfig())
    lab = int(seg.segmap[round(ys), round(xs)])
    if lab == 0 and len(seg):
        dd = np.hypot(np.asarray(seg.objects["x"]) - xs, np.asarray(seg.objects["y"]) - ys)
        j = int(np.argmin(dd))
        lab = j + 1 if dd[j] <= 3 + re else 0
    if lab == 0:
        return [{"i": i, "snr": snr, "re": re, "q": q, "n": sersic, "method": "det", "detected": False}]
    ref = {dm: apflux(img, xs, ys, dm) for dm in DIAMS}
    positions = {m: (float(s.objects["x"][lab - 1]), float(s.objects["y"][lab - 1]))
                 for m, s in segmentations(d, seg, _G["acf"], _G["profile"]).items()}
    o = seg.objects[lab - 1]
    positions["peak"] = (float(o["xpeak"]), float(o["ypeak"]))
    positions["winpos"] = winpos(d, *positions["det"])
    rows = []
    for m, (x, y) in positions.items():
        row = {"i": i, "snr": snr, "re": re, "q": q, "n": sersic, "method": m, "detected": True, "x_err": float(np.hypot(x - xs, y - ys))}
        for dm in DIAMS:
            row[f"r{dm:g}"] = apflux(img, x, y, dm) / ref[dm]       # centroid error alone
            row[f"t{dm:g}"] = ref[dm] / apflux(flux * src, xs, ys, dm)   # noise at the true position (reference)
        rows.append(row)
    return rows


def main() -> None:
    from onecat import SegmentConfig
    from onecat.inject.design import empty_positions
    from onecat.segment import segment

    section, out = Path(sys.argv[1]), Path(sys.argv[2])
    per = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "seg_apertures.log", mode="w")])
    prep = prepare(section)
    seg = segment(prep["d"], T_DET, SegmentConfig())
    rng = np.random.default_rng(17)
    cells = [(s, r, q, ns) for s in SNR for r in RE for q in Q for ns in N_SERSIC]
    pos = empty_positions(rng, seg.segmap, prep["wht"] > 0, per * len(cells), margin=HALF + 2, min_dist=6.0)
    jobs = [(k, pos[k, 0] + rng.uniform(-0.5, 0.5), pos[k, 1] + rng.uniform(-0.5, 0.5), *c, rng.uniform(0, np.pi))
            for k, c in enumerate(c for c in cells for _ in range(per))]
    with ProcessPoolExecutor(6, initializer=_init, initargs=(str(section),)) as pool:
        tab = Table(rows=[r for rs in pool.map(one, jobs, chunksize=16) for r in rs])
    tab.write(out / "apertures.ecsv", overwrite=True)
    t = tab[tab["detected"]]
    res = {"n_injections": len(jobs), "diams_px": DIAMS, "methods": {}}
    for m in (*METHODS, "peak", "winpos"):
        u = t[t["method"] == m]
        res["methods"][m] = {
            "median_x_err_px": {f"snr {s}": round(float(np.median(u["x_err"][u["snr"] == s])), 3) for s in SNR},
            **{f"d{dm:g}": {f"snr {s}": {"median": round(float(np.median(u[f"r{dm:g}"][u["snr"] == s])), 4),
                                         "p10": round(float(np.percentile(u[f"r{dm:g}"][u["snr"] == s], 10)), 4)}
                            for s in SNR} for dm in DIAMS}}
        log.info("%-10s centroid error (px) by S/N %s; 0.16\" aperture median ratio %s", m,
                 [res["methods"][m]["median_x_err_px"][f"snr {s}"] for s in SNR],
                 [res["methods"][m]["d4"][f"snr {s}"]["median"] for s in SNR])
    (out / "summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
