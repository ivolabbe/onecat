"""Segments as neighbor masks (Kron) and as template footprints (template fitting): detection, grown, or a model.

    PYTHONPATH=<onecat>/src:<onecat>/validation python seg_uses.py <section dir> <output dir> [n per cell] [masks,templates]

Same detection map as seg_thresh_kron.py: real F444W noise of a UDS n3.0 section (the whole 4096^2), smoothed with
the 4 px detection kernel, unit noise; exponential sources with the F444W STDPSF at 40 mas (seg_methods.py); SEP at T = 4.

masks       A target (S/N 5-100, re 0.5-5 px) with a neighbor (S/N 30 or 300, re 2 or 8 px) at 6-16 px in 2 px steps, then 24-48 px. Kron flux of
            the target (aperpy's rule, shape from its detection segment) over its true flux, with the neighbor
              none        not masked
              det, g3, g2, g1.5   masked by the detection segments, or by segments grown to 3, 2, 1.5 sigma
              model_fit   subtracted: an exponential fitted to the neighbor (centre, q, angle from its segment moments,
                          re from a grid, amplitude by least squares over its segment), then no mask on it
              model_true  the true neighbor subtracted (the limit of a perfect model)
templates   A low-resolution band on the same grid (Gaussian PSF FWHM 6.5 px, MIRI F770W-like; white noise for a target
            S/N of 5, 20 or 100 for a point source), same SED. Target alone or with a neighbor (S/N 100, re 4 px) at 6-24
            px. Templates of target and neighbor are fitted jointly by linear least squares; the template is the
            high-resolution image inside the footprint convolved to the low resolution, so the fitted coefficient is
            the color (low / high) of the source, 1 for the truth. Footprints: det, g3, g2, g1.5 (the image inside the
            segment), model_fit (the fitted exponential, noiseless), model_true (the true source).
Writes masks.ecsv, templates.ecsv and summary.json.
"""
from __future__ import annotations

import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.table import Table
from psf40 import fwhm
from scipy.signal import fftconvolve
from seg_methods import T_DET, gaussian, prepare, segmentations
from seg_thresh_kron import HALF, kron_flux, moments

SEG_METHODS = ("det", "g3", "g2", "g1.5", "rings3", "rings", "psf_rings")
RE_GRID = np.array([0.3, 0.6, 1.0, 1.5, 2.2, 3.2, 4.5, 6.5, 9.0, 13.0])
LO_FWHM = 6.5
log = logging.getLogger("seg_uses")
_G: dict = {}


def _init(section: str) -> None:
    _G.update(prepare(Path(section)))
    # the low-resolution PSF: the F444W PSF convolved with a Gaussian to a total FWHM of about LO_FWHM
    _G["k_lo"] = gaussian(np.sqrt(LO_FWHM**2 - fwhm(_G["psf"]) ** 2), 20)


def _src(x: float, y: float, re: float, q: float = 1.0, theta: float = 0.0, sersic: float = 1.0) -> np.ndarray:
    from onecat.inject.render import render_source

    n = 2 * HALF + 1
    return render_source(_G["psf"], (n, n), x, y, re, sersic, q, theta)


APER = (4.0, 8.0)          # px: 0.16 and 0.32 arcsec diameters
MASK_SEPS = (6, 8, 10, 12, 14, 16, 24, 32, 40, 48)   # px: 2 px steps where blending matters, 8 px beyond


def ap_sep(img, x, y, diam, segmap=None, seg_id=None) -> float:
    """SEP's circular aperture; with segmap, other segments' pixels are dropped and the sum is rescaled by the area."""
    import sep

    kw = {} if segmap is None else {"segmap": np.ascontiguousarray(segmap, np.int32), "seg_id": np.array([seg_id])}
    f, _, _ = sep.sum_circle(np.ascontiguousarray(img, np.float64), np.array([x]), np.array([y]), diam / 2,
                             subpix=0, **kw)
    return float(f[0])


def ap_mirror(img, x, y, diam, segmap, seg_id) -> float:
    """SExtractor's MASK_TYPE CORRECT: a pixel of another segment is replaced by the pixel point-reflected through the
    centre (2 c - p), or by 0 when that one is masked too; then a plain circular aperture."""
    r = int(np.ceil(diam / 2)) + 2
    iy, ix = round(y), round(x)
    sl = (slice(iy - r, iy + r + 1), slice(ix - r, ix + r + 1))
    sub = np.array(img[sl], np.float64)
    other = (segmap[sl] > 0) & (segmap[sl] != seg_id)
    yy, xx = np.mgrid[iy - r:iy + r + 1, ix - r:ix + r + 1]
    my = np.clip(np.rint(2 * y - yy).astype(int), 0, img.shape[0] - 1)
    mx = np.clip(np.rint(2 * x - xx).astype(int), 0, img.shape[1] - 1)
    mir_ok = ~((segmap[my, mx] > 0) & (segmap[my, mx] != seg_id))
    sub[other] = np.where(mir_ok[other], img[my, mx][other], 0.0)
    out = np.array(img, np.float64)
    out[sl] = sub
    return ap_sep(out, x, y, diam)


def _peak_scale(src: np.ndarray, snr: float) -> float:
    return snr / (fftconvolve(src, _G["kernel"], mode="same") / _G["win_sigma"]).max()


def _label(segmap: np.ndarray, objects, x: float, y: float, r: float) -> int:
    lab = int(segmap[round(y), round(x)])
    if lab == 0 and len(objects):
        d = np.hypot(np.asarray(objects["x"]) - x, np.asarray(objects["y"]) - y)
        j = int(np.argmin(d))
        lab = j + 1 if d[j] <= r else 0
    return lab


def fit_exponential(img: np.ndarray, mask: np.ndarray, d: np.ndarray) -> np.ndarray:
    """An exponential fitted to img over mask: centre, q and angle from the moments of d over mask, re from RE_GRID by
    chi^2, amplitude by least squares. Returns the model (noiseless, whole window)."""
    x, y, a, b, th = moments(np.clip(d, 0, None), mask)
    q = float(np.clip(b / a if a > 0 else 1.0, 0.1, 1.0))
    best, model = np.inf, None
    v = img[mask]
    for re in RE_GRID:
        m = _src(x, y, re, q, th)
        mv = m[mask]
        amp = float(mv @ v / (mv @ mv))
        chi = float(((v - amp * mv) ** 2).sum())
        if chi < best:
            best, model = chi, amp * m
    return model


def _scene(x0, y0, srcs):
    """Image and detection map of the window around (x0, y0) with the sources (flux, unit image) added."""
    ix, iy = int(x0), int(y0)
    img = _G["sci"][iy - HALF:iy + HALF + 1, ix - HALF:ix + HALF + 1].copy()
    _G["win_sigma"] = _G["sigmap"][iy - HALF:iy + HALF + 1, ix - HALF:ix + HALF + 1]
    for f, s in srcs:
        img += f * s
    return img, fftconvolve(img, _G["kernel"], mode="same") / _G["win_sigma"]


def masks_job(job: tuple) -> dict:
    from onecat import SegmentConfig
    from onecat.segment import segment

    i, x0, y0, snr_t, re_t, snr_n, re_n, sep, sersic, phi = job
    ix0, iy0 = int(x0), int(y0)
    _G["win_sigma"] = _G["sigmap"][iy0 - HALF:iy0 + HALF + 1, ix0 - HALF:ix0 + HALF + 1]   # local noise first
    c = HALF + (x0 - int(x0)), HALF + (y0 - int(y0))
    xn, yn = c[0] + sep * np.cos(phi), c[1] + sep * np.sin(phi)
    st, sn = _src(*c, re_t, sersic=sersic), _src(xn, yn, re_n, sersic=sersic)
    ft, fn = _peak_scale(st, snr_t), _peak_scale(sn, snr_n)
    img, d = _scene(x0, y0, [(ft, st), (fn, sn)])
    seg = segment(d, T_DET, SegmentConfig())
    lt = _label(seg.segmap, seg.objects, *c, 3 + re_t)
    ln = _label(seg.segmap, seg.objects, xn, yn, 3 + re_n)
    row = {"i": i, "snr_t": snr_t, "re_t": re_t, "snr_n": snr_n, "re_n": re_n, "sep": sep, "n": sersic, "found": lt > 0,
               "separate": lt > 0 and ln > 0 and lt != ln}
    if not row["separate"]:
        return row
    o = seg.objects[lt - 1]
    x, y, a, b, th = (float(o[k]) for k in ("x", "y", "a", "b", "theta"))
    # the same target without the neighbor, same noise, same ellipse: the reference for the neighbor's effect
    row["alone"] = kron_flux(img - fn * sn, x, y, a, b, th, np.where(seg.segmap == ln, 0, seg.segmap), lt)[0] / ft
    row["none"] = kron_flux(img, x, y, a, b, th)[0] / ft
    row["det"] = kron_flux(img, x, y, a, b, th, seg.segmap, lt)[0] / ft
    segs = {"det": seg, **segmentations(d, seg, _G["acf"], _G["profile"], SEG_METHODS[1:])}
    for m, s in segs.items():
        if m != "det":
            row[m] = kron_flux(img, x, y, a, b, th, s.segmap, lt)[0] / ft
    no_n = np.where(seg.segmap == ln, 0, seg.segmap)
    model = fit_exponential(img, seg.segmap == ln, d)
    row["model_fit"] = kron_flux(img - model, x, y, a, b, th, no_n, lt)[0] / ft
    row["model_true"] = kron_flux(img - fn * sn, x, y, a, b, th, no_n, lt)[0] / ft
    row["model_fit_flux_n"] = float(model.sum() / fn)
    # circular apertures at the target's detection centroid, the neighbor masked or subtracted
    for dm in APER:
        k = f"ap{dm:g}_"
        row[k + "alone"] = ap_sep(img - fn * sn, x, y, dm, no_n, lt) / ft
        row[k + "none"] = ap_sep(img, x, y, dm) / ft
        for m, s in segs.items():
            row[k + m] = ap_sep(img, x, y, dm, s.segmap, lt) / ft
        for m in ("det", "rings"):
            row[k + m + "_mirror"] = ap_mirror(img, x, y, dm, segs[m].segmap, lt) / ft
        row[k + "model_fit"] = ap_sep(img - model, x, y, dm, no_n, lt) / ft
    return row


def templates_job(job: tuple) -> dict:
    from onecat import SegmentConfig
    from onecat.segment import segment

    i, x0, y0, snr_t, re_t, sep, snr_lo, sersic, seed = job
    ix0, iy0 = int(x0), int(y0)
    _G["win_sigma"] = _G["sigmap"][iy0 - HALF:iy0 + HALF + 1, ix0 - HALF:ix0 + HALF + 1]   # local noise first
    rng = np.random.default_rng(seed)
    c = HALF + (x0 - int(x0)), HALF + (y0 - int(y0))
    st = _src(*c, re_t, sersic=sersic)
    ft = _peak_scale(st, snr_t)
    srcs = [(ft, st)]
    if sep > 0:
        phi = rng.uniform(0, 2 * np.pi)
        xn, yn = c[0] + sep * np.cos(phi), c[1] + sep * np.sin(phi)
        sn = _src(xn, yn, 4.0, sersic=sersic)
        srcs.append((_peak_scale(sn, 100.0), sn))
    img, d = _scene(x0, y0, srcs)
    k = _G["k_lo"]
    sig_lo = ft / (snr_lo * np.sqrt(4 * np.pi) * LO_FWHM / 2.3548)
    lo = sum(fftconvolve(f * s, k, mode="same") for f, s in srcs) + rng.normal(0, sig_lo, img.shape)
    seg = segment(d, T_DET, SegmentConfig())
    labs = [_label(seg.segmap, seg.objects, *c, 3 + re_t)]
    if sep > 0:
        labs.append(_label(seg.segmap, seg.objects, xn, yn, 7.0))
    row = {"i": i, "snr_t": snr_t, "re_t": re_t, "sep": sep, "snr_lo": snr_lo, "n": sersic, "found": labs[0] > 0,
               "separate": all(lab > 0 for lab in labs) and len(set(labs)) == len(labs)}
    if not row["separate"]:
        return row
    segs = {m: s.segmap for m, s in segmentations(d, seg, _G["acf"], _G["profile"], SEG_METHODS).items()}

    def fit(templates: list[np.ndarray]) -> float:
        a = np.stack([fftconvolve(t, k, mode="same").ravel() for t in templates], axis=1)
        coef, *_ = np.linalg.lstsq(a, lo.ravel(), rcond=None)
        return float(coef[0])

    for name, sm in segs.items():
        # the image inside the footprint, divided by its sum: the coefficient is low / high in that footprint
        ts = [img * (sm == lab) / (img * (sm == lab)).sum() for lab in labs]
        row[name] = fit(ts) / (img * (sm == labs[0])).sum()
    models = [fit_exponential(img, seg.segmap == lab, d) for lab in labs]
    row["model_fit"] = fit([m / m.sum() for m in models]) / models[0].sum()
    row["model_true"] = fit([s for _, s in srcs]) / ft
    return row


def summarize(tab: Table, methods: list[str], keys: list[str]) -> dict:
    t = tab[tab["separate"]]
    if "alone" in t.colnames:                               # masks: the neighbor's effect, f - f_alone (0 is right)
        t = t.copy()
        for m in methods:
            t[m] = np.asarray(t[m], float) - np.asarray(t["alone"], float) + 1.0
    out = {"n": len(tab), "n_separate": len(t), "methods": {}}
    for m in methods:
        v = np.asarray(t[m], float)
        out["methods"][m] = {"median": round(float(np.median(v)), 4),
                             "nmad": round(float(1.4826 * np.median(np.abs(v - np.median(v)))), 4),
                             "rms_err": round(float(np.sqrt(np.mean((v - 1) ** 2))), 4),
                             "frac_off_10pct": round(float(np.mean(np.abs(v - 1) > 0.1)), 4)}
        for key in keys:
            out["methods"][m][f"median_by_{key}"] = {f"{u:g}": round(float(np.median(v[t[key] == u])), 4)
                                                      for u in sorted(set(t[key]))}
    return out


def summarize_ap(tab: Table, dm: float) -> dict:
    """Aperture fluxes with the neighbor masked: (f - f_alone) / f_true, median and NMAD, overall and by separation."""
    t = tab[tab["separate"]]
    k = f"ap{dm:g}_"
    out = {}
    for m in ("none", *SEG_METHODS, "det_mirror", "rings_mirror", "model_fit"):
        v = np.asarray(t[k + m], float) - np.asarray(t[k + "alone"], float)
        out[m] = {"median": round(float(np.median(v)), 4),
                  "nmad": round(float(1.4826 * np.median(np.abs(v - np.median(v)))), 4),
                  "median_by_sep": {f"{s:g}": round(float(np.median(v[t["sep"] == s])), 4) for s in sorted(set(t["sep"]))},
                  "nmad_by_sep": {f"{s:g}": round(float(1.4826 * np.median(np.abs(v[t["sep"] == s] - np.median(v[t["sep"] == s])))), 4)
                                  for s in sorted(set(t["sep"]))}}
    return out


def main() -> None:
    section, out = Path(sys.argv[1]), Path(sys.argv[2])
    per = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    parts = sys.argv[4].split(",") if len(sys.argv) > 4 else ["masks", "templates"]   # e.g. "masks"
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "seg_uses.log", mode="w")])
    from onecat import SegmentConfig
    from onecat.inject.design import empty_positions
    from onecat.segment import segment

    prep = prepare(section)
    wht, sigma_k = prep["wht"], prep["sigma_k"]
    log.info("section %s: %s px, median kernel-scale sigma %.4g, noise correlation area %.1f px", section.name,
             wht.shape, sigma_k, prep["acf"].sum())
    seg = segment(prep["d"], T_DET, SegmentConfig())
    rng = np.random.default_rng(9)
    mcells = [(s, r, sn, rn, sp, ns) for s in (5, 10, 30, 100) for r in (0.5, 2.0, 5.0) for sn in (30, 300)
              for rn in (2.0, 8.0) for sp in MASK_SEPS for ns in (1.0, 2.0, 4.0)]
    tcells = [(s, r, sp, sl, ns) for s in (5, 10, 30, 100) for r in (0.5, 2.0, 5.0) for sp in (0, 8, 16, 24, 32)
              for sl in (5, 20, 100) for ns in (1.0, 2.0, 4.0)]
    n_m, n_t = per * len(mcells), per * len(tcells)
    pos = empty_positions(rng, seg.segmap, wht > 0, n_m + n_t, margin=HALF + 2, min_dist=6.0)
    pos = pos + rng.uniform(-0.5, 0.5, pos.shape)
    mjobs = [(k, *pos[k], *cell, rng.uniform(0, 2 * np.pi)) for k, cell in enumerate(c for c in mcells for _ in range(per))]
    tjobs = [(k, *pos[n_m + k], *cell, 1000 + k) for k, cell in enumerate(c for c in tcells for _ in range(per))]
    res = {"sigma_k": sigma_k}
    with ProcessPoolExecutor(6, initializer=_init, initargs=(str(section),)) as pool:
        if "masks" in parts:
            mt = Table(rows=list(pool.map(masks_job, mjobs, chunksize=8)))
            log.info("masks: %d injections", len(mt))
            mt.write(out / "masks.ecsv", overwrite=True)
            res["masks"] = summarize(mt, ["none", *SEG_METHODS, "model_fit", "model_true"],
                                     ["sep", "snr_t", "re_t", "snr_n", "re_n", "n"])
            res.update({f"apertures_{dm:g}px": summarize_ap(mt, dm) for dm in APER})
        if "templates" in parts:
            tt = Table(rows=list(pool.map(templates_job, tjobs, chunksize=8)))
            log.info("templates: %d injections", len(tt))
            tt.write(out / "templates.ecsv", overwrite=True)
            res["templates"] = summarize(tt, [*SEG_METHODS, "model_fit", "model_true"],
                                         ["sep", "snr_t", "re_t", "snr_lo", "n"])
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    for part in ("masks", "templates"):
        for m, v in res.get(part, {}).get("methods", {}).items():
            log.info("%s %-10s median %.3f nmad %.3f rms %.3f off>10%% %.3f", part, m, v["median"], v["nmad"],
                     v["rms_err"], v["frac_off_10pct"])


if __name__ == "__main__":
    main()
