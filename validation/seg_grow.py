"""SegmentConfig.thresh_seg on real data: the central 1024^2 of a MINERVA-UDS n3.0 section (F250M, F356W, F444W,
native bands, exposure-region maps), run on a laptop.

    PYTHONPATH=<onecat>/src python seg_grow.py <section dir> <output dir> [thresh_seg ...]

<section dir> holds <band>_{sci,wht,regions}.npy (a 2048^2 cut; e.g. kron_injections/.../sections_c14000_2048_regions).
make_catalog (exact filter, default bank, purity threshold from the negated data) runs without growth and with every
thresh_seg (default 1.5 2.0). Checks and numbers:
    wiring      the same detections and det_* columns with and without growth; the detection pixels stay in their
                segments; the written segmap is the grown one; THRSEG in the catalog
    growth      segment area and semi-major axis a, grown over detection, per det_snr bin
    stability   the goal of thresh_seg: shapes that depend less on the detection threshold. On the run's G, SEP at the
                catalog threshold T and at T + 1; sources detected at both (matched by peak) are measured with and
                without growth: median |a(T) / a(T + 1) - 1| and of the centroid shift, per det_snr bin
Writes <output dir>/results.json, seg_grow.png and the catalogs.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import onecat as oc
from onecat.pipeline import CatalogConfig, make_catalog
from onecat.segment import grow_segmentation, segment

BANDS = ("f250m", "f356w", "f444w")
CUT = (slice(512, 1536), slice(512, 1536))           # the central 1024^2 of the 2048^2 section
SNR_BINS = [5, 7, 10, 20, 50, 1e9]
log = logging.getLogger("seg_grow")


def load(section: Path) -> oc.Bands:
    scis = {b: np.load(section / f"{b}_sci.npy", mmap_mode="r")[CUT].astype(np.float32) for b in BANDS}
    whts = {b: np.load(section / f"{b}_wht.npy", mmap_mode="r")[CUT].astype(np.float32) for b in BANDS}
    regs = {b: np.load(section / f"{b}_regions.npy", mmap_mode="r")[CUT].astype(np.int64) for b in BANDS}
    return oc.Bands.from_arrays(scis, whts=whts, regions=regs).remove_bad_pixels()


def by_bin(snr: np.ndarray, values: np.ndarray) -> list[dict]:
    rows = []
    for lo, hi in pairwise(SNR_BINS):
        m = (snr >= lo) & (snr < hi) & np.isfinite(values)
        rows.append({"det_snr": f"{lo:g}-{hi:g}" if hi < 1e9 else f">{lo:g}", "n": int(m.sum()),
                     "median": round(float(np.median(values[m])), 4) if m.any() else None})
    return rows


def match_peaks(a: oc.Segmentation, b: oc.Segmentation) -> tuple[np.ndarray, np.ndarray]:
    """Indices (ia, ib) of the objects of a and b with the same peak pixel."""
    key = {(int(y), int(x)): i for i, (y, x) in enumerate(zip(b.objects["ypeak"], b.objects["xpeak"], strict=True))}
    pairs = [(i, key[(int(y), int(x))]) for i, (y, x) in enumerate(zip(a.objects["ypeak"], a.objects["xpeak"],
                                                                      strict=True)) if (int(y), int(x)) in key]
    ia, ib = (np.array(v, int) for v in zip(*pairs, strict=True)) if pairs else (np.array([], int),) * 2
    return ia, ib


def stability(det: oc.DetectionImage, seg_cfg: oc.SegmentConfig, thresh_seg: float, snr: np.ndarray,
              base: oc.Segmentation) -> dict:
    """Shapes at the catalog threshold T against T + 1, without and with growth to thresh_seg."""
    t = det.thresh_sigma
    hi = segment(det.g, t + 1.0, seg_cfg)
    out = {"t": round(t, 3), "t_high": round(t + 1.0, 3)}
    for name, (lo_seg, hi_seg) in {
        "detection": (base, hi),
        "grown": (grow_segmentation(det.g, base, thresh_seg, t, det.smax),
                  grow_segmentation(det.g, hi, thresh_seg, t + 1.0, det.smax)),
    }.items():
        ia, ib = match_peaks(base, hi)
        lo_o, hi_o = lo_seg.objects, hi_seg.objects
        da = np.abs(np.asarray(lo_o["a"])[ia] / np.asarray(hi_o["a"])[ib] - 1.0)
        dxy = np.hypot(np.asarray(lo_o["x"])[ia] - np.asarray(hi_o["x"])[ib],
                       np.asarray(lo_o["y"])[ia] - np.asarray(hi_o["y"])[ib])
        out[name] = {"n_matched": len(ia), "median_abs_da": round(float(np.median(da)), 4),
                     "frac_abs_da_above_0.01": round(float(np.mean(da > 0.01)), 4),
                     "p90_abs_da": round(float(np.percentile(da, 90)), 4),
                     "median_dxy_px": round(float(np.median(dxy)), 4),
                     "abs_da_by_snr": by_bin(snr[ia], da), "dxy_by_snr": by_bin(snr[ia], dxy)}
        out[name + "_arrays"] = (snr[ia], da)
    return out


def main() -> None:
    section, out = Path(sys.argv[1]), Path(sys.argv[2])
    grow = [float(v) for v in sys.argv[3:]] or [1.5, 2.0]
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "seg_grow.log", mode="w")])
    logging.captureWarnings(True)
    log.info("onecat %s; section %s, cut rows/cols 512-1535", oc.__file__, section)
    bands = load(section)
    bank = oc.default_bank(list(bands.names))
    cfg, cat_cfg = oc.DetectConfig(), CatalogConfig(noise_qa="off")
    runs, times = {}, {}
    for ts in [None, *grow]:
        name = "detection" if ts is None else f"grown_{ts:g}"
        t0 = time.time()
        (out / name).mkdir(exist_ok=True)
        runs[name] = make_catalog(bands, bank, cfg, oc.SegmentConfig(thresh_seg=ts), cat_cfg,
                                  path=out / name / f"{name}.fits")
        times[name] = round(time.time() - t0, 1)
    base = runs["detection"]
    n = len(base.catalog)
    snr = np.asarray(base.catalog["det_snr"], float)
    res = {"region": "UDS n3.0 (12975, 12975, 2048, 2048) central 1024^2", "bands": BANDS, "n_sources": n,
           "threshold_sigma": base.catalog.meta["THRESH"], "seconds": times, "runs": {}}
    det_seg = segment(base.det.g, base.det.thresh_sigma, oc.SegmentConfig())
    for ts in grow:
        r = runs[f"grown_{ts:g}"]
        same = len(r.catalog) == n and all(np.array_equal(r.catalog[c], base.catalog[c])
                                           for c in ("det_peak", "det_snr", "det_template", "det_flag", "use_det"))
        kept = bool(np.array_equal(r.segmap[base.segmap > 0], base.segmap[base.segmap > 0]))
        area = np.asarray(r.catalog["npix"], float) / np.asarray(base.catalog["npix"], float)
        ratio_a = np.asarray(r.catalog["a"], float) / np.asarray(base.catalog["a"], float)
        st = stability(base.det, oc.SegmentConfig(), ts, snr, det_seg)
        res["runs"][f"{ts:g}"] = {
            "same_detections_and_det_columns": same, "detection_pixels_kept": kept,
            "THRSEG": r.catalog.meta.get("THRSEG"),
            "pixels_detection": int(np.count_nonzero(base.segmap)), "pixels_grown": int(np.count_nonzero(r.segmap)),
            "area_ratio_by_snr": by_bin(snr, area), "a_ratio_by_snr": by_bin(snr, ratio_a),
            "stability": {k: v for k, v in st.items() if not k.endswith("_arrays")}}
        res["runs"][f"{ts:g}"]["_arrays"] = (area, ratio_a, st)
        log.info("thresh_seg %g: same detections %s, detection pixels kept %s; pixels %d -> %d; median a ratio %.2f; "
                 "|a(T)/a(T+1) - 1| median %.3f (detection) -> %.3f (grown), n %d", ts, same, kept,
                 np.count_nonzero(base.segmap), np.count_nonzero(r.segmap), np.median(ratio_a),
                 st["detection"]["median_abs_da"], st["grown"]["median_abs_da"], st["grown"]["n_matched"])
    figure(base, runs, grow, snr, res, out / "seg_grow.png")
    for v in res["runs"].values():
        v.pop("_arrays")
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str))
    log.info("wrote %s", out / "results.json")


def figure(base, runs, grow, snr, res, path: Path) -> None:
    from skimage.segmentation import find_boundaries

    g = base.det.g
    r1 = runs[f"grown_{grow[0]:g}"]
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    win = (slice(300, 556), slice(300, 556))
    ax[0].imshow(np.clip(g[win], -2, 8), origin="lower", cmap="gray_r")
    for segmap, color in ((r1.segmap, "tab:blue"), (base.segmap, "tab:red")):
        edge = find_boundaries(segmap[win], mode="inner")
        ax[0].contour(edge, levels=[0.5], colors=color, linewidths=0.6)
    ax[0].set_title(f"G (256 px window): detection segments (red), grown to {grow[0]:g} sigma (blue)")
    for ts, c in zip(grow, ("tab:blue", "tab:green"), strict=False):
        _area, ratio_a, _ = res["runs"][f"{ts:g}"]["_arrays"]
        ax[1].scatter(snr, ratio_a, s=4, alpha=0.5, color=c, label=f"a grown/detection, thresh_seg {ts:g}")
    ax[1].set_xscale("log"); ax[1].set_xlabel("det_snr"); ax[1].set_ylabel("a (grown) / a (detection)")
    ax[1].axhline(1, color="k", lw=0.5); ax[1].legend(); ax[1].set_title(f"{len(snr)} sources, T = {base.det.thresh_sigma:.2f}")
    st = res["runs"][f"{grow[0]:g}"]["_arrays"][2]
    for name, c in (("detection", "tab:red"), ("grown", "tab:blue")):
        s, da = st[name + "_arrays"]
        ax[2].scatter(s, da, s=4, alpha=0.5, color=c,
                      label=f"{name}: median {st[name]['median_abs_da']:.3f} (n {st[name]['n_matched']})")
    ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel("det_snr")
    ax[2].set_ylabel("|a(T) / a(T + 1) - 1|"); ax[2].legend()
    ax[2].set_title(f"threshold dependence of a: T = {st['t']} vs {st['t_high']}, grown to {grow[0]:g}")
    fig.tight_layout()
    fig.savefig(path, dpi=90)


if __name__ == "__main__":
    main()
