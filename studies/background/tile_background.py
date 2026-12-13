"""Spatial maps of the background offset and the noise on blank sky, per band, in tiles and per exposure region.

Same smoothed S/N image as region_noise.py: z_s = K * (sci sqrt(wht)) / ||K|| (K the detection Gaussian, FWHM 3.5 px),
on blank sky (outside the segmentation map grown 10 px, 20 px inside the band's coverage). s_all is the lower-half
sigma of z_s over the whole section (median - 15.87th percentile), the detection noise unit.
For every tile of TILE px and for every region of the band's mophongo region map:
  offset = median(z_s) / s_all: the background offset in units of the detection noise. A pedestal c (sci units) in a
           region of weight w gives c sqrt(w) / ||K|| / s_all.
  delta  = s / s_all - 1: the noise relative to the weight map with one factor for the whole section (0 = flat).
Statistical errors come from the two halves of each tile or region on a checkerboard of 64 px cells (on smoothed white
noise the RMS of |a - b| / 2 over tiles matches the scatter of the tile medians). Tiles with fewer
than MIN_TILE blank pixels and regions with fewer than MIN_REGION are left gray. The sci input is the section cache
(release background-subtracted mosaic), so the offsets are what that subtraction leaves.
Usage: python tile_background.py <section dir> <segmap.fits> <regions dir> <out dir> <x0> <y0> <n> [bands]
Writes tile_background.json, offset_tiles.png, rms_tiles.png (region edges drawn on top), offset_regions.png and
rms_regions.png into <out dir>."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy import ndimage
from scipy.signal import fftconvolve

sec, segf, rdir, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
x0, y0, n = (int(v) for v in sys.argv[5:8])
bands = sys.argv[8].split(",") if len(sys.argv) > 8 else ["f435w", "f606w", "f814w", "f090w", "f115w", "f140m", "f150w", "f162m", "f182m", "f200w",
                                                          "f210m", "f250m", "f277w", "f300m", "f356w", "f360m", "f410m", "f444w", "f460m"]
TILE = 256
MIN_TILE = TILE * TILE // 4
MIN_REGION = 20000
DS = 8                                                          # display downsampling of the region maps and edges
g = np.exp(-0.5 * (np.arange(-8, 9) / (3.5 / 2.3548)) ** 2)
K = np.outer(g, g) / g.sum() ** 2
KN = float(np.sqrt((K ** 2).sum()))
grown = ndimage.binary_dilation(fits.getdata(segf) > 0, iterations=10)
yy, xx = np.mgrid[:n, :n]
half = ((yy // 64 + xx // 64) % 2).astype(np.int8)
nt = n // TILE
tile = ((yy // TILE) * nt + xx // TILE).astype(np.int32)
del yy, xx
out.mkdir(parents=True, exist_ok=True)


def group_stats(lab: np.ndarray, v: np.ndarray, n_lab: int, min_n: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median, lower-half sigma and count of v per label (labels 0..n_lab-1)."""
    order = np.lexsort((v, lab))
    lab_s, v_s = lab[order], v[order]
    start = np.searchsorted(lab_s, np.arange(n_lab))
    stop = np.searchsorted(lab_s, np.arange(n_lab), side="right")
    cnt = stop - start
    med, sig = np.full(n_lab, np.nan), np.full(n_lab, np.nan)
    for k in np.nonzero(cnt >= min_n)[0]:
        seg = v_s[start[k]:stop[k]]
        med[k] = seg[int(0.5 * len(seg))]
        sig[k] = med[k] - seg[int(0.15865 * len(seg))]
    return med, sig, cnt


def stats_with_errors(lab: np.ndarray, v: np.ndarray, h: np.ndarray, n_lab: int, s_all: float) -> dict[str, np.ndarray]:
    """Offset and delta per label in units of s_all, with two-halves errors."""
    med, sig, cnt = group_stats(lab, v, n_lab)
    med_a, sig_a, _ = group_stats(lab[h == 0], v[h == 0], n_lab)
    med_b, sig_b, _ = group_stats(lab[h == 1], v[h == 1], n_lab)
    return {"offset": med / s_all, "offset_err": np.abs(med_a - med_b) / 2 / s_all,
            "delta": sig / s_all - 1, "delta_err": np.abs(sig_a - sig_b) / 2 / s_all, "n": cnt}


def summarize(st: dict[str, np.ndarray], ok: np.ndarray) -> dict[str, float | int | None]:
    """Area-weighted scatter of offset and delta over the used tiles or regions, and the typical statistical error (RMS of
    the two-halves errors: |a - b| / 2 has the error of the full sample as its RMS)."""
    if not ok.any():
        return {"used": 0}
    w = st["n"][ok]
    off, dl = st["offset"][ok], st["delta"][ok]
    off_c = off - np.average(off, weights=w)
    return {"used": int(ok.sum()),
            "offset_mean_sig": round(float(np.average(off, weights=w)), 3),
            "offset_rms_sig": round(float(np.sqrt(np.average(off_c ** 2, weights=w))), 3),
            "offset_range_sig": [round(float(off.min()), 3), round(float(off.max()), 3)],
            "offset_stat_err_sig": round(float(np.sqrt(np.nanmean(st["offset_err"][ok] ** 2))), 3),
            "delta_rms_pct": round(float(100 * np.sqrt(np.average(dl ** 2, weights=w))), 2),
            "delta_range_pct": [round(float(100 * dl.min()), 1), round(float(100 * dl.max()), 1)],
            "delta_stat_err_pct": round(float(100 * np.sqrt(np.nanmean(st["delta_err"][ok] ** 2))), 2)}


res = {"section": [x0, y0, n], "tile_px": TILE, "min_tile": MIN_TILE, "min_region": MIN_REGION, "bands": {}}
maps = {}
for b in bands:
    sci, wht = np.load(sec / f"{b}_sci.npy"), np.load(sec / f"{b}_wht.npy")
    cov = wht > 0
    z = np.where(cov, np.nan_to_num(sci).astype(np.float32) * np.sqrt(np.where(cov, wht, 0)).astype(np.float32), 0)
    zs = fftconvolve(z, K, mode="same").astype(np.float32) / KN
    del z
    rfile = rdir / f"{b}_regions_{x0}_{y0}_{n}.npz"
    if rfile.exists():
        r = np.load(rfile)
        reg, progs = r["regions"].astype(np.int32), r["programs"]
    else:
        reg, progs = np.where(cov, 0, -1).astype(np.int32), np.array(["?"])
    blank = cov & (ndimage.distance_transform_edt(cov) > 20) & ~grown & (reg >= 0)
    v, h = zs[blank], half[blank]
    allv = np.sort(v)
    s_all = float(allv[int(0.5 * len(allv))] - allv[int(0.15865 * len(allv))])
    del allv
    sky = np.where(blank, sci, np.nan)[::4, ::4]
    sky_njy_pix = float(10 * np.nanmedian(sky))                # section caches are in units of 10 nJy per pixel
    del sci, sky

    st_t = stats_with_errors(tile[blank], v, h, nt * nt, s_all)
    ok_t = st_t["n"] >= MIN_TILE
    nr = len(progs)
    st_r = stats_with_errors(reg[blank], v, h, nr, s_all)
    ok_r = st_r["n"] >= MIN_REGION
    res["bands"][b] = {
        "s_all": round(s_all, 4), "kn": round(KN, 5), "sky_median_njy_pix": round(sky_njy_pix, 4),
        "region_map": rfile.exists(),
        "tiles": summarize(st_t, ok_t), "regions": summarize(st_r, ok_r),
        "region_rows": [{"region": int(k), "n_blank": int(st_r["n"][k]), "programs": str(progs[k]),
                         "offset_sig": round(float(st_r["offset"][k]), 4), "offset_err": round(float(st_r["offset_err"][k]), 4),
                         "delta": round(float(st_r["delta"][k]), 4), "delta_err": round(float(st_r["delta_err"][k]), 4)}
                        for k in np.nonzero(ok_r)[0]]}

    m = {}
    for key in ("offset", "delta"):
        m[f"tile_{key}"] = np.where(ok_t, st_t[key], np.nan).reshape(nt, nt)
        paint = np.full(nr + 1, np.nan, np.float32)
        paint[:nr][ok_r] = st_r[key][ok_r]
        regd = reg[::DS, ::DS]
        m[f"region_{key}"] = np.where(regd >= 0, paint[np.where(regd >= 0, regd, nr)], np.nan)
    edge = np.zeros_like(cov)
    edge[:, 1:] |= reg[:, 1:] != reg[:, :-1]
    edge[1:, :] |= reg[1:, :] != reg[:-1, :]
    m["edges"] = edge.reshape(n // DS, DS, n // DS, DS).any(axis=(1, 3))
    maps[b] = m
    del zs, wht, cov, reg, blank, edge
    print(b, json.dumps({k: res["bands"][b][k] for k in ("s_all", "sky_median_njy_pix", "tiles", "regions")}), flush=True)
(out / "tile_background.json").write_text(json.dumps(res, indent=1))

nb = len(bands)
ncol = 5
nrow = int(np.ceil(nb / ncol))
lim_off = max(0.1, float(np.ceil(10 * np.nanpercentile(np.abs(np.concatenate([maps[b]["tile_offset"].ravel() for b in bands])), 98)) / 10))
cmap = plt.get_cmap("RdBu_r").copy()
cmap.set_bad("#d9d9d9")
edge_cmap = matplotlib.colors.ListedColormap(["black"])
spec = {"offset_tiles": ("tile_offset", 1, lim_off, "tiles", "background offset, median of z_s on blank sky (detection sigma)"),
        "rms_tiles": ("tile_delta", 100, 30, "tiles", "noise over the section value, minus 1 (%)"),
        "offset_regions": ("region_offset", 1, lim_off, "regions", "background offset, median of z_s on blank sky (detection sigma)"),
        "rms_regions": ("region_delta", 100, 30, "regions", "noise over the section value, minus 1 (%)")}
for name, (key, scale, lim, level, label) in spec.items():
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.5 * nrow), constrained_layout=True)
    for ax, b in zip(axes.ravel(), bands):
        s = res["bands"][b][level]
        im = ax.imshow(scale * maps[b][key], origin="lower", cmap=cmap, vmin=-lim, vmax=lim, interpolation="nearest",
                       extent=(0, n, 0, n))
        ax.imshow(np.ma.masked_where(~maps[b]["edges"], maps[b]["edges"]), origin="lower", cmap=edge_cmap, alpha=0.35,
                  interpolation="nearest", extent=(0, n, 0, n))
        if not s.get("used"):
            title = f"{b.upper()}: no data"
        elif key.endswith("offset"):
            title = f"{b.upper()}: scatter {s['offset_rms_sig']}, stat. {s['offset_stat_err_sig']} (sigma)"
        else:
            title = f"{b.upper()}: rms {s['delta_rms_pct']}%, stat. {s['delta_stat_err_pct']}%"
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.ravel()[nb:]:
        ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.6, label=label)
    what = f"tiles of {TILE} px ({TILE * 0.04:.1f}\")" if level == "tiles" else "exposure regions"
    fig.suptitle(f"{label.split(',')[0].capitalize()} per {what}, section {n}² at ({x0}, {y0}); lines: region edges; gray: no data or too few blank pixels",
                 fontsize=10.5)
    fig.savefig(out / f"{name}.png", dpi=90)
    plt.close(fig)
