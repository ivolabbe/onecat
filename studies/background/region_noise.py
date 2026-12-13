"""Noise per exposure region against the weight map: for each band, the noise of the smoothed S/N image
z_s = K * (sci sqrt(wht)) / ||K|| (K the detection Gaussian, FWHM 3.5 px: the pixel correlations are included, the
band-to-band correlations are not) on blank sky in every region of the band's mophongo region map, relative to the
whole section. For noise that follows the weight map with one correction factor everywhere ("flat"), every region
gives 1: delta_r = s_r / s_all - 1 is what the weight map and one global factor miss.

s: lower-half sigma (median - 15.87th percentile; faint sources only add to the upper half). Blank sky: outside the
segmentation map grown 10 px and 20 px inside the band's coverage. Regions with at least MIN_PIX blank pixels. The
statistical error of s_r is estimated from the two halves of the region on a checkerboard of 64 px tiles.
Usage: python region_noise.py <section dir> <segmap.fits> <regions dir> <out dir> <x0> <y0> <n> [bands]
Writes region_noise.json, region_noise.png (maps of delta per band) and region_noise_vs_weight.png (delta of every
region against its median weight, colored by its number of exposures) into <out dir>."""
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
MIN_PIX = 20000
g = np.exp(-0.5 * (np.arange(-8, 9) / (3.5 / 2.3548)) ** 2)
K = np.outer(g, g) / g.sum() ** 2
KN = float(np.sqrt((K ** 2).sum()))
grown = ndimage.binary_dilation(fits.getdata(segf) > 0, iterations=10)
yy, xx = np.mgrid[:n, :n]
half = ((yy // 64 + xx // 64) % 2).astype(np.int8)
del yy, xx
out.mkdir(parents=True, exist_ok=True)


def group_lower_sigma(lab: np.ndarray, v: np.ndarray, n_lab: int) -> tuple[np.ndarray, np.ndarray]:
    """Lower-half sigma and count of v per label (labels 0..n_lab-1)."""
    order = np.lexsort((v, lab))
    lab_s, v_s = lab[order], v[order]
    start = np.searchsorted(lab_s, np.arange(n_lab))
    stop = np.searchsorted(lab_s, np.arange(n_lab), side="right")
    cnt = stop - start
    sig = np.full(n_lab, np.nan)
    for k in np.nonzero(cnt >= 100)[0]:
        seg = v_s[start[k]:stop[k]]
        sig[k] = seg[int(0.5 * len(seg))] - seg[int(0.15865 * len(seg))]
    return sig, cnt


res = {"section": [x0, y0, n], "min_pix": MIN_PIX, "bands": {}}
maps = {}
for b in bands:
    sci, wht = np.load(sec / f"{b}_sci.npy"), np.load(sec / f"{b}_wht.npy")
    cov = wht > 0
    z = np.where(cov, np.nan_to_num(sci).astype(np.float32) * np.sqrt(np.where(cov, wht, 0)).astype(np.float32), 0)
    del sci
    zs = fftconvolve(z, K, mode="same").astype(np.float32) / KN
    del z
    r = np.load(rdir / f"{b}_regions_{x0}_{y0}_{n}.npz")
    reg, n_exp, progs = r["regions"].astype(np.int32), r["n_exp"], r["programs"]
    blank = cov & (ndimage.distance_transform_edt(cov) > 20) & ~grown & (reg >= 0)
    lab, v, h = reg[blank], zs[blank], half[blank]
    allv = np.sort(v)
    s_all = float(allv[int(0.5 * len(allv))] - allv[int(0.15865 * len(allv))])
    nr = len(n_exp)
    s_r, cnt = group_lower_sigma(lab, v, nr)
    s_a, _ = group_lower_sigma(lab[h == 0], v[h == 0], nr)
    s_b, _ = group_lower_sigma(lab[h == 1], v[h == 1], nr)
    err = np.abs(s_a - s_b) / 2 / s_all                         # statistical error of s_r / s_all (two-halves estimate)
    wmed = ndimage.median(wht, reg, index=np.arange(nr)) if nr else np.array([])
    ok = cnt >= MIN_PIX
    delta = s_r / s_all - 1
    rows = [{"region": int(k), "n_blank": int(cnt[k]), "n_exp": int(n_exp[k]), "programs": str(progs[k]),
             "w_med": float(wmed[k]), "delta": round(float(delta[k]), 4), "err": round(float(err[k]), 4)} for k in np.nonzero(ok)[0]]
    d_ok, e_ok = delta[ok], err[ok]
    wts = cnt[ok]
    summary = {"s_all": round(s_all, 4), "regions_used": int(ok.sum()), "regions_in_section": int(nr),
               "area_used_pct": round(float(100 * np.isin(reg, np.nonzero(ok)[0]).mean()), 1),
               "delta_rms_area_weighted_pct": round(float(100 * np.sqrt(np.average(d_ok ** 2, weights=wts))), 2) if ok.any() else None,
               "delta_range_pct": [round(float(100 * d_ok.min()), 1), round(float(100 * d_ok.max()), 1)] if ok.any() else None,
               "stat_err_median_pct": round(float(100 * np.nanmedian(e_ok)), 2) if ok.any() else None,
               "frac_regions_beyond_3err": round(float(np.mean(np.abs(d_ok) > 3 * np.maximum(e_ok, 0.005))), 3) if ok.any() else None}
    res["bands"][b] = {"summary": summary, "regions": rows}
    paint = np.full(nr + 1, np.nan, np.float32)
    paint[:nr][ok] = delta[ok]
    img = np.where(reg >= 0, paint[np.where(reg >= 0, reg, nr)], np.nan)
    maps[b] = img[::8, ::8]
    print(b, json.dumps(summary), flush=True)
(out / "region_noise.json").write_text(json.dumps(res, indent=1))

nb = len(bands)
ncol = 5
nrow = int(np.ceil(nb / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.5 * nrow), constrained_layout=True)
cmap = plt.get_cmap("RdBu_r").copy()
cmap.set_bad("#d9d9d9")
for ax, b in zip(axes.ravel(), bands):
    s = res["bands"][b]["summary"]
    im = ax.imshow(100 * maps[b], origin="lower", cmap=cmap, vmin=-30, vmax=30, interpolation="nearest")
    ax.set_title(f"{b.upper()}: rms {s['delta_rms_area_weighted_pct']}%, stat. {s['stat_err_median_pct']}%", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
for ax in axes.ravel()[nb:]:
    ax.axis("off")
fig.colorbar(im, ax=axes, shrink=0.6, label="noise of the region over the section value, minus 1 (%)")
fig.suptitle(f"Smoothed noise per exposure region relative to the weight map (section {n}² at ({x0}, {y0}); gray: no data or fewer than {MIN_PIX} blank pixels)", fontsize=11)
fig.savefig(out / "region_noise.png", dpi=90)

fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.0 * nrow), constrained_layout=True)
for ax, b in zip(axes.ravel(), bands):
    rows = res["bands"][b]["regions"]
    if not rows:
        ax.axis("off")
        continue
    w = np.array([r["w_med"] for r in rows]); d = 100 * np.array([r["delta"] for r in rows])
    e = 100 * np.array([r["err"] for r in rows]); ne = np.array([r["n_exp"] for r in rows])
    x = w / np.median(w)
    ax.errorbar(x, d, yerr=e, fmt="none", ecolor="#bbbbbb", lw=0.6, zorder=1)
    sc = ax.scatter(x, d, c=ne, s=10, cmap="viridis", zorder=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log"); ax.set_ylim(-40, 40)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.set_title(b.upper(), fontsize=9)
    ax.tick_params(labelsize=8)
    fig.colorbar(sc, ax=ax, pad=0.01).set_label("exposures", fontsize=7)
for ax in axes.ravel()[nb:]:
    ax.axis("off")
fig.supxlabel("median weight of the region / median over its regions")
fig.supylabel("noise of the region over the section value, minus 1 (%)")
fig.savefig(out / "region_noise_vs_weight.png", dpi=90)
