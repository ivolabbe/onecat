"""How well does a noise renormalization flatten the noise of a section? aperpy's weight-class factors against
factors per exposure region, at the detection-kernel scale.

aperpy (build_detection.scaled_chi_mean, the steps copied here): the full mosaic's nonzero weights are split into
NREG classes by multi-Otsu; rms = 1/sqrt(wht) is normalized to its smallest value; in every class a Gaussian is
fitted (LevMar) to the histogram of sci / rms_norm (200 bins over +-6 clipped sigma) below 0.05 sigma, with its mean
fixed at 0 in the first class only; factor = fitted sigma / smallest rms. The rms of a pixel is multiplied by the
factor of its class.

On the section the smoothed S/N z_s = K * (sci / rms) / ||K|| (K: detection Gaussian, FWHM 3.5 px) is measured on
blank sky (segmentation map grown 10 px, 20 px inside the coverage) in every exposure region with at least MIN_HALF
blank pixels in each half of a checkerboard of 64 px cells. Statistics are lower-half sigma s and median m.
  noise residual of a region, on half B:  s_B / s_all,B - 1   for rms = 1/sqrt(wht) ("weights") and aperpy's rms;
                                          s_B / s_A - 1       for one factor per region fitted on half A ("region").
  offset residual (detection sigma):      m_B / s_all,B       ("weights": no pedestal subtracted);
                                          (m_B - m_A) / s_all ("region": a pedestal per region fitted on half A).
Summaries are blank-pixel weighted rms over the regions. The noise floor of each line is the rms of its statistical
error (from |A - B| / 2): a perfect correction reaches it.
Usage: python renorm_compare.py <section dir> <segmap> <regions dir> <mosaic dir> <out dir> <x0> <y0> <n> [bands]
Writes renorm_compare.json, renorm_summary.png (residual per band and method), the maps weights_before.png,
aperpy_after.png (aperpy's class edges drawn on top) and regionmap_after.png, and compare_examples.png (F250M, F435W,
F444W side by side) into <out dir>."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.modeling.fitting import LevMarLSQFitter
from astropy.modeling.models import Gaussian1D
from astropy.stats import sigma_clipped_stats
from scipy import ndimage
from scipy.signal import fftconvolve
from skimage.filters import threshold_multiotsu

sec, segf, rdir, mdir, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
x0, y0, n = (int(v) for v in sys.argv[6:9])
bands = sys.argv[9].split(",") if len(sys.argv) > 9 else ["f435w", "f606w", "f814w", "f090w", "f115w", "f140m", "f150w", "f162m", "f182m", "f200w",
                                                          "f210m", "f250m", "f277w", "f300m", "f356w", "f360m", "f410m", "f444w", "f460m"]
NREG = 3
MIN_HALF = 10000                                                 # 20000 blank pixels per region in the two halves
DS = 8
g = np.exp(-0.5 * (np.arange(-8, 9) / (3.5 / 2.3548)) ** 2)
K = np.outer(g, g) / g.sum() ** 2
KN = float(np.sqrt((K ** 2).sum()))
grown = ndimage.binary_dilation(fits.getdata(segf) > 0, iterations=10)
yy, xx = np.mgrid[:n, :n]
half = ((yy // 64 + xx // 64) % 2).astype(np.int8)
del yy, xx
out.mkdir(parents=True, exist_ok=True)


def mosaic_file(band: str, kind: str) -> Path:
    """Full-mosaic file of a band, uncompressed: <root>-40mas-<band>[-clear]_drc_<kind>.fits (F162M: f150w2-f162m)."""
    for name in (f"{band}-clear", band, f"f150w2-{band}"):
        found = sorted(mdir.glob(f"*-40mas-{name}_drc_{kind}.fits"))
        if found:
            return found[0]
    raise FileNotFoundError(f"no {kind} mosaic for {band} in {mdir}")


def aperpy_factors(band: str) -> tuple[np.ndarray, np.ndarray, float]:
    """aperpy's weight-class thresholds and factors on the full mosaic (scaled_chi_mean, NREG classes)."""
    try:
        sf = mosaic_file(band, "sci_bkgsub")
    except FileNotFoundError:
        sf = mosaic_file(band, "sci")
    wht = fits.getdata(mosaic_file(band, "wht"))
    thresholds = threshold_multiotsu(wht[wht != 0.], NREG)
    regions = (np.digitize(wht, bins=thresholds) + 1).astype(np.int8)
    regions[wht == 0.] = 0
    rms = np.where((wht == 0) | np.isnan(wht), np.inf, 1. / np.sqrt(wht)).astype(np.float32)
    del wht
    rms_norm_value = float(np.min(rms[regions != 0]))
    sci_norm = (fits.getdata(sf) / (rms / rms_norm_value)).astype(np.float32)
    del rms
    factors = []
    for i in range(1, NREG + 1):
        v = sci_norm[regions == i]
        _, _, std_est = sigma_clipped_stats(v)
        hist1, bins = np.histogram(v, bins=200, range=[-6 * std_est, 6 * std_est])
        centers = (bins[1:] + bins[:-1]) / 2.
        model = Gaussian1D(amplitude=np.max(hist1) * 0.9, mean=0, stddev=1.0 * std_est)
        if i == 1:
            model.mean.fixed = True
        sel = centers < 0.05 * std_est
        fit = LevMarLSQFitter()(model, centers[sel], hist1[sel])
        factors.append(float(fit.stddev.value) / rms_norm_value)
    print(f"{band} aperpy: sci {sf.name}, thresholds {np.round(thresholds, 2).tolist()}, factors {np.round(factors, 4).tolist()}", flush=True)
    return np.asarray(thresholds), np.asarray(factors), rms_norm_value


def stats(lab: np.ndarray, v: np.ndarray, n_lab: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median, lower-half sigma and count of v per label."""
    order = np.lexsort((v, lab))
    lab_s, v_s = lab[order], v[order]
    start = np.searchsorted(lab_s, np.arange(n_lab))
    stop = np.searchsorted(lab_s, np.arange(n_lab), side="right")
    cnt = stop - start
    med, sig = np.full(n_lab, np.nan), np.full(n_lab, np.nan)
    for k in np.nonzero(cnt >= 100)[0]:
        seg = v_s[start[k]:stop[k]]
        med[k] = seg[int(0.5 * len(seg))]
        sig[k] = med[k] - seg[int(0.15865 * len(seg))]
    return med, sig, cnt


def lower_sigma(v: np.ndarray) -> float:
    s = np.sort(v)
    return float(s[int(0.5 * len(s))] - s[int(0.15865 * len(s))])


def wrms(x: np.ndarray, w: np.ndarray) -> float:
    return float(np.sqrt(np.average(x ** 2, weights=w)))


res = {"section": [x0, y0, n], "nreg": NREG, "min_half": MIN_HALF, "bands": {}}
maps = {}
for b in bands:
    thr, fac, rmin = aperpy_factors(b)
    sci, wht = np.load(sec / f"{b}_sci.npy"), np.load(sec / f"{b}_wht.npy")
    cov = wht > 0
    cls = np.clip(np.digitize(wht, thr), 0, NREG - 1)
    z_w = np.where(cov, np.nan_to_num(sci).astype(np.float32) * np.sqrt(np.where(cov, wht, 0)).astype(np.float32), 0)
    del sci
    r = np.load(rdir / f"{b}_regions_{x0}_{y0}_{n}.npz")
    reg = r["regions"].astype(np.int32)
    nr = len(r["n_exp"])
    blank = cov & (ndimage.distance_transform_edt(cov) > 20) & ~grown & (reg >= 0)
    lab, h = reg[blank], half[blank]
    a, bb = h == 0, h == 1
    out_b = {"aperpy_thresholds": thr.tolist(), "aperpy_factors": fac.tolist(),
             "aperpy_class_area_pct": [round(float(100 * np.mean(cls[cov] == i)), 1) for i in range(NREG)]}
    per = {}
    for name, z in (("weights", z_w), ("aperpy", np.where(cov, z_w / fac[cls], 0).astype(np.float32))):
        zs = (fftconvolve(z, K, mode="same") / KN).astype(np.float32)[blank]
        per[name] = {"all_A": lower_sigma(zs[a]), "all_B": lower_sigma(zs[bb]),
                     "A": stats(lab[a], zs[a], nr), "B": stats(lab[bb], zs[bb], nr)}
        del zs
    ok = (per["weights"]["A"][2] >= MIN_HALF) & (per["weights"]["B"][2] >= MIN_HALF)
    w = per["weights"]["B"][2][ok]
    rows = {}
    for name in ("weights", "aperpy"):
        p = per[name]
        sA, sB = p["A"][1][ok] / p["all_A"], p["B"][1][ok] / p["all_B"]
        rows[name] = {"resid": sB - 1, "floor": np.abs(sA - sB) / 2}
    pw = per["weights"]
    rows["region"] = {"resid": pw["B"][1][ok] / pw["A"][1][ok] - 1,
                      "floor": np.abs(pw["A"][1][ok] - pw["B"][1][ok]) / pw["A"][1][ok]}
    s_all = 0.5 * (pw["all_A"] + pw["all_B"])
    off_raw = pw["B"][0][ok] / pw["all_B"]
    off_reg = (pw["B"][0][ok] - pw["A"][0][ok]) / s_all
    off_err = np.abs(pw["A"][0][ok] - pw["B"][0][ok]) / 2 / s_all
    out_b.update({
        "regions_used": int(ok.sum()), "regions": nr, "area_used_pct": round(float(100 * np.isin(reg, np.nonzero(ok)[0]).sum() / max(cov.sum(), 1)), 1),
        "aperpy_pixel_level_note": "aperpy normalizes the pixel noise; at the kernel scale its z_s sigma is the correlation factor",
        "z_s_sigma_weights": round(s_all, 4),
        "z_s_sigma_aperpy": round(0.5 * (per["aperpy"]["all_A"] + per["aperpy"]["all_B"]), 4),
        "noise_resid_rms_pct": {k: round(100 * wrms(v["resid"], w), 2) for k, v in rows.items()},
        "noise_floor_rms_pct": {k: round(100 * wrms(v["floor"], w), 2) for k, v in rows.items()},
        "offset_resid_rms_sig": {"weights": round(wrms(off_raw - np.average(off_raw, weights=w), w), 3), "region": round(wrms(off_reg, w), 3)},
        "offset_floor_rms_sig": {"weights": round(wrms(off_err, w), 3), "region": round(wrms(2 * off_err, w), 3)},
    })
    res["bands"][b] = out_b
    regd = reg[::DS, ::DS]
    maps[b] = {}
    for k in ("weights", "aperpy", "region"):
        paint = np.full(nr + 1, np.nan, np.float32)
        paint[np.nonzero(ok)[0]] = rows[k]["resid"]
        maps[b][k] = np.where(regd >= 0, paint[np.where(regd >= 0, regd, nr)], np.nan)
    edge = np.zeros_like(cov)
    edge[:, 1:] |= cls[:, 1:] != cls[:, :-1]
    edge[1:, :] |= cls[1:, :] != cls[:-1, :]
    edge &= cov
    maps[b]["edges"] = edge.reshape(n // DS, DS, n // DS, DS).any(axis=(1, 3))
    print(b, json.dumps({k: out_b[k] for k in ("regions_used", "noise_resid_rms_pct", "noise_floor_rms_pct", "offset_resid_rms_sig", "offset_floor_rms_sig")}), flush=True)
    del z_w, wht, cov, cls, reg, blank, edge
(out / "renorm_compare.json").write_text(json.dumps(res, indent=1))

# residual noise per band and method
labels = {"weights": "weight map, one factor", "aperpy": "aperpy weight classes", "region": "one factor per exposure region"}
colors = {"weights": "#9e9e9e", "aperpy": "#d95f02", "region": "#1b9e77"}
fig, ax = plt.subplots(figsize=(13, 4.2), constrained_layout=True)
x = np.arange(len(bands))
for i, k in enumerate(labels):
    v = [res["bands"][b]["noise_resid_rms_pct"][k] for b in bands]
    f = [res["bands"][b]["noise_floor_rms_pct"][k] for b in bands]
    ax.bar(x + (i - 1) * 0.27, v, 0.25, color=colors[k], label=labels[k])
    ax.scatter(x + (i - 1) * 0.27, f, marker="_", s=60, color="k", zorder=3, label="noise floor of each bar" if i == 0 else None)
ax.set_xticks(x, [b.upper() for b in bands], fontsize=8)
ax.set_ylabel("rms of the region noise residual (%)")
ax.legend(fontsize=8, frameon=False)
ax.set_title(f"Noise per exposure region after renormalization, half B of a 64 px checkerboard (region factors fitted on half A); section {n}² at ({x0}, {y0})", fontsize=9.5)
fig.savefig(out / "renorm_summary.png", dpi=100)
plt.close(fig)

ncol = 5
nrow = int(np.ceil(len(bands) / ncol))
cmap = plt.get_cmap("RdBu_r").copy()
cmap.set_bad("#d9d9d9")
edge_cmap = matplotlib.colors.ListedColormap(["black"])
cbar = "noise / section value - 1 (%)"
what = {"weights": ("weights_before", "Noise per exposure region with the weight map and one factor for the section (before)"),
        "aperpy": ("aperpy_after", "Noise per exposure region after aperpy's noise regions (multi-Otsu weight classes; black lines: class edges)"),
        "region": ("regionmap_after", "Noise per exposure region after one factor per PSF-region-map region (fitted on checkerboard half A, shown on half B)")}


def panel(axx: plt.Axes, b: str, k: str, title: str) -> matplotlib.image.AxesImage:
    im = axx.imshow(100 * maps[b][k], origin="lower", cmap=cmap, vmin=-30, vmax=30, interpolation="nearest", extent=(0, n, 0, n))
    if k == "aperpy":
        axx.imshow(np.ma.masked_where(~maps[b]["edges"], maps[b]["edges"]), origin="lower", cmap=edge_cmap,
                   interpolation="nearest", extent=(0, n, 0, n))
    axx.set_title(title, fontsize=8.5)
    axx.set_xticks([]); axx.set_yticks([])
    return im


for k, (fname, title) in what.items():
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.5 * nrow), constrained_layout=True)
    for axx, b in zip(axes.ravel(), bands):
        s = res["bands"][b]
        im = panel(axx, b, k, f"{b.upper()}: rms {s['noise_resid_rms_pct'][k]}%, stat. {s['noise_floor_rms_pct'][k]}%")
    for axx in axes.ravel()[len(bands):]:
        axx.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.6, label=cbar)
    fig.suptitle(f"{title}; section {n}² at ({x0}, {y0}); gray: region with fewer than {2 * MIN_HALF} blank pixels", fontsize=10.5)
    fig.savefig(out / f"{fname}.png", dpi=90)
    plt.close(fig)

pick = [b for b in ("f250m", "f435w", "f444w") if b in bands]
if pick:
    fig, axes = plt.subplots(len(pick), 3, figsize=(12, 3.9 * len(pick)), constrained_layout=True, squeeze=False)
    for row, b in zip(axes, pick):
        s = res["bands"][b]
        for axx, k, lab in zip(row, ("weights", "aperpy", "region"), ("weight map", "aperpy noise regions", "PSF region map")):
            im = panel(axx, b, k, f"{b.upper()}, {lab}\nrms {s['noise_resid_rms_pct'][k]}% (stat. {s['noise_floor_rms_pct'][k]}%)")
    fig.colorbar(im, ax=axes, shrink=0.5, label=cbar)
    fig.suptitle("Before, after aperpy's weight classes, after one factor per exposure region (half B)", fontsize=10.5)
    fig.savefig(out / "compare_examples.png", dpi=90)
