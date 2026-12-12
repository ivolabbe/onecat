"""onecat.background on a section of a mosaic that is not background-subtracted: one pedestal per exposure, with the
regions either from a mophongo PSF region map (region_map.py) or from the exact exposure footprints.

Sources are masked with a segmentation map on the mosaic grid, grown by 10 px. Reports the scatter of the blank-sky
means of the regions and of 128 px cells over its white-noise value, before and after, and writes a figure of the
32 px blank-sky means: image, model, residual.
Usage: python background_mosaic.py <sci.fits> <wht.fits> <wcs.csv> <segmap.fits> <out dir> <x0> <y0> <size>
       [regions.geojson of mophongo; without it: the exact footprints]"""
import json
import logging
import re
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS, FITSFixedWarning
from scipy import ndimage
from skimage.draw import polygon

from onecat.background import exposure_design, fit_background, footprint_regions

warnings.simplefilter("ignore", FITSFixedWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("background_mosaic")
sci_f, wht_f, csv, seg_f, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5])
x0, y0, n = (int(v) for v in sys.argv[6:9])
geo = sys.argv[9] if len(sys.argv) > 9 else None
sl = (slice(y0, y0 + n), slice(x0, x0 + n))
sci = np.nan_to_num(np.asarray(fits.open(sci_f, memmap=True)[0].data[sl], np.float32))
wht = np.nan_to_num(np.asarray(fits.open(wht_f, memmap=True)[0].data[sl], np.float32))
seg = np.asarray(fits.open(seg_f, memmap=True)[0].data[sl])
mask = ndimage.binary_dilation(seg > 0, iterations=10)
mos = WCS(fits.getheader(sci_f))
t = Table.read(csv, format="csv")
files = [str(v) for v in t["file"]]
exptime = np.asarray(t["exptime"], float)


def fill(ring_sky: np.ndarray, img: np.ndarray, value: bool = True) -> None:
    """Rasterize one ring of sky coordinates (deg) onto the section."""
    px, py = mos.all_world2pix(ring_sky[:, 0], ring_sky[:, 1], 0)
    if px.max() < x0 or px.min() > x0 + n or py.max() < y0 or py.min() > y0 + n:
        return
    rr, cc = polygon(py - y0, px - x0, shape=img.shape)
    img[rr, cc] = value


if geo:                                                          # mophongo region map: polygons with their exposure lists
    regions = np.full((n, n), -1, np.int32)
    members = []
    for f in json.loads(Path(geo).read_text())["features"]:
        polys = f["geometry"]["coordinates"] if f["geometry"]["type"] == "MultiPolygon" else [f["geometry"]["coordinates"]]
        m = np.zeros((n, n), bool)
        for rings in polys:
            part = np.zeros((n, n), bool)
            fill(np.array(rings[0]), part)
            for hole in rings[1:]:
                fill(np.array(hole), part, False)
            m |= part
        if m.any():
            regions[m] = len(members)
            members.append(tuple(files.index(k) for k in re.findall(r"'([^']+_rate\.fits)'", f["properties"]["frame_list"])))
    label = "mophongo region map"
else:                                                            # exact footprints, without the reference pixels
    foot, idx = [], []
    for k, row in enumerate(t):
        h = fits.Header()
        for c in t.colnames:
            if c not in ("file", "ext") and row[c] is not np.ma.masked:
                h[c.upper()] = row[c].item() if hasattr(row[c], "item") else row[c]
        e, o = np.linspace(3.5, h["NAXIS1"] - 4.5, 33), np.linspace(3.5, h["NAXIS2"] - 4.5, 33)
        ex = np.concatenate([e, np.full(33, h["NAXIS1"] - 4.5), e[::-1], np.full(33, 3.5)])
        ey = np.concatenate([np.full(33, 3.5), o, np.full(33, h["NAXIS2"] - 4.5), o[::-1]])
        m = np.zeros((n, n), bool)
        fill(np.column_stack(WCS(h).all_pix2world(ex, ey, 0)), m)
        if m.any():
            foot.append(m); idx.append(k)
    regions, mem = footprint_regions(foot)
    members = [tuple(idx[e] for e in m) for m in mem]
    del foot
    label = "exact footprints"
regions = np.where(wht > 0, regions, -1)
used = sorted({e for m in members for e in m})
remap = {e: i for i, e in enumerate(used)}
design = exposure_design(regions, [tuple(remap[e] for e in m) for m in members], exptime[used])
blank = (wht > 0) & ~mask & (regions >= 0)
rms = float(np.median(1 / np.sqrt(wht[blank])))
log.info("%s: %d regions, %d exposures, %.1f%% of the section blank, pixel rms %.4g", label, len(members), len(used), 100 * blank.mean(), rms)


def means(img: np.ndarray, labels: np.ndarray, n_min: int = 400) -> tuple[np.ndarray, np.ndarray]:
    lab = labels[blank]
    sw = np.bincount(lab, weights=wht[blank])
    ok = np.bincount(lab) >= n_min
    return (np.bincount(lab, weights=(wht * img)[blank]) / np.maximum(sw, 1e-30))[ok], sw[ok]


def excess(img: np.ndarray, labels: np.ndarray) -> dict:
    """Scatter of the blank-sky means about their common level over its white-noise value, and in pixel rms."""
    mean, sw = means(img, labels)
    z = (mean - (sw * mean).sum() / sw.sum()) * np.sqrt(sw)
    return {"areas": len(mean), "rms_over_white_noise": round(float(np.sqrt(np.mean(z ** 2))), 2),
            "mad_over_white_noise": round(float(1.4826 * np.median(np.abs(z - np.median(z)))), 2), "std_of_means_pixel_rms": round(float(np.std(mean) / rms), 4)}


yy, xx = np.mgrid[:n, :n]
cells = (yy // 128) * (n // 128) + xx // 128
del yy, xx
prior = float(np.std(means(sci, np.clip(regions, 0, None))[0]))  # scatter of the region means: a loose prior on the pedestals
fit = fit_background(sci, design, weight=wht, mask=mask, prior_sigma=prior)
res = sci - fit.model
info = {"mosaic": Path(sci_f).name, "section": [x0, y0, n], "regions_from": label, "regions": len(members), "exposures": len(used),
        "blank_fraction": round(float(blank.mean()), 3), "pixel_rms": rms, "prior_sigma_pixel_rms": round(prior / rms, 3),
        "pedestals_pixel_rms": [round(float(v) / rms, 3) for v in np.percentile(fit.coeffs, [0, 16, 50, 84, 100])],
        "model_pixel_rms": [round(float(v) / rms, 3) for v in np.percentile(fit.model[blank], [0, 16, 50, 84, 100])],
        "regions_before": excess(sci, np.clip(regions, 0, None)), "regions_after": excess(res, np.clip(regions, 0, None)),
        "cells128_before": excess(sci, cells), "cells128_after": excess(res, cells)}
log.info("%s", json.dumps(info))
out.mkdir(parents=True, exist_ok=True)
tag = f"{Path(sci_f).name.split('-')[-2]}_{x0}_{y0}_{n}_{'mophongo' if geo else 'footprints'}"
(out / f"background_{tag}.json").write_text(json.dumps(info, indent=1))
k = 32
w = np.where(blank, wht, 0).reshape(n // k, k, n // k, k).sum((1, 3))


def binned(img: np.ndarray) -> np.ndarray:
    return np.where(w > 0, (np.where(blank, wht, 0) * img).reshape(n // k, k, n // k, k).sum((1, 3)) / np.where(w > 0, w, 1), np.nan) / rms


b0, b1, b2 = binned(sci), binned(fit.model), binned(res)
lo, hi = np.nanpercentile(b0, [2, 98])
fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
for ax, img, title in zip(axes, (b0, b1, b2 + np.nanmedian(b0)), ("blank sky, 32 px means", f"fitted background ({label})", "after subtraction (offset to the same level)")):
    im = ax.imshow(img, origin="lower", cmap="viridis", vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=axes, shrink=0.8, label="surface brightness (pixel rms)")
fig.savefig(out / f"background_{tag}.png", dpi=110, bbox_inches="tight")
