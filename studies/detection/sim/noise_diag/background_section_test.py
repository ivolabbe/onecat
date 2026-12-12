"""onecat.background on real data: one band of the v18 UDS section (4096^2 at (11584, 13952)). The region map comes
from the WCS of every exposure (<band>_wcs.csv): the detector outline projected onto the mosaic and rasterized. The
background is fitted as one pedestal per exposure on the pixels outside the grown v18 segmentation map.

Reports the pedestals in units of the pixel noise, and the scatter of the blank-sky means of the regions and of
128 px cells before and after the subtraction, over the scatter expected from the pixel noise alone.
Usage: python background_section_test.py <band> <out dir> [prior scatter of the pedestals in pixel rms] [clip]
(light: about 2 GB, three minutes; needs onecat on PYTHONPATH)
Writes background_<band>.json and background_<band>.png (8 x 8 binned: image, model, residual)."""
import json
import os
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
BASE = Path(os.environ.get("MM_BASE", "/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0"))
B = BASE / "maxmatched_test"
X0, Y0, N = 11584, 13952, 4096
band, out = sys.argv[1], Path(sys.argv[2])
sci, wht = np.load(B / "v01/section" / f"{band}_sci.npy"), np.load(B / "v01/section" / f"{band}_wht.npy")
sci = np.nan_to_num(sci)
seg = fits.getdata(B / "v18/data/flat_fnu/section/segmap_max_matched.fits")
mask = ndimage.binary_dilation(seg > 0, iterations=10)
mos = WCS(fits.getheader(next((BASE / "mosaics").glob(f"*-{band}-clear_drc_wht.fits*"))))
t = Table.read(next((BASE / "mosaics").glob(f"*-{band}-clear_wcs.csv")), format="csv")
foot, exptime, names = [], [], []
for row in t:
    h = fits.Header()
    for c in t.colnames:
        if c not in ("file", "ext") and row[c] is not np.ma.masked:
            h[c.upper()] = row[c].item() if hasattr(row[c], "item") else row[c]
    nx, ny = h["NAXIS1"], h["NAXIS2"]
    e, o = np.linspace(3.5, nx - 4.5, 33), np.linspace(3.5, ny - 4.5, 33)      # without the 4 reference pixels on each side
    ex = np.concatenate([e, np.full(33, nx - 4.5), e[::-1], np.full(33, 3.5)])
    ey = np.concatenate([np.full(33, 3.5), o, np.full(33, ny - 4.5), o[::-1]])
    fx, fy = mos.all_world2pix(*WCS(h).all_pix2world(ex, ey, 0), 0)
    if fx.max() < X0 or fx.min() > X0 + N or fy.max() < Y0 or fy.min() > Y0 + N:
        continue
    m = np.zeros((N, N), bool)
    rr, cc = polygon(fy - Y0, fx - X0, shape=m.shape)
    m[rr, cc] = True
    if m.any():
        foot.append(m); exptime.append(float(row["exptime"])); names.append(str(row["file"]))
regions, members = footprint_regions(foot)
regions = np.where(wht > 0, regions, -1)
design = exposure_design(regions, members, exptime)
rms0 = float(np.median(1 / np.sqrt(wht[(wht > 0) & ~mask])))
prior = float(sys.argv[3]) * rms0 if len(sys.argv) > 3 else None       # prior scatter of the pedestals, in pixel rms
clip = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0                # residual clip in sigma; 0: the mask only
fit = fit_background(sci, design, weight=wht, mask=mask, prior_sigma=prior, clip=clip)
res = sci - fit.model
blank = (wht > 0) & ~mask & (regions >= 0)
rms = float(np.median(1 / np.sqrt(wht[blank])))


def excess(img: np.ndarray, labels: np.ndarray, n_min: int = 400) -> dict:
    """Scatter of the blank-sky means of the labelled areas about their common level, over the scatter expected from
    white pixel noise at the weight-map rms (correlated pixels make it larger than 1 even for a flat background)."""
    lab = labels[blank]
    n = np.bincount(lab)
    sw = np.bincount(lab, weights=wht[blank])
    mean = np.bincount(lab, weights=(wht * img)[blank]) / np.maximum(sw, 1e-30)
    ok = n >= n_min
    level = float((sw[ok] * mean[ok]).sum() / sw[ok].sum())     # a common offset is not a step
    z = (mean[ok] - level) * np.sqrt(sw[ok])
    return {"areas": int(ok.sum()), "level_over_pixel_rms": round(level / rms, 4),
            "scatter_over_white_noise": round(float(1.4826 * np.median(np.abs(z - np.median(z)))), 2),
            "rms_z": round(float(np.sqrt(np.mean(z ** 2))), 2), "rms_of_means_over_pixel_rms": round(float(np.std(mean[ok]) / rms), 4)}


yy, xx = np.mgrid[:N, :N]
cells = (yy // 128) * (N // 128) + xx // 128
ped = fit.coeffs[:len(foot)]
info = {"band": band, "clip": clip, "prior_sigma_over_pixel_rms": float(sys.argv[3]) if len(sys.argv) > 3 else None, "exposures_on_section": len(foot), "regions": len(members), "pixels_used": fit.n_used, "residual_sigma": round(fit.sigma, 3),
        "pixel_rms": rms, "pedestal_over_pixel_rms": {"min": round(float(ped.min() / rms), 4), "max": round(float(ped.max() / rms), 4), "std": round(float(ped.std() / rms), 4)},
        "model_over_pixel_rms": {"min": round(float(fit.model[blank].min() / rms), 4), "max": round(float(fit.model[blank].max() / rms), 4), "std": round(float(fit.model[blank].std() / rms), 4)},
        "regions_before": excess(sci, np.clip(regions, 0, None)), "regions_after": excess(res, np.clip(regions, 0, None)),
        "cells128_before": excess(sci, cells), "cells128_after": excess(res, cells)}
print(json.dumps(info))
out.mkdir(parents=True, exist_ok=True)
tag = (f"{band}_prior{sys.argv[3]}" if len(sys.argv) > 3 else band) + (f"_clip{sys.argv[4]}" if len(sys.argv) > 4 else "")
(out / f"background_{tag}.json").write_text(json.dumps(info, indent=1))


def binned(img: np.ndarray, k: int = 8) -> np.ndarray:
    w = np.where(blank, wht, 0).reshape(N // k, k, N // k, k).sum((1, 3))
    return np.where(w > 0, (np.where(blank, wht, 0) * img).reshape(N // k, k, N // k, k).sum((1, 3)) / np.where(w > 0, w, 1), np.nan)


fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
for ax, img, v, title in zip(axes, (binned(sci) / rms, binned(fit.model) / rms, binned(res) / rms), (0.5, 0.15, 0.5), (f"{band.upper()} blank sky, 32 px means", "fitted background (one pedestal per exposure)", "after subtraction, 32 px means")):
    im = ax.imshow(ndimage.uniform_filter(np.nan_to_num(img), 4) if v > 0.2 else img, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest")
    ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.75, label="surface brightness (pixel rms)")
fig.savefig(out / f"background_{tag}.png", dpi=110, bbox_inches="tight")
