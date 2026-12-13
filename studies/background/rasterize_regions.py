"""Rasterize mophongo PSF region maps (region_map.py, GeoJSON on the sky) onto a square section of the mosaic grid.

Every region is a distinct set of overlapping exposures; the raster holds its index (-1 outside every region), and a
table gives per region its number of exposures and its programs (from the exposure file names, jw<program>...).
Usage: python rasterize_regions.py <mosaic fits (header)> <x0> <y0> <n> <out dir> <band>_regions.geojson [...]
Writes <band>_regions_<x0>_<y0>_<n>.npz (regions int16, n_exp, programs) into <out dir>."""
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from skimage.draw import polygon

warnings.simplefilter("ignore", FITSFixedWarning)
mos = WCS(fits.getheader(sys.argv[1]))
x0, y0, n = (int(v) for v in sys.argv[2:5])
out = Path(sys.argv[5])
out.mkdir(parents=True, exist_ok=True)


def pix(ring: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sky ring (deg) to section pixel coordinates (x, y)."""
    px, py = mos.all_world2pix(ring[:, 0], ring[:, 1], 0)
    return px - x0, py - y0


for geo in sys.argv[6:]:
    band = Path(geo).name.split("_")[0]
    feats = json.loads(Path(geo).read_text())["features"]
    reg = np.full((n, n), -1, np.int16)
    n_exp, progs = [], []
    for f in feats:
        polys = f["geometry"]["coordinates"] if f["geometry"]["type"] == "MultiPolygon" else [f["geometry"]["coordinates"]]
        rings = [[pix(np.array(r)) for r in p] for p in polys]
        xs = np.concatenate([r[0] for p in rings for r in p[:1]])
        ys = np.concatenate([r[1] for p in rings for r in p[:1]])
        bx0, bx1 = max(int(np.floor(xs.min())), 0), min(int(np.ceil(xs.max())) + 1, n)
        by0, by1 = max(int(np.floor(ys.min())), 0), min(int(np.ceil(ys.max())) + 1, n)
        if bx0 >= bx1 or by0 >= by1:
            continue                                             # outside the section
        m = np.zeros((by1 - by0, bx1 - bx0), bool)               # only the bounding box of the region
        for p in rings:
            part = np.zeros_like(m)
            rr, cc = polygon(p[0][1] - by0, p[0][0] - bx0, shape=m.shape)
            part[rr, cc] = True
            for hx, hy in p[1:]:
                rr, cc = polygon(hy - by0, hx - bx0, shape=m.shape)
                part[rr, cc] = False
            m |= part
        if not m.any():
            continue
        files = re.findall(r"'(jw\d{5}[^']*|[a-z0-9]+_[a-z]+\.fits)'", f["properties"]["frame_list"])
        reg[by0:by1, bx0:bx1][m] = len(n_exp)
        n_exp.append(len(files))
        progs.append(",".join(sorted({x[2:7] for x in files if x.startswith("jw")})) or "hst")
    np.savez_compressed(out / f"{band}_regions_{x0}_{y0}_{n}.npz", regions=reg, n_exp=np.array(n_exp), programs=np.array(progs))
    print(f"{band}: {len(n_exp)} regions in the section, {100 * (reg >= 0).mean():.1f}% of it covered", flush=True)
