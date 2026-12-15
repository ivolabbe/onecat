"""The exposure overlap regions of one band on a section (its regionmap region map, drawn as regionmap draws it) and
the noise factor onecat measures in each region, from an onecat aperpy --region run (its section/ cache and meta).

usage: python region_figure.py <onecat section dir> <band region GeoJSON> <band> <out.png>
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection


def main(section: Path, geojson: Path, band: str, out: Path) -> None:
    from regionmap import RegionMap

    g = next(section.glob("*_onecat.fits"))
    wcs = WCS(fits.getheader(g))
    sci = np.load(section / "section" / f"{band}_sci.npy")
    wht = np.load(section / "section" / f"{band}_wht.npy")
    reg = np.load(section / "section" / f"{band}_regions.npy")
    meta = json.loads(g.with_name(g.name.replace(".fits", "_meta.json")).read_text())
    nf = meta["noise"][meta["bands"].index(band)]
    factors = np.asarray(nf["region_factors"], float)
    ny, nx = sci.shape

    rm = RegionMap.from_geojson(geojson)
    polys, nexp = [], []
    for geom, frames in zip(rm.regions.geometry, rm.regions["frame_list"], strict=True):
        for part in getattr(geom, "geoms", [geom]):
            x, y = wcs.all_world2pix(*np.asarray(part.exterior.coords).T, 0)
            if x.max() < 0 or y.max() < 0 or x.min() > nx or y.min() > ny:
                continue
            polys.append(np.c_[x, y])
            nexp.append(len(re.findall(r"_rate\.fits|_cal\.fits", str(frames))) or 1)
    nexp = np.asarray(nexp)

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(10, 4.6))
    good = wht > 0
    lo, hi = np.percentile(sci[good], [1, 99.7])
    a0.imshow(np.arcsinh((sci - lo) / (0.05 * (hi - lo))), origin="lower", cmap="Greys", interpolation="nearest")
    bounds = np.arange(nexp.min() - 0.5, nexp.max() + 1.5)
    norm = matplotlib.colors.BoundaryNorm(bounds, plt.get_cmap("Blues").N)
    pc = PolyCollection(polys, array=nexp, cmap="Blues", norm=norm, alpha=0.45, edgecolors="white", linewidths=0.6)
    a0.add_collection(pc)
    cb = fig.colorbar(pc, ax=a0, fraction=0.046, pad=0.02, ticks=np.arange(nexp.min(), nexp.max() + 1))
    cb.set_label("exposures in the region")
    a0.set_title(f"{band.upper()}: {len(polys)} exposure overlap regions (regionmap)", fontsize=10)

    fmap = np.where(good & (reg >= 0) & (reg < len(factors)), factors[np.clip(reg, 0, len(factors) - 1)], np.nan)
    im = a1.imshow(fmap, origin="lower", cmap="viridis", interpolation="nearest")
    a1.add_collection(PolyCollection(polys, facecolors="none", edgecolors="white", linewidths=0.4))
    cb = fig.colorbar(im, ax=a1, fraction=0.046, pad=0.02)
    cb.set_label("noise / weight-map rms")
    a1.set_title(f"onecat noise factor per region: {np.nanmin(fmap):.2f}-{np.nanmax(fmap):.2f}", fontsize=10)
    for a in (a0, a1):
        a.set(xlim=(0, nx), ylim=(0, ny), xticks=[], yticks=[])
    fig.suptitle(f"MINERVA-UDS, {nx} x {ny} px section", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("wrote", out, len(polys), "regions", f"factors {np.nanmin(fmap):.3f}-{np.nanmax(fmap):.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
