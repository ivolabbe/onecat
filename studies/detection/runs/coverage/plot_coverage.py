"""UDS band-coverage overview: NIRCam band count with the default simulation regions; per-band coverage thumbnails.

Usage: python plot_coverage.py [<dir with coverage.npz and coverage_miri.npz>]   (default: this directory)
Default regions (2026-12-13): both centered on image pixel (14500, 14500); small 2000 x 2000 px (80 arcsec) at
(13500, 13500), large 8192 x 8192 px at (10404, 10404); x0, y0 zero-based, as MM_REGIONS takes them.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle

B = 64
D = Path(__file__).parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else D
d = np.load(SRC / "coverage.npz")
dm = np.load(SRC / "coverage_miri.npz")
REGIONS = {"large": (10404, 10404, 8192, "k", 3.0), "small": (13500, 13500, 2000, "#e03e45", 2.4)}   # x0, y0, size
ACS = ["f435w", "f606w", "f775w", "f814w", "f850lp"]
NRC = [k for k in d.files if k not in ACS]
ny, nx = d[NRC[0]].shape
ext = [0, nx * B / 1e3, 0, ny * B / 1e3]
cnt = np.sum([d[k] >= 0.5 for k in NRC], axis=0)

fig, ax = plt.subplots(figsize=(13, 9.2))
grays = plt.get_cmap("Greys")(np.linspace(0.08, 0.38, 15))
top = [matplotlib.colors.to_rgba(c) for c in ("#c6dbef", "#6baed6", "#2171b5", "#08306b")]
cmap = ListedColormap(np.vstack([[1, 1, 1, 1], grays, top]))
norm = BoundaryNorm(np.arange(-0.5, 20.5), 20)
im = ax.imshow(cnt, origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
cb = fig.colorbar(im, ax=ax, ticks=range(20), fraction=0.035, pad=0.01)
cb.set_label("NIRCam bands covered (of 19)")
ax.contour(np.arange(nx) * B / 1e3 + 0.032, np.arange(ny) * B / 1e3 + 0.032, dm["f770w"], [0.5],
           colors="0.45", linewidths=0.8, linestyles=":")
for name, (x0, y0, n, col, lw) in REGIONS.items():
    ax.add_patch(Rectangle((x0 / 1e3, y0 / 1e3), n / 1e3, n / 1e3, fill=False, ec=col, lw=lw,
                           label=f"default region, {name}: {n} x {n} px at ({x0}, {y0}), {n * 0.04 / 60:.2f} arcmin on a side"))
ax.plot([14.5], [14.5], "+", c="k", ms=9, mew=1.5, label="center of both: image pixel (14500, 14500)")
ax.plot([], [], ls=":", c="0.45", label="MIRI F770W footprint")
ax.plot([1.5, 1.5 + 7.5], [1.2, 1.2], c="k", lw=2)
ax.text(5.25, 1.5, "5 arcmin", ha="center", fontsize=9)
ax.set_xlabel("x [1000 px, 40 mas]")
ax.set_ylabel("y [1000 px, 40 mas]")
ax.set_title("MINERVA UDS: NIRCam bands covered (gray < 16, blue 16-19) and the default simulation regions")
ax.legend(loc="upper left", fontsize=9, framealpha=0.95)
fig.tight_layout()
fig.savefig(D / "uds_nircam_count.png", dpi=110)

bands = NRC + ACS + list(dm.files)
fig, axs = plt.subplots(4, 7, figsize=(17, 8.6))
for a, k in zip(axs.flat, bands):
    m = d[k] if k in d.files else dm[k]
    a.imshow(m, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
    a.set_title(f"{k.upper()}  {np.mean(m >= 0.5):.0%}", fontsize=10)
    a.set_xticks([]); a.set_yticks([])
for a in axs.flat[len(bands):]:
    a.axis("off")
fig.suptitle("Per-band coverage (black = covered; percentage = share of the 40 mas mosaic grid)", fontsize=12)
fig.tight_layout()
fig.savefig(D / "uds_band_thumbs.png", dpi=100)
