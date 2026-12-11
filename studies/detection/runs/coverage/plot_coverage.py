"""UDS band-coverage overview: NIRCam band count with the best window pairs; per-band coverage thumbnails."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle

B = 64
D = Path(__file__).parent
d = np.load(D / "coverage.npz")
dm = np.load(D / "coverage_miri.npz")
pairs = json.loads((D / "pairs.json").read_text())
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
styles = {"19": ("#d62728", "all 19 NIRCam"), "18 (no F430M)": ("#ff7f0e", "18 NIRCam (no F430M)"),
          "16 (no F335M, F430M, F480M)": ("#2ca02c", "16 NIRCam (no F335M, F430M, F480M)")}
for key, (col, lab) in styles.items():
    p = pairs[key]
    for i, r in enumerate(p["pair"]):
        ax.add_patch(Rectangle((r["x0"] / 1e3, r["y0"] / 1e3), r["w"] / 1e3, r["h"] / 1e3, fill=False,
                               ec=col, lw=2.2, label=f"{lab}: 2 x {r['w']}x{r['h']} px" if i == 0 else None))
for i, (x0, y0) in enumerate([(10944, 5760), (19776, 5568)]):
    ax.add_patch(Rectangle((x0 / 1e3, y0 / 1e3), 6.144, 3.072, fill=False, ec="k", lw=1.4, ls="--",
                           label="v19 regions (cancelled): 2 x 6144x3072 px" if i == 0 else None))
ax.add_patch(Rectangle((12.8, 5.76), 8.192, 8.192, fill=False, ec="k", lw=3.0,
                       label="v20 default section: 8192x8192 px at (12800, 5760), 16 NIRCam + 3 ACS"))
ax.plot([], [], ls=":", c="0.45", label="MIRI F770W footprint")
ax.plot([1.5, 1.5 + 7.5], [1.2, 1.2], c="k", lw=2)
ax.text(5.25, 1.5, "5 arcmin", ha="center", fontsize=9)
ax.set_xlabel("x [1000 px, 40 mas]")
ax.set_ylabel("y [1000 px, 40 mas]")
ax.set_title("MINERVA UDS: NIRCam bands covered (gray < 16, blue 16-19) and the largest pair of disjoint windows per band set")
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
