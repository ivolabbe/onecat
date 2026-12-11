"""Why max-matched has bright detections on the negated data (v18): PSF-matching residuals around bright sources.

Reads a v18 run with section products (MM_SAVE_SECTION=1) and the section cache of the bands. For bright, compact,
isolated max-matched detections on the data it stacks, per band, the radial profile of the PSF-matched band smoothed
with the detection kernel (S/N units), each source normalized to its own center, minus the same profile of F444W: a
model PSF that differs from the real one leaves a ring there. It also draws stamps of the brightest negated
max-matched detections: the detection image on the data, the band of the winning template and F444W, both
PSF-matched and smoothed, in S/N (a negative ring in the band is the positive ring the negated data detect).

Usage: python negated_diag.py <run dir with section/ and results.json> <section cache dir> <psf dir> <out dir>
Writes profiles.json, profiles.png and negated_stamps.png into out dir.
"""
import json
import logging
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).parent))
from maxmatched_injection import KERNEL, MATCH_BAND, matching_kernels  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("negated_diag")
SHOW = ["f435w", "f090w", "f115w", "f150w", "f277w", "f444w", "f460m", "f480m"]


def snr_image(sci: np.ndarray, wht: np.ndarray, kern: np.ndarray, c_b: float, g_b: float) -> np.ndarray:
    """PSF-matched band smoothed with the detection kernel, in S/N (rms c_b g_b / sqrt(wht), sigma ||K||)."""
    kn = float(np.sqrt((KERNEL.astype(float) ** 2).sum()))
    m = fftconvolve(sci, kern, mode="same")
    ok = wht > 0
    z = np.where(ok, m * np.sqrt(np.where(ok, wht, 0)) / (c_b * g_b), 0.0)
    return (fftconvolve(z, KERNEL, mode="same") / kn).astype(np.float32)


def radial_profile(img: np.ndarray, x: float, y: float, rmax: int = 15) -> np.ndarray:
    """Azimuthal mean of img in 1 px annuli around (x, y), r = 0..rmax."""
    iy, ix = int(round(y)), int(round(x))
    cut = img[iy - rmax:iy + rmax + 1, ix - rmax:ix + rmax + 1]
    yy, xx = np.mgrid[-rmax:rmax + 1, -rmax:rmax + 1]
    r = np.hypot(yy - (y - iy), xx - (x - ix))
    return np.array([cut[(r >= i - 0.5) & (r < i + 0.5)].mean() for i in range(rmax + 1)])


def main() -> None:
    run, cache, psfdir, out = (Path(a) for a in sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads((run / "results.json").read_text())
    c_b, g_b = res["c_b"], res.get("g_b") or {}
    psf = {b: fits.getdata(psfdir / f"{b}_psf_norm.fits").astype(np.float64) for b in SHOW}
    psf = {b: p / p.sum() for b, p in psf.items()}
    kern = matching_kernels(psf)
    s = {}
    for b in SHOW:
        sci, wht = np.load(cache / f"{b}_sci.npy"), np.load(cache / f"{b}_wht.npy")
        sci[~np.isfinite(sci)] = 0
        s[b] = snr_image(sci.astype(np.float64), wht, kern[b].astype(np.float64), c_b[b], g_b.get(b, 1.0))
        log.info("%s: S/N image", b)
    d = Table.read(run / "section" / "cat_max_matched_data.fits")
    n = Table.read(run / "section" / "cat_max_matched_negated.fits")
    edge = 20
    inside = (d["x"] > edge) & (d["y"] > edge) & (d["x"] < s[MATCH_BAND].shape[1] - edge) & (d["y"] < s[MATCH_BAND].shape[0] - edge)
    pick = d[inside & (d["a"] < 3.0) & (d["near_dist"] > 15) & (d["cpeak"] > 100)]   # stars and compact sources
    log.info("bright compact isolated detections: %d", len(pick))
    prof = {b: [] for b in SHOW}
    for row in pick:
        p444 = radial_profile(s[MATCH_BAND], row["x"], row["y"])
        for b in SHOW:
            p = radial_profile(s[b], row["x"], row["y"])
            if p[0] > 20 and p444[0] > 20:                       # the band itself detected well at the center
                prof[b].append(p / p[0] - p444 / p444[0])
    summary = {b: {"n": len(v), "median_residual_over_center": np.round(np.median(v, axis=0), 4).tolist() if v else None}
               for b, v in prof.items()}
    (out / "profiles.json").write_text(json.dumps({"n_sources": len(pick), "bands": summary}, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    for b in SHOW:
        if prof[b] and b != MATCH_BAND:
            ax.plot(np.arange(16), np.median(prof[b], axis=0), label=f"{b} ({len(prof[b])})")
    ax.axhline(0, color="#222222", lw=0.3, ls=":")
    ax.set_xlabel("radius (px)")
    ax.set_ylabel("profile / center, minus F444W's")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "profiles.png")
    # hosts of the negated detections: the S/N profile of the winning band around them, out to 40 px (a negative bowl
    # in the data is what the negated data detect)
    bowl = {}
    for b in SHOW:
        sel = n[(n["template"] == f"line_{b}") & (n["x"] > 45) & (n["y"] > 45) & (n["x"] < s[b].shape[1] - 45) & (n["y"] < s[b].shape[0] - 45)]
        if len(sel) == 0:
            continue
        pr = np.array([radial_profile(s[b], r["x"], r["y"], rmax=40) for r in sel])
        rmin = np.argmin(pr[:, 3:], axis=1) + 3
        bowl[b] = {"n": len(sel), "median_profile_snr": np.round(np.median(pr, axis=0), 2).tolist(),
                   "median_min_snr_r_ge_3": round(float(np.median(pr[np.arange(len(sel)), rmin])), 2),
                   "median_radius_of_min": float(np.median(rmin)),
                   "fraction_min_below_minus1": round(float(np.mean(pr[np.arange(len(sel)), rmin] < -1)), 3)}
        log.info("hosts of negated line_%s: %s", b, {k: v for k, v in bowl[b].items() if k != "median_profile_snr"})
    (out / "bowls.json").write_text(json.dumps(bowl, indent=1))
    det = fits.getdata(run / "section" / "det_max_matched.fits")
    top = n[np.argsort(-np.asarray(n["cpeak"]))[:16]]
    cols = ["data G", "band / peak", "F444W / peak", "band - F444W"]
    fig, axes = plt.subplots(len(top), 4, figsize=(6, 1.5 * len(top)), dpi=110, squeeze=False)
    h = 30
    for i, row in enumerate(top):
        iy, ix = int(round(row["y"])), int(round(row["x"]))
        sl = (slice(iy - h, iy + h + 1), slice(ix - h, ix + h + 1))
        tb = row["template"].replace("line_", "") if row["template"].startswith("line_") else MATCH_BAND
        f = s[MATCH_BAND][sl] / s[MATCH_BAND][sl].max()
        b = s[tb][sl] / s[tb][sl].max() if tb in s else None
        panels = [(det[sl], 10), (b, 0.05), (f, 0.05), (None if b is None else b - f, 0.03)]
        for j, (im, v) in enumerate(panels):
            a = axes[i, j]
            a.set_xticks([])
            a.set_yticks([])
            if im is not None:
                a.imshow(im, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v)
            if i == 0:
                a.set_title(f"{cols[j]} (+-{v:g})", fontsize=6)
        axes[i, 1].set_ylabel(f"{row['template']}\ncpeak {row['cpeak']:.0f}", fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "negated_stamps.png")
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
