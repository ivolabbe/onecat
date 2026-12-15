"""Figures of the onecat atlas page (docs/atlas): one detection run on a 2048^2 crop of the UDS 8192^2 section
(F250M, F277W, F356W, F444W, with their overlap region maps) and the release PSFs.

    python docs/atlas/make_figures.py <section cache> <psf dir> <run dir>

<section cache>: the 8192^2 section with exposure-layout region maps (<band>_{sci,wht,regions}.npy);
<psf dir>: <band>_psf_norm.fits; <run dir>: G, segmentation, catalog, purity table and numbers.json (versioned, outside
the repository). The PNGs go to docs/atlas/img.
"""
import json
import logging
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
from astropy.io import fits

import onecat as oc
from onecat import noise
from onecat.detimage import DetectionImage
from onecat.inject import render_unit_bands
from onecat.logs import setup_logging
from onecat.pipeline import CatalogConfig, make_catalog
from onecat.purity import PastroCurve, threshold_for_pastro
from onecat.significance import gaussian_kernel

matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = logging.getLogger("atlas")
BANDS = ["f250m", "f277w", "f356w", "f444w"]
COBALT, ORANGE, GRAY, INK = "#1240e0", "#e8590c", "#8a94a8", "#111111"
RAMP = ["#9db0f5", "#6683ee", "#3a5ce6", "#1240e0"]          # wavelength order, light to dark
CROP = 2048
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555",
                     "axes.labelcolor": INK, "xtick.color": "#444", "ytick.color": "#444", "savefig.dpi": 150,
                     "figure.dpi": 100, "axes.titlesize": 12, "axes.titleweight": "normal"})


def pick_crop(cache: Path) -> tuple[int, int]:
    """The 2048^2 crop on a 1024 px grid with full coverage in every band and the most F250M overlap regions."""
    reg = np.load(cache / "f250m_regions.npy", mmap_mode="r")
    whts = [np.load(cache / f"{b}_wht.npy", mmap_mode="r") for b in BANDS]
    best, n_best = (0, 0), -1
    for y0 in range(0, reg.shape[0] - CROP + 1, 1024):
        for x0 in range(0, reg.shape[1] - CROP + 1, 1024):
            cov = min(float(np.mean(w[y0:y0 + CROP:8, x0:x0 + CROP:8] > 0)) for w in whts)
            n = len(np.unique(reg[y0:y0 + CROP:8, x0:x0 + CROP:8]))
            if cov > 0.98 and n > n_best:
                best, n_best = (y0, x0), n
    log.info("crop at (y, x) = %s: %d F250M overlap regions", best, n_best)
    return best


def load(cache: Path, y0: int, x0: int) -> oc.Bands:
    sl = np.s_[y0:y0 + CROP, x0:x0 + CROP]
    get = lambda b, k: np.array(np.load(cache / f"{b}_{k}.npy", mmap_mode="r")[sl])
    return oc.Bands.from_arrays({b: get(b, "sci") for b in BANDS}, {b: get(b, "wht") for b in BANDS},
                                regions={b: get(b, "regions") for b in BANDS})


def widths(bands: oc.Bands, kernel: np.ndarray, mask: np.ndarray) -> dict:
    """Per band: pixel and kernel widths of the S/N for rms = 1/sqrt(wht) on blank sky, kappa, and rho(d)."""
    out = {}
    for i, b in enumerate(bands.names):
        sci, wht = bands.read_band(i)
        valid = (wht > 0) & mask
        zp, zk = noise.matched_snr(sci, wht), noise.matched_snr(sci, wht, kernel)
        fp, fk = noise.lower_half_sigma(zp[valid])[1], noise.lower_half_sigma(zk[valid])[1]
        rho = noise.pixel_autocorrelation(zp / fp, valid, r=6, size=CROP)
        out[b] = {"factor_pixel": fp, "factor_kernel": fk, "kappa": fk / fp, "rho_x": rho[6, 6:].tolist(),
                  "kappa_rho": noise.correlation_factor(kernel, rho)}
        log.info("%s: factor pixel %.3f, kernel %.3f, kappa %.3f (from rho to 6 px: %.3f)", b, fp, fk, fk / fp,
                 out[b]["kappa_rho"])
    return out


def fig_kappa(k: np.ndarray, w: dict, img: Path) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1, 1.4, 1.2]})
    ax[0].imshow(k, cmap="Blues", origin="lower", extent=[-7.5, 7.5, -7.5, 7.5])
    ax[0].set_title("K: 4 px Gaussian, 15 × 15 px")
    ax[0].set_xlabel("offset (px)")
    ax[0].spines[["top", "right"]].set_visible(True)
    a = np.array([np.sum(k[:, : k.shape[1] - d] * k[:, d:]) for d in range(7)])
    d = np.arange(7)
    ax[1].plot(d, a / a[0], color=INK, lw=2, ls="--")
    ax[1].text(3.15, 0.5, "A(d)/A(0), the kernel's", color=INK, fontsize=10)
    for b, c in zip(BANDS, RAMP):
        ax[1].plot(d, w[b]["rho_x"], color=c, lw=2, marker="o", ms=4, label=b.upper())
    ax[1].legend(frameon=False, loc="upper right", fontsize=10, title="ρ(d) of the data", title_fontsize=10)
    ax[1].axhline(0, color="#bbb", lw=0.8)
    ax[1].set_xlim(0, 6.2)
    ax[1].set_xlabel("lag d along x (px)")
    ax[1].set_ylabel("autocorrelation")
    ax[1].set_title("autocorrelation on blank sky")
    kap = [w[b]["kappa"] for b in BANDS]
    y = np.arange(len(BANDS))
    ax[2].barh(y, kap, color=RAMP, height=0.6)
    for yi, v in zip(y, kap):
        ax[2].text(v + 0.03, yi, f"{v:.2f}", va="center", fontsize=10)
    ax[2].axvline(1.0, color=GRAY, lw=1)
    ax[2].text(1.03, -0.62, "white noise", color="#555", fontsize=9)
    ax[2].set_yticks(y, [b.upper() for b in BANDS])
    ax[2].set_xlim(0, 2.6)
    ax[2].set_ylim(-0.8, len(BANDS) - 0.5)
    ax[2].set_xlabel("κ = width of z / width of sci √w")
    ax[2].set_title("κ per band")
    fig.tight_layout()
    fig.savefig(img / "kappa.png")
    plt.close(fig)


def region_widths(z: np.ndarray, labels: np.ndarray, blank: np.ndarray) -> dict:
    """Width of z per overlap region on blank sky (regions with at least 5000 blank pixels)."""
    out = {}
    for r in np.unique(labels[labels >= 0]):
        v = z[(labels == r) & blank]
        if v.size >= 5000:
            out[int(r)] = noise.lower_half_sigma(v)[1]
    return out


def as_map(values: dict, labels: np.ndarray) -> np.ndarray:
    out = np.full(labels.shape, np.nan, np.float32)
    for r, v in values.items():
        out[labels == r] = v
    return out


def fig_regions(bands: oc.Bands, kernel: np.ndarray, blank: np.ndarray, img: Path) -> dict:
    i = bands.names.index("f250m")
    (sci, wht), lab = bands.read_band(i), bands.region_window(i)
    z = noise.matched_snr(sci, wht, kernel)
    valid = (wht > 0) & blank
    yy, xx = np.indices(z.shape)
    half_a = ((yy // 64 + xx // 64) % 2) == 0                     # factors from half A, widths on half B
    factors = region_widths(z, lab, valid & half_a)
    b_w = region_widths(z, lab, valid & ~half_a)
    keep = sorted(set(factors) & set(b_w))
    med = float(np.median([b_w[r] for r in keep]))
    rel_before = {r: b_w[r] / med for r in keep}
    rel_after = {r: b_w[r] / factors[r] for r in keep}
    before, after = as_map(rel_before, lab), as_map(rel_after, lab)
    step = 4
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.9))
    ax[0].imshow(np.log10(np.where(wht > 0, wht, np.nan))[::step, ::step], cmap="Greys", origin="lower")
    ax[0].set_title("F250M weight (log)")
    rng = np.random.default_rng(3)
    perm = rng.permutation(lab.max() + 2)
    ax[1].imshow(np.where(lab >= 0, perm[lab + 1], np.nan)[::step, ::step], cmap="tab20", origin="lower",
                 interpolation="nearest")
    ax[1].set_title(f"overlap regions ({len(np.unique(lab[lab >= 0]))})")
    for a, m, t in ((ax[2], before[::step, ::step], "width of z, rms = 1/√w"),
                    (ax[3], after[::step, ::step], "width of z / region factor")):
        im = a.imshow((m - 1) * 100, cmap="RdBu_r", vmin=-20, vmax=20, origin="lower", interpolation="nearest")
        a.set_title(t)
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
        a.spines[["top", "right"]].set_visible(True)
    fig.subplots_adjust(left=0.01, right=0.9, wspace=0.05)
    cb = fig.colorbar(im, cax=fig.add_axes([0.915, 0.17, 0.012, 0.66]))
    cb.set_label("width / reference − 1 (%)")
    fig.savefig(img / "regions.png")
    plt.close(fig)
    rb, ra = np.array([rel_before[r] for r in keep]), np.array([rel_after[r] for r in keep])
    return {"f250m_regions": len(np.unique(lab[lab >= 0])), "f250m_regions_scored": len(keep),
            "width_rms_before_pct": float(100 * np.std(rb)), "width_rms_after_pct": float(100 * np.std(ra - 1)),
            "width_range_before": [float(rb.min()), float(rb.max())]}


def outlines(ax, seg: np.ndarray, color: str) -> None:
    ax.contour(seg > 0, levels=[0.5], colors=color, linewidths=0.8, origin="lower")


def fig_detection(bands: oc.Bands, det: DetectionImage, neg: DetectionImage, seg, seg_neg, img: Path) -> None:
    n = 384
    o = seg_neg.objects
    j = int(np.argmax([neg.g[int(round(yy)), int(round(xx))] for yy, xx in zip(o["y"], o["x"])]))
    y0 = int(np.clip(round(o["y"][j]) - n // 2, 0, det.g.shape[0] - n))
    x0 = int(np.clip(round(o["x"][j]) - n // 2, 0, det.g.shape[1] - n))
    sl = np.s_[y0:y0 + n, x0:x0 + n]
    i = bands.names.index("f444w")
    sci = bands.read_band(i)[0][sl]
    s = np.nanpercentile(sci, 99.5)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
    ax[0].imshow(np.arcsinh(sci / (0.05 * s)), cmap="Greys", origin="lower", vmin=-0.5, vmax=np.arcsinh(20))
    ax[0].set_title("F444W science")
    ax[1].imshow(det.g[sl], cmap="Greys", origin="lower", vmin=-3, vmax=12)
    outlines(ax[1], seg.segmap[sl], COBALT)
    ax[1].set_title(f"G with segments above {det.thresh_sigma:.2f}σ")
    ax[2].imshow(neg.g[sl], cmap="Greys", origin="lower", vmin=-3, vmax=12)
    outlines(ax[2], seg_neg.segmap[sl], ORANGE)
    ax[2].set_title("G of the negated bands, same threshold")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
        a.spines[["top", "right"]].set_visible(True)
    fig.tight_layout()
    fig.savefig(img / "detection.png")
    plt.close(fig)


def fig_pastro(snr_d: np.ndarray, snr_n: np.ndarray, t: float, img: Path) -> dict:
    edges = np.geomspace(3.0, 30.0, 25)
    nd, nn = np.histogram(snr_d, edges)[0], np.histogram(snr_n, edges)[0]
    c = np.sqrt(edges[1:] * edges[:-1])
    curve = PastroCurve(snr_d, snr_n, n_min=20)
    ts = np.geomspace(3.2, 12.0, 60)
    p = np.array([curve(x)[0] for x in ts])
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    ax[0].step(c, np.where(nd > 0, nd, np.nan), where="mid", color=COBALT, lw=2)
    ax[0].step(c, np.where(nn > 0, nn, np.nan), where="mid", color=ORANGE, lw=2)
    ax[0].text(13, nd[np.searchsorted(c, 13)] * 1.6, "data", color=COBALT)
    ax[0].text(6.3, 12, "negated data", color=ORANGE)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_ylim(0.7, None)
    ax[0].set_xlabel("det_snr")
    ax[0].set_ylabel("detections per bin")
    for a in ax:
        a.axvline(t, color=INK, lw=1, ls=":")
        a.set_xticks([3, 4, 5, 7, 10, 20], ["3", "4", "5", "7", "10", "20"])
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].plot(ts, p, color=COBALT, lw=2)
    ax[1].axhline(0.8, color=GRAY, lw=1)
    ax[1].text(9, 0.75, "p_astro = 0.8", color="#555", fontsize=10)
    ax[1].text(t * 1.02, 0.05, f"threshold det_snr {t:.2f}", fontsize=10)
    ax[1].set_xscale("log")
    ax[1].set_xticks([3, 4, 5, 7, 10], ["3", "4", "5", "7", "10"])
    ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_ylim(0, 1.02)
    ax[1].set_xlabel("det_snr")
    ax[1].set_ylabel("p_astro = 1 − N_neg / N_data")
    fig.tight_layout()
    fig.savefig(img / "pastro.png")
    plt.close(fig)
    return {"n_data_above_t": int(np.sum(snr_d >= t)), "n_neg_above_t": int(np.sum(snr_n >= t))}


def fig_inject(psf_dir: Path, kernel: np.ndarray, img: Path) -> None:
    show = ["f090w", "f150w", "f277w", "f444w"]
    psfs = [fits.getdata(psf_dir / f"{b}_psf_norm.fits").astype(np.float64) for b in show]
    stamps = render_unit_bands("sersic", 1.75, 1.0, 0.6, 0.5, 20.0, 20.0, (41, 41), psfs)
    fig, ax = plt.subplots(1, len(show) + 1, figsize=(13, 3.1))
    vmax = max(s.max() for s in stamps)
    zoom = np.s_[10:31, 10:31]
    for a, s, b in zip(ax, stamps, show):
        a.imshow(s[zoom], cmap="Blues", origin="lower", vmin=0, vmax=vmax)
        a.set_title(f"{b.upper()}: peak {s.max():.3f}")
    kk = np.zeros((41, 41))
    h = kernel.shape[0] // 2
    kk[20 - h:20 + h + 1, 20 - h:20 + h + 1] = kernel
    ax[-1].imshow(kk[zoom], cmap="Greys", origin="lower", vmin=0, vmax=vmax)
    ax[-1].set_title("detection kernel K")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
        a.spines[["top", "right"]].set_visible(True)
    fig.tight_layout()
    fig.savefig(img / "inject.png")
    plt.close(fig)


def main(cache: Path, psf_dir: Path, run: Path) -> None:
    run.mkdir(parents=True, exist_ok=True)
    setup_logging(run / "onecat.log")
    img = Path(__file__).parent / "img"
    img.mkdir(exist_ok=True)
    y0, x0 = pick_crop(cache)
    bands = load(cache, y0, x0).remove_bad_pixels()
    kernel = gaussian_kernel(4.0, 15)
    bank = oc.default_bank(bands.names)
    cfg = oc.DetectConfig()
    res = make_catalog(bands, bank, cfg, oc.SegmentConfig(), CatalogConfig(), path=run / "g.fits")
    det = res.det
    seg = oc.segment(det.g, det.thresh_sigma, oc.SegmentConfig())
    neg = DetectionImage.build(bands, bank, negate=True, like=det)
    seg_neg = oc.segment(neg.g, det.thresh_sigma, oc.SegmentConfig())
    blank = noise.blank_sky(det.g, np.isfinite(det.g) & (det.g != 0)).mask
    w = widths(bands, kernel, blank)
    fig_kappa(kernel, w, img)
    reg = fig_regions(bands, kernel, blank, img)
    fig_detection(bands, det, neg, seg, seg_neg, img)
    scan = make_scan(bands, bank, det)
    t = threshold_for_pastro(scan[0], scan[1], 0.8, 3.0)
    pa = fig_pastro(scan[0], scan[1], t, img)
    fig_inject(psf_dir, kernel, img)
    nums = {"crop_yx_in_section": [y0, x0], "section": "UDS 8192^2 at (9903, 9903)", "bands": BANDS,
            "thresh_sigma_G": det.thresh_sigma, "thresh_det_snr": float(det.thresh_flag), "pastro_threshold": t,
            "n_catalog": len(seg.objects), "n_negated_at_threshold": len(seg_neg.objects), "widths": w, **reg, **pa,
            "n_templates": len(bank)}
    (run / "numbers.json").write_text(json.dumps(nums, indent=1))
    log.info("wrote %s and the figures in %s", run / "numbers.json", img)


def make_scan(bands: oc.Bands, bank: list, det: DetectionImage) -> tuple[np.ndarray, np.ndarray]:
    """det_snr of the data and negated detections at a 3 sigma scan on G (the same experiment as the catalog)."""
    from dataclasses import replace

    from onecat.catalog import detection_columns

    out = []
    for neg in (False, True):
        d = DetectionImage.build(bands, bank, negate=neg, like=replace(det, thresh_sigma=3.0))
        s = oc.segment(d.g, 3.0, oc.SegmentConfig())
        out.append(np.asarray(detection_columns(s.segmap, d, oc.SegmentConfig().minarea)["det_snr"], float))
    return out[0], out[1]


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
