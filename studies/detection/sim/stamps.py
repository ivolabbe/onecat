"""Per-object stamps: the same injected sources under the four detection images (OzStar, section of maxmatched_test/v01).

Injections at the chi-mean completeness limit MM_STAMP_COMPLETENESS (default 0.9: the sources a catalog is used for) of
maxmatched_test, from the chi-mean logistic fit (m50, width w: m = m50 + w ln(1/f - 1)) in the results.json files of MM_M50_FROM;
SEDs in MM_STAMP_SEDS, from maxmatched_injection.sed_library), point sources with the release PSFs, at 5 isolated (more than 25 px from any segment
of the NIRCam opt stack detection) and 5 crowded positions (3-8 px outside a segment edge) per source type, never
inside a segment. Outcome per image: detected (own object within 2.5 px), blended (the position lies in the segment
of an object farther away) or missed. Each row: the science stamp of the injected band, then the chi-mean, LW stack, NIRCam opt stack
and max-matched images of the same injection, with the 0.32" aperture, the SEP segment of the matched detection and a
numbers band (detected, blended or missed; S/N in a D032 aperture, 0.32" diameter, with the noise of empty D032 apertures on
the same image; isophotal area in pixels). Writes stamps_<sed>.png, stamps.json.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import sep

sys.argv = [sys.argv[0], sys.argv[1] if len(sys.argv) > 1 else "."]
import maxmatched_injection as mi  # noqa: E402  (paths, bands, chi_mean, linear_stack, kernel, detection settings)
from mm_onecat import (BAND_EDGES, max_matched_arrays, noise_region_factors, rescaled_rms,  # noqa: E402
                         smoothed_template, template_bank)

OUT = Path(sys.argv[1])
CACHE = Path(os.environ.get("MM_CACHE", str(OUT)))
_R = json.load(open(os.environ.get("MM_KEFF_FROM", str(CACHE / "results.json"))))    # the injection run's max-matched settings
K_EFF, MM_SIG, MM_THR = float(_R["k_eff"]), np.array(_R["max_matched"]["sigmas"]), float(_R["max_matched"]["thresh_detect"])
mi.MM.update(k_eff=K_EFF, sigmas=MM_SIG, thresh_detect=MM_THR, thresh_flag=float(_R["max_matched"]["thresh_flag"]),
             sigma_opt=float(_R["max_matched"]["sigma_opt"]), thresh_opt=float(_R["max_matched"]["thresh_opt"]),
             sigma_ref=float(_R["max_matched"]["sigma_ref"]))
mi.CAL.update(_R.get("thresholds", {}).get("equal_purity", {}))       # equal-purity thresholds of the injection run
FRAC = float(os.environ.get("MM_STAMP_COMPLETENESS", "0.9"))
M50 = {}                                                            # SED: (band, magnitude at chi-mean completeness FRAC)
for _f in os.environ.get("MM_M50_FROM", str(CACHE / "results.json")).split(","):
    for _k, _v in json.load(open(_f))["results"].items():
        _fit = _v["logistic"]["chi_mean"]
        if _fit["m50"] is None or _fit["width"] is None:                 # later files override earlier ones
            continue
        M50[_k] = (_v["normalization_band"], round(float(_fit["m50"] + _fit["width"] * np.log(1 / FRAC - 1)), 2))
STAMP_SEDS = os.environ.get("MM_STAMP_SEDS", "line_f335m,continuum_z9").split(",")
HALF, SHOW, NSEL = 64, 18, 5                                         # stamps of 2 x 18 px = 1.44"
R_AP = 4.0                                                         # D032: 0.32" diameter at 0.04"/px
SCHEMES = [("chi_mean", "Chi-mean (cur)", "#ec4647"), ("lw_stack", "LW stack (cur)", "#f2a600"),
           ("nircam_opt", "NIRCam opt stack (prop)", "#257de0"), ("max_matched", "Max-matched EL (prop)", "#00b894")]


def outline(ax, mask: np.ndarray, color: str, lw: float = 1.3, up: int = 8) -> None:
    """Outline a segment along the outer edges of its pixels, 2/up px outside them, so the line covers no segment pixel."""
    from scipy.ndimage import binary_dilation
    big = binary_dilation(np.kron(mask.astype(np.uint8), np.ones((up, up), np.uint8)).astype(bool), iterations=2)
    ny, nx = mask.shape
    xs, ys = (np.arange(nx * up) + 0.5) / up - 0.5, (np.arange(ny * up) + 0.5) / up - 0.5   # subpixel centers, imshow units
    ax.contour(xs, ys, big.astype(float), levels=[0.5], colors=[color], linewidths=lw)


def extract(img, key=None):
    """SEP as in the injection run (its thresholds; pre-smoothed images without a filter), with the segmentation map."""
    return mi.detect(img, key, segmentation_map=True)


def main() -> None:
    B = mi.BANDS
    ib = {b: i for i, b in enumerate(B)}
    scis, rmss, rms0, whts = [], [], [], []
    for b in B:
        s, w = np.load(CACHE / "section" / f"{b}_sci.npy"), np.load(CACHE / "section" / f"{b}_wht.npy")
        if (w > 0).mean() > 0.05:
            th, fa = noise_region_factors(s, w, 3)
            r = rescaled_rms(w, th, fa).astype(np.float32)
        else:
            r = np.full(w.shape, np.inf, np.float32)
        scis.append(s); rmss.append(r); whts.append(w)
        rms0.append(np.where(w > 0, 1 / np.sqrt(np.where(w > 0, w, 1)), np.inf).astype(np.float32))
    names, W = template_bank(B)
    psf = {b: mi.fits.getdata(mi.BASE / "psfs" / f"{b}_psf_norm.fits").astype(np.float32) for b in B}
    psf = {b: p / p.sum() for b, p in psf.items()}
    kern = mi.matching_kernels(psf)                                 # bands PSF-matched to F444W, as in the injection run
    from scipy.signal import fftconvolve
    prof, prof_m = mi.source_profiles(psf, kern)                     # the injection run's source, native and PSF-matched
    scis_m, rmss_m = mi.psf_match(scis, whts, kern)
    w_opt = np.array([1.0 if (b not in mi.ACS and BAND_EDGES[b][0] >= 1.0) else 0.0 for b in B])   # z7
    w_lw = [1.0 if b in ("f277w", "f356w", "f444w") else 0.0 for b in B]

    def images(sc, rr, r0, scm, rrm):
        return {"chi_mean": mi.chi_mean(sc, rr), "lw_stack": mi.linear_stack(sc, r0, w_lw),
                "nircam_opt": smoothed_template(scm, rrm, w_opt, mi.KERNEL, mi.MM["sigma_opt"]),
                "max_matched": max_matched_arrays(scm, rrm, W, mi.KERNEL, mi.DET["thresh"], K_EFF, MM_SIG, mi.MM["sigma_ref"])[0]}

    full = images(scis, rmss, rms0, scis_m, rmss_m)
    from astropy.stats import sigma_clipped_stats
    noise = {k: sigma_clipped_stats(v[::3, ::3][v[::3, ::3] != 0], sigma=3.0)[1:] for k, v in full.items()}   # (median, std)
    from scipy.signal import fftconvolve
    kn = mi.KERNEL / mi.KERNEL.sum()
    as_sep = lambda img, key: img if key in mi.PRESMOOTHED else fftconvolve(img, kn, mode="same")   # the image SEP thresholds
    noise_disp = {}
    for k, v in full.items():
        f_ = as_sep(v, k)[::3, ::3]
        noise_disp[k] = sigma_clipped_stats(f_[v[::3, ::3] != 0], sigma=3.0)[1:]
    print("measured background (median, std) of the detection images:", {k: tuple(round(float(x), 3) for x in v) for k, v in noise.items()}, flush=True)
    from scipy.ndimage import distance_transform_edt
    _, segfull = extract(full["nircam_opt"], "nircam_opt")        # deepest image: the real neighbors
    edge = distance_transform_edt(segfull == 0)                    # px to the nearest segment pixel (0 inside)
    good = np.all([np.isfinite(rmss[ib[b]]) for b in mi.REQUIRED], axis=0)
    # D032 aperture noise from empty apertures (more than 8 px from any segment) on each image
    rng_e = np.random.default_rng(11)
    ey, ex = (rng_e.integers(80, mi.SIZE - 80, 20000) for _ in range(2))
    keep = good[ey, ex] & (edge[ey, ex] > 8)
    ey, ex = ey[keep][:4000].astype(float), ex[keep][:4000].astype(float)
    def ap_stats(img):
        sums = sep.sum_circle(np.ascontiguousarray(img, np.float32), ex, ey, R_AP, subpix=5)[0]
        return tuple(float(v) for v in sigma_clipped_stats(sums, sigma=3.0)[1:])     # (median, std)
    ap_noise = {k: ap_stats(v) for k, v in full.items()}
    ap_noise.update({b: ap_stats(scis[ib[b]]) for b in {v[0] for v in M50.values()}})
    print("D032 empty-aperture (median, std) from", len(ex), "apertures:", {k: tuple(round(x, 3) for x in v) for k, v in ap_noise.items()}, flush=True)
    def snr_aper(img, key):
        tot = sep.sum_circle(np.ascontiguousarray(img, np.float32), np.array([float(HALF)]), np.array([float(HALF)]), R_AP, subpix=5)[0][0]
        return float((tot - ap_noise[key][0]) / ap_noise[key][1])
    rng = np.random.default_rng(7)
    near = lambda o: len(o) and np.any(np.hypot(o["x"] - HALF, o["y"] - HALF) < 4.0)
    picks = {"isolated": [], "crowded": []}
    tries = 0
    while (len(picks["isolated"]) < 2 * NSEL or len(picks["crowded"]) < 2 * NSEL) and tries < int(os.environ.get("MM_TRIES", 200000)):
        tries += 1
        y, x = (int(v) for v in rng.integers(HALF + 60, mi.SIZE - HALF - 60, 2))
        if not good[y, x]:
            continue
        dmin = float(edge[y, x])
        kind = "isolated" if dmin > 25 else ("crowded" if 3 <= dmin <= 8 else None)
        if kind is None or len(picks[kind]) >= 2 * NSEL:
            continue
        wsl = (slice(y - HALF, y + HALF), slice(x - HALF, x + HALF))
        if any(near(mi.detect(img[wsl], k)) for k, img in full.items()):
            continue
        picks[kind].append((y, x, round(dmin, 1)))
    seds = {k: v for k, v in mi.sed_library(B)[0].items() if k in STAMP_SEDS}
    out = {}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for sed_name, sed in seds.items():
        band, m50 = M50[sed_name]
        f = 10 ** (-0.4 * (m50 - mi.ZP))
        rows = [("isolated", p) for p in picks["isolated"][:NSEL]] + [("crowded", p) for p in picks["crowded"][:NSEL]]
        if not rows:
            continue
        recs = []
        fig, axes = plt.subplots(len(rows), 5, figsize=(11.5, 2.45 * len(rows)))
        for r, (kind, (y, x, dmin)) in enumerate(rows):
            wsl = (slice(y - HALF, y + HALF), slice(x - HALF, x + HALF))
            ws = [s[wsl].copy() for s in scis]
            wr, w0 = [q[wsl] for q in rmss], [q[wsl] for q in rms0]
            wm, wrm = [q[wsl].copy() for q in scis_m], [q[wsl] for q in rmss_m]
            for b, a in sed.items():
                if a > 0:
                    p = prof[b]; c = p.shape[0] // 2
                    ws[ib[b]][HALF - c:HALF + c + 1, HALF - c:HALF + c + 1] += f * a * p
                    wm[ib[b]][HALF - c:HALF + c + 1, HALF - c:HALF + c + 1] += f * a * prof_m[b]   # the same source, PSF-matched
            sn_ref = snr_aper(ws[ib[band]], band)
            rec = {"kind": kind, "x": x, "y": y, "nearest_px": dmin, "snr_d032_ref": round(sn_ref, 2)}
            s0 = slice(HALF - SHOW, HALF + SHOW)
            ref = ws[ib[band]][s0, s0]
            rms_ref = float(np.median(wr[ib[band]][s0, s0]))
            lo, hi = -2 * rms_ref, 6 * rms_ref
            ax = axes[r, 0]
            ax.imshow(ref, origin="lower", cmap="gray_r", vmin=lo, vmax=hi)
            ax.add_patch(plt.Circle((SHOW, SHOW), R_AP, fill=False, color="#d1135f", lw=1.2))
            ax.set_title(f"{kind} #{r % NSEL + 1}: {band.upper()} {m50:.2f}", fontsize=8.5)
            ax.text(0.02, 0.02, f"S/N(D032) {sn_ref:.1f}; segment edge {dmin * 0.04:.2f}\"", transform=ax.transAxes, fontsize=7.5,
                    color="k", backgroundcolor=(1, 1, 1, 0.75))
            imgs = images(ws, wr, w0, wm, wrm)
            for c_, (key, label, col) in enumerate(SCHEMES, start=1):
                img = imgs[key]
                objs, seg = extract(img, key)
                d = np.hypot(objs["x"] - HALF, objs["y"] - HALF) if len(objs) else np.array([])
                hit = int(np.argmin(d)) if len(d) and d.min() < 2.5 else None
                peak = float(img[HALF - 2:HALF + 3, HALF - 2:HALF + 3].max())
                snr = snr_aper(img, key)
                state = "detected" if hit is not None else ("blended" if seg[HALF, HALF] > 0 else "missed")
                own = hit + 1 if hit is not None else seg[HALF, HALF]           # segment label at the position (0: none)
                npix = int((seg == own).sum()) if state != "missed" else 0    # isophotal area: pixels above the threshold
                rec[key] = {"detected": hit is not None, "state": state, "snr_d032": round(snr, 2), "peak": round(peak, 2), "npix": npix,
                            "peak_matched": round(float((peak - noise[key][0]) / noise[key][1]), 2)}
                ax = axes[r, c_]
                med, sd = noise_disp[key]
                ax.imshow((as_sep(img, key)[s0, s0] - med) / sd, origin="lower", cmap="gray_r", vmin=-1.0, vmax=4.0)   # as SEP sees it
                if state != "missed":                                   # the matched segment: outline outside its pixels
                    mask = seg[s0, s0] == (hit + 1 if hit is not None else seg[HALF, HALF])
                    outline(ax, mask, "#f5c400" if hit is not None else "#8c8c8c")   # yellow; gray if blended
                ax.add_patch(plt.Circle((SHOW, SHOW), R_AP, fill=False, color="#d1135f", lw=1.0, ls="--"))
                if r == 0:
                    ax.set_title(label, fontsize=9, color=col, fontweight="bold")
                iso = {"detected": f"\nisophotal area {npix} px", "blended": f"\nisophotal area {npix} px (shared)", "missed": ""}[state]
                ax.text(0.02, 0.02, f"{state}; S/N(D032) {snr:.1f}{iso}",
                        transform=ax.transAxes, fontsize=7.5, color={"detected": "k", "blended": "#8a5a00", "missed": "#b00020"}[state],
                        backgroundcolor=(1, 1, 1, 0.75), fontweight="normal" if state == "detected" else "bold")
            for ax in axes[r]:
                ax.set_xticks([]); ax.set_yticks([])
            recs.append(rec)
        fig.suptitle(mi.TITLES[sed_name] +
                     f" at the chi-mean {100 * FRAC:.0f}% completeness limit ({band.upper()} = {m50:.2f} AB); stamps 1.44\"\n"
                     f"Science -2 to 6 sigma; detection images as SEP thresholds them (chi-mean and LW stack after its filter), -1 to 4 times their noise\n"
                     f"S/N in a 0.32\" aperture (D032), noise from empty D032 apertures",
                     fontsize=10, y=0.997)
        fig.tight_layout(rect=(0, 0, 1, 0.975))
        fig.savefig(OUT / f"stamps_{sed_name}.png", dpi=110)
        plt.close(fig)
        out[sed_name] = {"band": band, "mag": m50, "chi_mean_completeness": FRAC, "rows": recs,
                         "detected": {k: int(sum(r_[k]["detected"] for r_ in recs)) for k, _, _ in SCHEMES}}
        print(sed_name, out[sed_name]["detected"], flush=True)
    out["background"] = {k: [round(float(x), 4) for x in v] for k, v in noise.items()}
    out["d032_empty_apertures"] = {"n": int(len(ex)), "median_std": {k: [round(x, 4) for x in v] for k, v in ap_noise.items()}}
    (OUT / "stamps.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
