"""Practical examples of the source support on real data: detection segments, a fixed 1.5 sigma growth, rings, and the
PSF support plus rings, on the F444W detection map of the UDS 1024^2 patch (seg_methods.py).

    PYTHONPATH=<onecat>/src:<onecat>/validation python seg_rings_examples.py <section dir> <output dir>

Writes rings_examples.png (cutouts of six kinds of source with the four outlines), rings_support.png (support area
against peak S/N for every source of the patch) and examples.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from seg_methods import T_DET, prepare, segmentations

SHOW = [("det", "detection segment (T = 4)", "#222222"), ("g3", "grown to 3σ per pixel", "#1f77b4"),
        ("rings3", "rings, 3σ per ring", "#2ca02c"), ("rings", "rings, 2σ per ring", "#ff7f0e")]


def pick(objects, segmap) -> list[tuple[str, int]]:
    """One source of each kind (label, 1-based): by peak and area of the detection segment."""
    peak = np.asarray(objects["peak"], float)
    npix = np.asarray(objects["npix"], float)
    ys, xs = np.asarray(objects["ypeak"]), np.asarray(objects["xpeak"])
    inner = (ys > 70) & (ys < segmap.shape[0] - 70) & (xs > 70) & (xs < segmap.shape[1] - 70)
    out = []

    def best(name, ok, key):
        idx = np.flatnonzero(ok & inner)
        if len(idx):
            out.append((name, int(idx[np.argmin(key[idx])]) + 1))

    best("faint compact (peak ~6)", (peak > 5) & (peak < 7), npix)
    best("moderate (peak ~20)", (peak > 15) & (peak < 30), np.abs(peak - 20))
    d0 = np.hypot(xs[:, None] - xs[None], ys[:, None] - ys[None]) + np.eye(len(xs)) * 1e9
    alone = d0.min(axis=1) > 20                                   # no other detection within 20 px (not a deblend child)
    best("bright compact (peak 200-2000)", (peak > 200) & (peak < 2000) & alone, npix)
    best("extended (largest area, peak < 100)", peak < 100, -npix)
    # a close pair: two segments whose peaks are within 12 px
    d = np.hypot(xs[:, None] - xs[None], ys[:, None] - ys[None]) + np.eye(len(xs)) * 1e9
    i = np.flatnonzero(inner & (d.min(axis=1) < 12) & (peak > 8) & (peak < 200))
    if len(i):
        out.append(("close pair", int(i[np.argmax(peak[i])]) + 1))
    best("brightest", np.ones(len(peak), bool), -peak)
    return out


def main() -> None:
    from onecat import SegmentConfig
    from onecat.segment import segment

    section, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    prep = prepare(section)
    d = prep["d"]
    seg = segment(d, T_DET, SegmentConfig())
    segs = segmentations(d, seg, prep["acf"], prep["profile"], [m for m, _, _ in SHOW])
    examples = pick(seg.objects, seg.segmap)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10.4))
    info = []
    for ax, (name, lab) in zip(axes.flat, examples, strict=False):
        o = seg.objects[lab - 1]
        py, px = int(o["ypeak"]), int(o["xpeak"])
        h = 60
        win = (slice(py - h, py + h + 1), slice(px - h, px + h + 1))
        ax.imshow(np.arcsinh(d[win] / 2), origin="lower", cmap="gray_r", vmin=-0.5, vmax=4)
        row = {"kind": name, "label": lab, "peak": round(float(o["peak"]), 1)}
        for m, lab_m, c in SHOW:
            sm = segs[m].segmap[win]
            ax.contour((sm == lab).astype(float), levels=[0.5], colors=c, linewidths=1.3)
            row[f"npix_{m}"] = int((segs[m].segmap == lab).sum())
        ax.set_title(f"{name}\npeak {o['peak']:.0f}σ; area " +
                     " / ".join(str(row[f'npix_{m}']) for m, _, _ in SHOW) + " px", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        info.append(row)
    handles = [plt.Line2D([], [], color=c, lw=2, label=lab_m) for _, lab_m, c in SHOW]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=11)
    fig.suptitle("Source support on the F444W detection map (UDS, 120 px = 4.8″ cutouts, real noise)")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97)); fig.savefig(out / "rings_examples_3sigma.png", dpi=100); plt.close(fig)

    # support area against peak for every source of the patch
    peak = np.asarray(seg.objects["peak"], float)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for m, lab_m, c in SHOW:
        area = np.bincount(segs[m].segmap.ravel(), minlength=len(seg) + 1)[1:]
        ax.scatter(peak, area, s=7, color=c, alpha=0.6, label=lab_m)
    pr = prep["profile"]
    nu = np.geomspace(4, peak.max(), 50)
    ax.plot(nu, [(v * pr >= 1.0).sum() for v in nu], color="0.5", ls="--", lw=1, label="point source, ν·P ≥ 1σ")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("peak S/N on the detection map"); ax.set_ylabel("segment area (px)")
    ax.legend(fontsize=8, frameon=False); ax.set_title(f"{len(seg)} sources of the patch")
    fig.tight_layout(); fig.savefig(out / "rings_support_3sigma.png", dpi=110); plt.close(fig)
    (out / "examples.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
