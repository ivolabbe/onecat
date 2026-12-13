"""Figure of the default template bank (onecat.default_bank) for a set of bands.

Top: the four continuum templates, flux density per band relative to the template's largest value. Bottom: the whole
bank as a matrix, one row per template and one column per band (bands ordered by wavelength, the same columns as
the top panel): the weight of each band in each template, relative to the template's largest weight.

Usage: python plot_default_bank.py <out.png> [--bands f435w,f606w,...]   (default: the 19 bands of the UDS section)
"""
from __future__ import annotations

import argparse
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import onecat as oc
from onecat.templates import _SHAPES

log = logging.getLogger("plot_default_bank")
UDS_BANDS = ("f435w,f606w,f814w,f090w,f115w,f140m,f150w,f162m,f182m,f200w,f210m,f250m,f277w,f300m,f356w,f360m,f410m,"
             "f444w,f460m")
INK, MUTE, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DROPOUT_RAMP = ("#7fdcc8", "#33c7a7", "#00a888", "#00866d", "#005e4c")   # one hue, light to dark with redshift


def series(names: list[str]) -> dict[str, tuple[str, str]]:
    """Color and label of every continuum template: flat, quiescent and little red dot in their own hues, the dropout
    templates in one hue from light to dark with their redshift (label: band and equivalent redshift)."""
    out = {"flat": ("#257de0", "flat f$_\\nu$"), "quiescent_z3": ("#f47230", "quiescent, z = 3")}
    drops = [n for n in names if n.startswith("dropout_")]
    for n, c in zip(drops, DROPOUT_RAMP[-len(drops):] if drops else (), strict=False):
        out[n] = (c, f"{n[8:].upper()} dropout, z = {_SHAPES[n]['z']:.1f}")
    out["lrd_z6"] = ("#f2a600", "little red dot, z = 6")
    return {k: v for k, v in out.items() if k in names}
FLOOR = 0.01                                                    # lower edge of the top panel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--bands", default=UDS_BANDS)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    bands = a.bands.split(",")
    lam = np.array([0.5 * sum(oc.BAND_EDGES[b]) for b in bands])
    order = np.argsort(lam, kind="stable")
    bank = oc.default_bank(bands)
    w = np.array([t.weights / t.weights.max() for t in bank])[:, order]
    names = [t.name for t in bank]
    cols = [bands[i].upper() for i in order]
    x = np.arange(len(cols))
    SERIES = series(names)

    fig, (ax, am) = plt.subplots(2, 1, figsize=(10.5, 9.6), height_ratios=(1, 1.75), sharex=True,
                                 gridspec_kw={"hspace": 0.1})
    for k, (name, (color, label)) in enumerate(SERIES.items()):
        if name not in names:
            continue
        v = w[names.index(name)]
        ok = v >= FLOOR
        ax.plot(x[ok], v[ok], "-", color=color, lw=2, zorder=3)
        ax.plot(x[ok], v[ok], "o", color=color, ms=7, mec="white", mew=1.5, zorder=4, label=label)
        ax.plot(x[~ok] + 0.1 * (k - 0.5 * (len(SERIES) - 1)), np.full((~ok).sum(), FLOOR * 1.12), "v", color=color,
                ms=5, mec="white", mew=0.8, zorder=4)              # side by side where several are below the floor
    ax.set_yscale("log")
    ax.set_ylim(FLOOR, 1.6)
    ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1.0], ["0.01", "0.03", "0.1", "0.3", "1"])
    ax.set_ylabel("flux density per band\n(relative to the largest)", color=MUTE)
    ax.set_title("Continuum templates (triangles: below 1%)", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.005, 1.02), fontsize=8.5, labelcolor=INK,
              handletextpad=0.3, borderaxespad=0.0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)

    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
    rows = [f"line in {n[5:].upper()}" if n.startswith("line_") else SERIES.get(n, (None, n))[1] for n in names]
    y = np.arange(len(rows))
    mesh = am.pcolormesh(np.arange(len(cols) + 1) - 0.5, np.arange(len(rows) + 1) - 0.5, w, cmap=cmap, vmin=0, vmax=1,
                         edgecolors="white", linewidth=1.5)
    am.invert_yaxis()
    am.set_yticks(y, rows, fontsize=9)
    am.set_xticks(x, [f"{c}\n{lam[i]:.2f}" for c, i in zip(cols, order, strict=True)], fontsize=8)
    am.set_xlabel("band and its central wavelength (µm)", color=MUTE)
    for name, (color, _) in SERIES.items():                     # the same colors as the lines above
        if name in names:
            am.plot(-0.78, names.index(name), "s", color=color, ms=7, clip_on=False, zorder=5)
    am.set_xlim(-0.5, len(cols) - 0.5)
    am.set_title("The whole bank: weight of each band in each template", loc="left", color=INK, fontsize=11)
    am.tick_params(axis="y", pad=22)                              # room for the color squares
    cb = fig.colorbar(mesh, cax=am.inset_axes([1.015, 0.0, 0.018, 1.0]))
    cb.set_label("weight relative to the template's largest", color=MUTE)
    cb.outline.set_visible(False)
    for axis in (ax, am):
        axis.tick_params(colors=MUTE, length=0)
        for side in ("top", "right", "left", "bottom"):
            axis.spines[side].set_color(AXIS if side == "bottom" and axis is ax else "none")
    fig.savefig(a.out, dpi=140, bbox_inches="tight", facecolor="white")
    log.info("wrote %s: %d templates, %d bands", a.out, len(names), len(cols))


if __name__ == "__main__":
    main()
