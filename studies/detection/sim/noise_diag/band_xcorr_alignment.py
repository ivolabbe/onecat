"""Test of the cause of the between-band correlation: for every pair of NIRCam bands, the measured correlation of the
smoothed S/N on blank sky (band_xcorr_21.json) against the share of the exposure time on the section that has, in the
other band, an exposure on the same detector at the same pointing ("aligned": the same detector pixels on the same sky
pixels in both bands). A pattern fixed in detector pixels predicts a correlation only for aligned pairs.

Exposure footprints: the detector outline projected forward through each exposure's WCS (*_wcs.csv) onto the mosaic.
Usage: python band_xcorr_alignment.py <band_xcorr_21.json> <dir with the *_wcs.csv> <a mosaic of the same grid>
       [x0 y0 size, default 11584 13952 4096]
Writes band_xcorr_alignment.json next to the correlation matrix."""
import json
import re
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS, FITSFixedWarning
from matplotlib.path import Path as MplPath

warnings.simplefilter("ignore", FITSFixedWarning)
xfile, wdir, mosaic = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
x0, y0, size = (int(v) for v in sys.argv[4:7]) if len(sys.argv) > 6 else (11584, 13952, 4096)
TOL = 0.02                                                       # arcsec: a third of a LW pixel, two thirds of a SW pixel
r = json.loads(xfile.read_text())
mos = WCS(fits.getheader(mosaic))
g = np.arange(64, size, 128)                                     # sample points of the section
cx, cy = (v.ravel() for v in np.meshgrid(x0 + g, y0 + g))


def exposures(band: str) -> dict | None:
    f = [p for p in wdir.glob("*_wcs.csv") if re.search(rf"-{band}[-_]", p.name)]
    if not f:
        return None
    t = Table.read(f[0], format="csv")
    files = [str(v) for v in t["file"]]
    det = [re.search(r"_(nrc[ab]\w*)_", v) for v in files]
    if not all(det):
        return None                                              # HST
    frac = np.zeros(len(t))
    for k, row in enumerate(t):
        h = fits.Header()
        for c in t.colnames:
            if c not in ("file", "ext") and row[c] is not np.ma.masked:
                h[c.upper()] = row[c].item() if hasattr(row[c], "item") else row[c]
        nx, ny = h["NAXIS1"], h["NAXIS2"]
        e, o = np.linspace(4, nx - 5, 9), np.linspace(4, ny - 5, 9)
        ex = np.concatenate([e, np.full(9, nx - 5.0), e[::-1], np.full(9, 4.0)])
        ey = np.concatenate([np.full(9, 4.0), o, np.full(9, ny - 5.0), o[::-1]])
        fx, fy = mos.all_world2pix(*WCS(h).all_pix2world(ex, ey, 0), 0)
        frac[k] = MplPath(np.column_stack([fx, fy])).contains_points(np.column_stack([cx, cy])).mean()
    on = frac > 0
    return {"det": np.array([d.group(1) for d in det])[on], "prog": np.array([v[2:7] for v in files])[on],
            "ra": np.asarray(t["crval1"], float)[on], "dec": np.asarray(t["crval2"], float)[on],
            "pa": np.degrees(np.arctan2(np.asarray(t["cd1_2"], float), np.asarray(t["cd2_2"], float)))[on],
            "w": (np.asarray(t["exptime"], float) * frac)[on]}   # exposure time on the section


def aligned_share(a: dict, b: dict) -> float:
    """Share of a's exposure time on the section with an exposure of b on the same detector within TOL arcsec."""
    ok = np.zeros(len(a["ra"]), bool)
    for i in range(len(ok)):
        m = (b["det"] == a["det"][i]) & (np.abs(b["pa"] - a["pa"][i]) < 0.01)
        ok[i] = m.any() and (np.hypot((b["ra"][m] - a["ra"][i]) * np.cos(np.radians(a["dec"][i])), b["dec"][m] - a["dec"][i]) * 3600).min() < TOL
    return float((a["w"] * ok).sum() / a["w"].sum())


E = {b: exposures(b) for b in r["bands"]}
E = {b: e for b, e in E.items() if e is not None and len(e["w"])}
corr = np.array(r["corr"])
out = {"tolerance_arcsec": TOL, "bands": {b: {"exposures": len(e["w"]), "programs": {str(p): round(float(e["w"][e["prog"] == p].sum() / e["w"].sum()), 3)
                                                                                    for p in sorted(set(e["prog"]))}} for b, e in E.items()}, "pairs": []}
for b, v in out["bands"].items():
    print(f"{b}: {v['exposures']:3d} exposures on the section; share of exposure time by program {v['programs']}")
for a, b in combinations(E, 2):
    chan = "same channel" if E[a]["det"][0].endswith("long") == E[b]["det"][0].endswith("long") else "SW x LW"
    s = np.sqrt(aligned_share(E[a], E[b]) * aligned_share(E[b], E[a]))            # geometric mean of the two shares
    out["pairs"].append({"pair": f"{a} x {b}", "channel": chan, "aligned_share": round(float(s), 3),
                         "corr": float(corr[r["bands"].index(a), r["bands"].index(b)])})
P = out["pairs"]
sh, rho = np.array([p["aligned_share"] for p in P]), np.array([p["corr"] for p in P])
same = np.array([p["channel"] == "same channel" for p in P])
print(f"\n{len(P)} NIRCam pairs")
for lab, m in (("SW x LW (different detectors)", ~same), ("same channel, aligned share 0", same & (sh == 0)), ("same channel, aligned share 0-0.5", same & (sh > 0) & (sh < 0.5)),
               ("same channel, aligned share 0.5-0.9", same & (sh >= 0.5) & (sh < 0.9)), ("same channel, aligned share >= 0.9", same & (sh >= 0.9))):
    if m.any():
        print(f"   {lab:36s} {int(m.sum()):3d} pairs: correlation median {100 * np.median(rho[m]):5.1f}%, range {100 * rho[m].min():5.1f} to {100 * rho[m].max():5.1f}%")
print("same-channel pairs with any aligned exposures:")
for p in sorted((p for p, s_ in zip(P, same) if s_ and p["aligned_share"] > 0), key=lambda p: -p["aligned_share"]):
    print(f"   {p['pair']:16s} aligned share {p['aligned_share']:.2f}  correlation {100 * p['corr']:5.1f}%")
out["summary"] = {"corr_of_rho_with_aligned_share_same_channel": round(float(np.corrcoef(sh[same], rho[same])[0, 1]), 3)}
print("correlation coefficient between the pair correlation and the aligned share (same channel):", out["summary"]["corr_of_rho_with_aligned_share_same_channel"])
(xfile.parent / "band_xcorr_alignment.json").write_text(json.dumps(out, indent=1))
