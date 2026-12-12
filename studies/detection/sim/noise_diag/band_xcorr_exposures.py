"""Which exposures cover each cell of band_xcorr_map.json, from the exposure WCS tables of the mosaics (*_wcs.csv),
and how the between-band correlation depends on them: the detector module, and the share of a band's exposure time
that has an exposure of the other band on the same detector at the same pointing ("aligned": the same detector pixels
on the same sky pixels in both bands, so a pattern fixed in detector pixels is common to both).
Usage: python band_xcorr_exposures.py <band_xcorr_map.json> <dir with the *_wcs.csv> <a mosaic of the same grid (header)>
Writes band_xcorr_exposures.json next to the map."""
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS, FITSFixedWarning
from matplotlib.path import Path as MplPath

warnings.simplefilter("ignore", FITSFixedWarning)
xmap, wdir, mosaic = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
r = json.loads(xmap.read_text())
cell, (x0, y0) = r["cell"], r["section_corner"]
n = len(r["n_blank"])
jj, ii = np.mgrid[:n, :n]
mos = WCS(fits.getheader(mosaic))
cx, cy = x0 + (ii.ravel() + 0.5) * cell, y0 + (jj.ravel() + 0.5) * cell          # cell centers on the mosaic grid


def exposures(band: str) -> dict:
    """Per exposure: detector, program, pointing, exposure time, and which cell centers it covers."""
    f = next(wdir.glob(f"*-{band}-clear_wcs.csv"), None)
    if f is None:
        return {}
    t = Table.read(f, format="csv")
    cover = np.zeros((len(t), n * n), bool)
    for k, row in enumerate(t):
        h = fits.Header()
        for c in t.colnames:
            if c not in ("file", "ext") and row[c] is not np.ma.masked:
                h[c.upper()] = row[c].item() if hasattr(row[c], "item") else row[c]
        # footprint: the detector outline projected forward to the sky and onto the mosaic grid (the inverse of a SIP
        # WCS does not converge far outside the detector and then reports false coverage)
        nx, ny = h["NAXIS1"], h["NAXIS2"]
        e = np.linspace(4, nx - 5, 9)
        ex = np.concatenate([e, np.full(9, nx - 5.0), e[::-1], np.full(9, 4.0)])
        ey = np.concatenate([np.full(9, 4.0), np.linspace(4, ny - 5, 9), np.full(9, ny - 5.0), np.linspace(4, ny - 5, 9)[::-1]])
        fx, fy = mos.all_world2pix(*WCS(h).all_pix2world(ex, ey, 0), 0)
        cover[k] = MplPath(np.column_stack([fx, fy])).contains_points(np.column_stack([cx, cy]))
    files = [str(v) for v in t["file"]]
    return {"det": np.array([re.search(r"_(nrc[ab]\w*)_rate", v).group(1) for v in files]), "prog": np.array([v[2:7] for v in files]),
            "ra": np.asarray(t["crval1"], float), "dec": np.asarray(t["crval2"], float), "t": np.asarray(t["exptime"], float),
            "pa": np.degrees(np.arctan2(np.asarray(t["cd1_2"], float), np.asarray(t["cd2_2"], float))), "cover": cover}


def aligned(a: dict, b: dict, tol: float = 0.02) -> np.ndarray:
    """True for exposures of a with an exposure of b on the same detector, same orientation, within tol arcsec."""
    out = np.zeros(len(a["ra"]), bool)
    for i in range(len(out)):
        m = (b["det"] == a["det"][i]) & (np.abs(b["pa"] - a["pa"][i]) < 0.01)
        out[i] = m.any() and (np.hypot((b["ra"][m] - a["ra"][i]) * np.cos(np.radians(a["dec"][i])), b["dec"][m] - a["dec"][i]) * 3600).min() < tol
    return out


bands = sorted({b for p in r["pairs"] for b in p.split(" x ")})
E = {b: exposures(b) for b in bands}
out = {"cell": cell, "bands_with_wcs": [b for b in bands if E[b]], "pairs": {}}
for p in r["pairs"]:
    a, b = p.split(" x ")
    if not E[a] or not E[b]:
        continue
    rho = np.array(r["corr"][p], float).ravel()
    al = aligned(E[a], E[b])
    ta = (E[a]["cover"] * E[a]["t"][:, None]).sum(0)                              # exposure time per cell
    f_al = (E[a]["cover"] * (E[a]["t"] * al)[:, None]).sum(0) / np.maximum(ta, 1)   # share with an aligned partner
    f_a = (E[a]["cover"] * (E[a]["t"] * np.char.startswith(E[a]["det"], "nrca"))[:, None]).sum(0) / np.maximum(ta, 1)   # module A share
    ok = np.isfinite(rho) & (ta > 0)
    onsec = E[a]["cover"].any(1)
    res = {"n_cells": int(ok.sum()), "aligned_exposures": f"{int(al.sum())} of {len(al)}", "on_section": f"{int((al & onsec).sum())} aligned of {int(onsec.sum())}",
           "programs_on_section": {str(q): int((onsec & (E[a]["prog"] == q)).sum()) for q in sorted(set(E[a]["prog"][onsec]))},
           "exptime_ks_per_cell": [round(float(v) / 1e3, 2) for v in np.percentile(ta[ok], [0, 50, 100])], "rho_median": round(float(np.median(rho[ok])), 4),
           "corr_rho_vs_aligned_share": round(float(np.corrcoef(rho[ok], f_al[ok])[0, 1]), 3) if np.ptp(f_al[ok]) > 0 else None, "by_module": {}, "by_aligned_share": {}}
    for lab, m in (("module A only", f_a > 0.99), ("module B only", f_a < 0.01), ("A and B", (f_a >= 0.01) & (f_a <= 0.99))):
        m &= ok
        if m.sum() > 2:
            res["by_module"][lab] = {"cells": int(m.sum()), "rho": round(float(np.mean(rho[m])), 4), "err": round(float(np.std(rho[m]) / np.sqrt(m.sum())), 4)}
    for lo, hi in ((0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 0.999), (0.999, 1.01)):
        m = ok & (f_al >= lo) & (f_al < hi)
        if m.sum() > 2:
            res["by_aligned_share"][f"{lo}-{min(hi, 1.0)}"] = {"cells": int(m.sum()), "rho": round(float(np.mean(rho[m])), 4), "err": round(float(np.std(rho[m]) / np.sqrt(m.sum())), 4)}
    out["pairs"][p] = res
    print(p, json.dumps(res))
(xmap.parent / "band_xcorr_exposures.json").write_text(json.dumps(out, indent=1))
