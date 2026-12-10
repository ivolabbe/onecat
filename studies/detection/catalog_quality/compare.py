"""Side by side: catalog statistics of the MINERVA-UDS v1.2 chi-mean and LW-stack catalogs (same data) and UNCOVER v5.4.1 /
v5.5 (LW stack). Two panels (stack S/N; fraction of negative bands) and a table; writes compare.png, compare.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

import os
HERE = Path(os.environ.get("DS_OUT", "."))      # where the figures and JSON go
U = Path.home() / "Astro/PROJECTS/UNCOVER/sci/miri/data/catalog"
M = Path.home() / "Astro/PROJECTS/MINERVA/data/UDS/n3.0_v1.2"
CATS = [("MINERVA-UDS v1.2, chi-mean", M / "ACS+WEBB_chi-mean/MINERVA-UDS_n3.0_v1.2_ACS+WEBB_Kf444w_SUPER_CATALOG.fits", "#d1135f", "-"),
        ("MINERVA-UDS v1.2, LW stack", M / "LW_f277w-f356w-f444w_noise-equal/MINERVA-UDS_n3.0_v1.2_LW_Kf444w_SUPER_CATALOG.fits", "#257de0", "-"),
        ("UNCOVER v5.4.1, LW stack", U / "v5.4.1/catalogs/UNCOVER_v5.4.1_LW_SUPER_CATALOG.fits", "#00a383", "--"),
        ("UNCOVER v5.5, LW stack", U / "v5.5/latest/catalogs/UNCOVER_v5.5-setC_LW_SUPER_CATALOG.fits", "#e0a100", ":")]


def stats_of(path):
    cat = Table.read(path)
    bands = [c[2:] for c in cat.colnames if c.startswith("f_") and "e_" + c[2:] in cat.colnames and c != "f_alma"]
    F = np.array([np.asarray(cat["f_" + b], float) for b in bands]); E = np.array([np.asarray(cat["e_" + b], float) for b in bands])
    ok = np.isfinite(F) & np.isfinite(E) & (E > 0) & (E < 1e5)
    snr = np.where(ok, F / np.where(ok, E, 1), np.nan)
    nb = ok.sum(0)
    keep = (np.asarray(cat["flag_star"]) == 0) & (np.asarray(cat["flag_artifact"]) == 0) & (nb >= 10)
    stack = np.nansum(np.where(ok, F / E ** 2, 0), 0) / np.sqrt(np.nansum(np.where(ok, 1 / E ** 2, 0), 0))
    negfrac = np.nansum(snr < 0, 0) / np.maximum(nb, 1)
    with np.errstate(all="ignore"):
        mx = np.nanmax(snr, 0)
    s2 = np.where(np.isfinite(snr), snr ** 2, 0)
    negshare = np.nansum(np.where(snr < 0, s2, 0), 0) / np.maximum(np.nansum(s2, 0), 1e-9)
    k = keep
    return stack[k], negfrac[k], {"sources": int(k.sum()), "stack_snr_lt_2": float(np.mean(stack[k] < 2)),
                                  "no_band_gt_3": float(np.mean(mx[k] < 3)), "negative_share_gt_half": float(np.mean(negshare[k] > 0.5)),
                                  "negative_bands_ge_40pct": float(np.mean(negfrac[k] >= 0.4))}


fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
out = {}
for lab, path, col, ls in CATS:
    st, nf, num = stats_of(path)
    out[lab] = num
    ax[0].hist(st, np.linspace(-5, 25, 121), weights=np.full(len(st), 1.0 / len(st)), histtype="step", lw=2, color=col, ls=ls, label=f"{lab} ({num['sources']:,})")
    ax[1].hist(nf, np.linspace(0, 1, 26), density=True, histtype="step", lw=2, color=col, ls=ls, label=lab)
ax[0].axvline(2, color="k", lw=0.8, ls="--"); ax[0].set_xlim(-5, 25)
ax[0].set_xlabel("inverse-variance stack S/N of all bands"); ax[0].set_ylabel("fraction of sources per 0.25 bin")
ax[0].set_title("a real source has positive stacked flux", fontsize=11); ax[0].legend(frameon=False, fontsize=9)
ax[1].set_xlabel("fraction of bands with negative flux (pure noise: ~0.5)"); ax[1].set_ylabel("density")
ax[1].set_title("sign test", fontsize=11)
fig.suptitle("Catalog statistics: chi-mean vs LW-stack detection (same UDS data), and UNCOVER", fontsize=12)
fig.tight_layout(); fig.savefig(HERE / "compare.png", dpi=110)
(HERE / "compare.json").write_text(json.dumps(out, indent=1))
for lab, n in out.items():
    print(f"{lab:32s} {n['sources']:>8,}  stack<2 {100*n['stack_snr_lt_2']:5.2f}%  noband>3 {100*n['no_band_gt_3']:5.2f}%  netneg {100*n['negative_share_gt_half']:5.2f}%  neg>=40% {100*n['negative_bands_ge_40pct']:5.2f}%")
