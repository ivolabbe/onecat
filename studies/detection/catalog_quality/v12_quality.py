"""Quality tests of a SUPER catalog (default: MINERVA-UDS v1.2, chi-mean detection; argv: catalog path, label, tag). For every source that is not a star or an
artifact and has at least 10 bands: (1) the inverse-variance stack S/N of all bands, (2) the fraction of bands with
negative flux (sign test: a real source has few, pure noise half, binomial), (3) the largest band S/N, (4) the share of
S/N^2 in negative fluxes. Figures: catalog_quality.png; numbers: catalog_quality.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from scipy import stats

import sys
import os
HERE = Path(os.environ.get("DS_OUT", "."))      # where the figures and JSON go
PATH = sys.argv[1] if len(sys.argv) > 1 else str(Path.home() / "Astro/PROJECTS/MINERVA/data/UDS/n3.0_v1.2/ACS+WEBB_chi-mean/MINERVA-UDS_n3.0_v1.2_ACS+WEBB_Kf444w_SUPER_CATALOG.fits")
LABEL = sys.argv[2] if len(sys.argv) > 2 else "MINERVA-UDS v1.2 SUPER catalog (chi-mean detection)"
TAG = sys.argv[3] if len(sys.argv) > 3 else ""
cat = Table.read(PATH)
bands = [c[2:] for c in cat.colnames if c.startswith("f_") and "e_" + c[2:] in cat.colnames and c != "f_alma"]
F = np.array([np.asarray(cat["f_" + b], float) for b in bands])
E = np.array([np.asarray(cat["e_" + b], float) for b in bands])
ok = np.isfinite(F) & np.isfinite(E) & (E > 0) & (E < 1e5)
snr = np.where(ok, F / np.where(ok, E, 1), np.nan)
nb = ok.sum(0)
keep = (np.asarray(cat["flag_star"]) == 0) & (np.asarray(cat["flag_artifact"]) == 0) & (nb >= 10)
stack = np.nansum(np.where(ok, F / E ** 2, 0), 0) / np.sqrt(np.nansum(np.where(ok, 1 / E ** 2, 0), 0))
negfrac = np.nansum(snr < 0, 0) / np.maximum(nb, 1)
mx = np.nanmax(snr, 0)
s2 = np.where(np.isfinite(snr), snr ** 2, 0)
negshare = np.nansum(np.where(snr < 0, s2, 0), 0) / np.maximum(np.nansum(s2, 0), 1e-9)
mag = 28.9 - 2.5 * np.log10(np.clip(np.asarray(cat["f_f444w"], float), 1e-3, None))
k = keep
num = {"n_sources": int(k.sum()), "n_bands_max": len(bands),
       "stack_snr_lt_2": round(float(np.mean(stack[k] < 2)), 4), "stack_snr_lt_3": round(float(np.mean(stack[k] < 3)), 4),
       "no_band_gt_3": round(float(np.mean(mx[k] < 3)), 4), "negative_share_gt_half": round(float(np.mean(negshare[k] > 0.5)), 4),
       "negative_bands_ge_40pct": round(float(np.mean(negfrac[k] >= 0.4)), 4),
       "use_phot_false": round(float(np.mean(np.asarray(cat["use_phot"])[k] == 0)), 4),
       "flag_lowsnr": round(float(np.mean(np.asarray(cat["flag_lowsnr"])[k] > 0)), 4)}
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
a = ax[0, 0]
bins = np.linspace(-5, 30, 141)
a.hist(np.clip(stack[k], -5, 30), bins, color="#257de0", alpha=0.85, label="catalog sources")
a.axvline(2, color="k", ls="--", lw=1); a.axvline(0, color="0.5", lw=0.8)
a.set_xlabel("inverse-variance stack S/N, all bands"); a.set_ylabel("sources")
a.set_title(f"stack S/N < 2: {100 * num['stack_snr_lt_2']:.1f}% of {num['n_sources']:,}", fontsize=11)
a.legend(frameon=False)
a = ax[0, 1]
n_med = int(np.median(nb[k]))
h, e = np.histogram(negfrac[k], np.linspace(0, 1, 26))
a.bar(0.5 * (e[1:] + e[:-1]), h / h.sum(), width=0.038, color="#257de0", alpha=0.85, label="catalog sources")
x = np.arange(n_med + 1)
a.plot(x / n_med, stats.binom.pmf(x, n_med, 0.5) * (n_med * 0.04), color="#d1135f", lw=2, label=f"pure noise ({n_med} bands)")
a.set_xlabel("fraction of bands with negative flux"); a.set_ylabel("fraction of sources")
a.set_title(f"40% or more bands negative: {100 * num['negative_bands_ge_40pct']:.1f}%", fontsize=11)
a.legend(frameon=False)
a = ax[1, 0]
a.hist(np.clip(mx[k], -2, 30), np.linspace(-2, 30, 129), color="#257de0", alpha=0.85)
a.axvline(3, color="k", ls="--", lw=1)
a.set_xlabel("largest S/N in any band"); a.set_ylabel("sources")
a.set_title(f"no band above 3σ: {100 * num['no_band_gt_3']:.1f}%", fontsize=11)
a = ax[1, 1]
mb = np.arange(22, 32.01, 0.5)
idx = np.digitize(mag[k], mb)
for lab, v, col in (("stack S/N < 2", stack[k] < 2, "#257de0"), ("no band > 3σ", mx[k] < 3, "#00a383"),
                    ("more S/N² in negative fluxes", negshare[k] > 0.5, "#d1135f")):
    fr = [v[idx == i].mean() if (idx == i).sum() > 50 else np.nan for i in range(1, len(mb))]
    a.plot(0.5 * (mb[1:] + mb[:-1]), fr, "-o", ms=3, color=col, label=lab)
a.set_xlabel("F444W (AB, catalog total flux)"); a.set_ylabel("fraction of sources"); a.set_ylim(0, 1)
a.set_title("by magnitude", fontsize=11); a.legend(frameon=False)
fig.suptitle(f"{LABEL}: sources without real flux", fontsize=13)
fig.tight_layout()
fig.savefig(HERE / f"catalog_quality{TAG}.png", dpi=110)
(HERE / f"catalog_quality{TAG}.json").write_text(json.dumps(num, indent=1))
print(num)
