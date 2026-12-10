# End to end: onecat + aperpy + ABC-Kron

One command runs the whole chain on a 512 x 512 px MINERVA-UDS cutout (ten bands, F606W to F444W; `prep/cut_uds.py` cuts it
from the n3.0 mosaics) or on its mock:
onecat detection, aperpy photometry, ABC-Kron total fluxes, catalog checks and completeness.

## Run

```bash
python run.py                 # data/ if it holds the cutout, else the mock (written to mock_data/ on the first run)
python run.py --mock          # the mock, even when data/ exists
python run.py DIR --work OUT  # another cutout directory; outputs to OUT (default work/)
```

Needs (environment `~/venvs/onecat-e2e` has them): onecat (this repo, branch `wren`), aperpy
(`APERPY`, default `~/code/aperpy-onecat`, branch `feat/onecat-detection`), abckron (branch `onecat-injection`),
photutils 3.0, regions, sfdmap2, extinction, astroquery, shapely, sedpy. Four threads per step, eight ABC-Kron
workers.

Input layout (`data/`, or what `make_mock.py` writes): `uds_<band>_sci.fits` (10 nJy, AB zero point 28.9, TAN WCS),
`uds_<band>_wht.fits` (inverse variance), `psfs/<band>_psf.fits` (unit sum, odd size). The aperpy config is
`config/config.py`.

## Steps

| Step | Code | Writes (under `work/`) |
|---|---|---|
| 0 | matching kernels to F444W from the PSFs (Wiener, as aperpy `make_psfs.py`) | `kernels/` |
| 1 | aperpy `convolve_images.py` | `output/*_f444w-matched.fits` |
| 2 | aperpy `build_detection.py`, method `'onecat'` | `catalogs/ALL_onecat/`: G, `_segmap`, `_flags` (bit map), `_objects`, `_cat`, `_purity.ecsv`; the native noise-equal stack for ABC-Kron |
| 3 | aperpy `source_extract.py` on onecat's segmentation | per-band photometry |
| 4, 5 | aperpy `combine_catalogs_kronlike.py`, `make_supercatalog.py` with ABC-Kron (`USE_ABCKRON`, `ABCKRON_APPLY = 'rescale'`) | `catalogs/ALL_onecat/f444w/*_SUPER_CATALOG_ABCKRON.fits` and its report |
| 6 | `onecat.qa` | `qa/qa.json`, `qa/qa_stats.png`, `qa/qa_stamps_p*.png` |
| 7 | `onecat.inject.completeness`: max-matched and a NIRCam-opt stack on the same injections | `completeness_*.ecsv` |
| 8 | mock only: entries without an injected source in the faintest x2 | `summary.json` |

`summary.json` collects the numbers: sources and threshold (G and det_snr), K_eff, the catalog columns that carry
onecat's bits, the ABC-Kron checks, the QA percentages, the 50% completeness magnitudes per stack and per SED bit, and
the runtime.

## Results (2026-12-11)

Runtime on the laptop: 3.6 min (UDS) and 3.8 min (mock); aperpy `source_extract.py` takes 95 s of it, ABC-Kron 35 s,
the completeness step 75 s. ABC-Kron's tot_cor_abc is added next to tot_cor (`ABCKRON_APPLY = 'none'`): `rescale`
needs its catalog-kind check, which wants more S/N > 20 rows than a 512 px cutout has (UDS: 18).

| | UDS cutout (`data/`) | mock (`mock_data/`) |
|---|---|---|
| onecat sources | 136 | 206 (154 injected) |
| threshold: G / det_snr | 3.89 sigma / 4.37 | 3.00 sigma / 3.57 |
| K_eff (12 templates: 8 lines + 4 SEDs) | 7.9 | 7.7 |
| aperpy rows / use_phot | 136 / 103 | 206 / 131 |
| ABC-Kron: rows with tot_cor_abc, median tot_cor_abc / tot_cor | 105, 1.02 | 131, 0.91 |
| QA faintest 100: stack S/N < 2, no band > 3 sigma, 40% or more bands negative | 1%, 12%, 6% | 11%, 31%, 20% |
| m50 flat f_nu (AB, F444W): max-matched / NIRCam opt / bit flat | 29.30 / 29.36 / 29.27 | 30.91 / 30.98 / 30.85 |
| m50 F410M line: max-matched / NIRCam opt / bit line_f410m | 28.77 / 27.88 / 28.77 | 30.40 / 29.88 / 30.33 |
| mock truth, faintest x2: farther than 3 r_e from any injected source | | 45%, against 5.5% from the negated data |

For a flat f_nu source the search over 12 templates costs max-matched 0.06-0.07 mag against the NIRCam-opt stack; for
a line in F410M it gains 0.5 mag (mock) and 0.9 mag (UDS). The mock's truth check counts what the negated data cannot
see: fragments of its large disks and noise peaks on their outskirts. In pure noise (no sources) the positive and
negated counts agree (12 and 14 at G >= 3).
