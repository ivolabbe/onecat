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
| 8 | `onecat.inject.outskirts`: false detections in the faintest x2, noise peaks (negated data) and detections that real sources add on their outskirts (catalog re-injected with Sersic n = 1 and 4; mock: also the truth) | `summary.json` |

`summary.json` collects the numbers: sources and threshold (G and det_snr), K_eff, the catalog columns that carry
onecat's bits, the ABC-Kron checks, the QA percentages, the 50% completeness magnitudes per stack and per SED bit, and
the runtime.

## Results with the exact filter (onecat's default since 2026-12-13)

UDS cutout, 2026-12-13, runtime 234 s: detection on the native bands, one 4 px Gaussian per band, noise rms × corr
(κ = 1.36–1.48 in HST and NIRCam SW, 1.59–1.65 in LW), union over 15 templates, threshold at p_astro = 0.8.

| | UDS cutout (`data/`) |
|---|---|
| onecat sources | 122 |
| threshold: G / det_snr | 4.91 sigma / 5.36 |
| aperpy rows / use_phot | 122 / 101 |
| ABC-Kron: rows with tot_cor_abc; checks | 97; matching failed (ABC-Kron's own detection misses faint onecat sources) |
| QA faintest 100: stack S/N < 2, no band > 3 sigma, 40% or more bands negative | 2%, 5%, 4% |
| m50 flat f_nu (AB, F444W): union / NIRCam opt / bit flat | 29.36 / 29.48 / 29.34 |
| m50 F410M line: union / NIRCam opt / bit line_f410m | 28.67 / 27.98 / 28.67 |
| faintest x2 (det_snr): entries; negated | 5.36-10.72: 49; 3.4% |
| false, outskirts of real sources (re-injection, n = 1 / n = 4) | 12 +- 5% / 35 +- 8% |

The threshold of 512 x 512 px depends on a few negated detections. With the 3.5 px kernel (the default until
2026-12-13) the same rule gave 4.14 sigma (det_snr 4.65), 158 sources and m50 = 29.59 (flat f_nu), although the
negated counts at a fixed det_snr are the same for the two kernels (19 at det_snr >= 4.5, 5 at >= 5.0). At equal
false detections the two kernels agree within 0.05 mag in m50 (`docs/method.md`, "Kernels").

The table below is the stack filter on the PSF-matched bands (threshold rule: at most 10% negated in the faintest
factor of two).

## Results with the stack filter (2026-12-11)

Runtime on the laptop: 4.6 min (UDS) and 5.8 min (mock); aperpy `source_extract.py` takes 95 s of it, ABC-Kron 35-45 s,
completeness 72 s, the purity step 45 s (UDS) and 99 s (mock). `ABCKRON_APPLY = 'none'` adds tot_cor_abc next to
tot_cor: `rescale` needs the catalog-kind check, which wants 30 rows at S/N > 20 (UDS: 18).

| | UDS cutout (`data/`) | mock (`mock_data/`, 254 sources to 32 AB) |
|---|---|---|
| onecat sources | 136 | 161 |
| threshold: G / det_snr | 3.89 sigma / 4.37 | 3.13 sigma / 3.68 |
| K_eff (12 templates: 8 lines + 4 SEDs) | 7.9 | 7.7 |
| aperpy rows / use_phot | 136 / 103 | 161 / 97 |
| ABC-Kron: rows with tot_cor_abc; checks | 105; ok | 86; matching failed (59 of 71 use_phot rows on valid pixels: ABC-Kron's own detection misses faint onecat sources) |
| QA faintest 100: stack S/N < 2, no band > 3 sigma, 40% or more bands negative | 1%, 12%, 6% | 8%, 46%, 10% |
| m50 flat f_nu (AB, F444W): max-matched / NIRCam opt / bit flat | 29.30 / 29.36 / 29.27 | 30.97 / 31.11 / 30.95 |
| m50 F410M line: max-matched / NIRCam opt / bit line_f410m | 28.77 / 27.88 / 28.77 | 30.53 / 29.94 / 30.51 |
| faintest x2 (det_snr): entries | 4.37-8.74: 61 | 3.68-7.36: 81 |
| false, noise peaks (negated data) | 9.1% | 9.9% |
| false, outskirts of real sources (re-injection, n = 1 / n = 4) | 20 +- 6% / 44 +- 9% | 48 +- 8% / 146 +- 13% |
| mock: outskirts with the true profiles; measured against the truth | | 52 +- 8%; 45.7% of entries farther than 3 px from every source |

Percentages of the faintest x2 are of its entries (the outskirt fraction can exceed 100%: it counts expected induced
detections, an upper estimate in crowded fields). On 16 isolated galaxies of a 1024 px noise canvas the re-injection
gives 80 induced detections in the faintest x2, measured 84.
