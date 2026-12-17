# onecat with aperpy

onecat detects, aperpy measures. Two ways to run them together, and aperpy's own detection for comparison, on a mock
field (1024 x 1024 px at 0.04"/px, ten bands from F606W to F444W, 1000 galaxies and 16 stars with known positions;
`../end_to_end/make_mock.py --size 1024`):

| way | detection | photometry |
|---|---|---|
| separate | `onecat aperpy <config> ALL`, then aperpy's `build_detection.py` finds onecat's products | `source_extract.py`, `combine_catalogs_kronlike.py` |
| inside | aperpy's `build_detection.py` calls onecat (detection method `'onecat'`) | the same |
| chi-mean | aperpy's own detection (method `'chi-mean'`, `thresh` 1.2) | the same |

The aperpy config is `config/config.py` (the end-to-end example's, without ABC-Kron), with

```python
DETECTION_GROUPS = {'ALL': {'filters': tuple(FILTERS), 'method': 'onecat'}}
```

## Run

```bash
APERPY=~/code/aperpy python run.py            # the three ways into work/<way>/, separate vs inside compared,
                                              # work/detections.png
python run.py separate                        # one way
python run.py --data DIR --work OUT           # another cutout (uds_<band>_{sci,wht}.fits, psfs/<band>_psf.fits)
python run.py --p-astro 0.9                   # onecat's purity of the faintest detections (default 0.8)
python run.py --sfd DIR                       # SFD dust maps, for an aperpy whose combine step opens them
python cost.py DATA [--regions DIR]           # time and memory of the detection step alone, aperpy and onecat
python region_figure.py SECTION GEOJSON BAND OUT.png   # overlap regions and onecat's noise factor per region
```

One Python environment needs onecat and aperpy's requirements (the end-to-end environment has them). `APERPY` is an
aperpy checkout with `src/onecat_detection.py`: ivolabbe/aperpy, branch `feat/onecat-detection-module` (the pull
request to aperpy), or `feat/onecat-connector`. Upstream aperpy's combine step always opens the SFD dust maps: give
their directory with `--sfd` (`SFD_dust_4096_{ngp,sgp}.fits`; the config applies no Milky Way correction, combine only
adds the `EBV` column). The config sets `ANBP_USE = False`: the mock's G has no holes, and upstream combine fails on an
image without any (the connector branch handles it).

The same settings on real data, with onecat's own config for comparison: `examples/uds_lw_1k`.

The same two ways on a full mosaic (`examples/uds/run_catalog.sbatch`):

```bash
sbatch --export=ALL,STEPS="onecat apdetect phot" code/onecat/examples/uds/run_catalog.sbatch   # separate
sbatch --export=ALL,STEPS="apdetect phot" code/onecat/examples/uds/run_catalog.sbatch          # inside
```

## What it writes

Per way, under `work/<way>/`: `output/` (PSF-matched images), `kernels/`, `catalogs/ALL_onecat/` (or `ALL_chi-mean/`):
onecat's G (`ALL_onecat.fits`, header `DETTHR`: the threshold on G), `_meta.json`, `_segmap.fits`, `_objects.fits`,
`_cat.fits` (`det_peak`, `det_snr`, `det_template`, `det_flag`, `use_det`), `_flags.fits`, `_purity.ecsv`;
`catalogs/ALL_onecat/f444w/`: aperpy's per-band photometry and the combined catalog
(`ALL_Kf444w_COMBINED_CATALOG_small.fits`, with onecat's `det_*` columns). Logs: `log_*.txt`, `onecat.log`.
`work/detections.png`: the detections of onecat and chi-mean on the F444W image and their completeness against the
mock's sources, with onecat also cut to chi-mean's number of detections without a source (`figure.py`).

onecat options in the detection group (optional): `'onecat_bank'`: `'sed'` (default) or `'jwst_flat'` (the JWST bands,
one flat f_nu template); `'onecat_p_astro'` (default 0.8); `'onecat_kron_image': True` (onecat also writes aperpy's Kron image of `KRON_COMBINED_BANDS`,
with its noise per overlap region; `source_extract.py` then uses it).

## Result

onecat c4c786e with aperpy 6089bc4 (`feat/onecat-connector`), 2026-12-16, laptop, four threads per step:

| | separate | inside | chi-mean |
|---|---|---|---|
| detections | 519 | 519 | 367 |
| threshold | 4.264 sigma on G | 4.264 sigma on G | `thresh` 1.2 |
| mock sources found (of 1016, within 3 px) | 501 | 501 | 373 |
| detections without a mock source | 33 | 33 | 5 |
| detection | onecat 5 s, `build_detection.py` 1 s | `build_detection.py` 6 s | `build_detection.py` 6 s |
| `source_extract.py` | 98 s | 97 s | 96 s |

Separate and inside write the same 41 FITS files (detection products, per-band and combined catalogs), identical in
every pixel and column. Of onecat's 33 detections without a mock source, 28 are isolated (noise peaks), so the two
detections compare at an equal number of false detections: onecat's catalog cut at G >= 5.33 has chi-mean's 5 and
finds 453 of the 1016 mock sources, 21% more than chi-mean's 373 (29-30 mag: 78% against 50%). `--p-astro 0.9`
raises onecat's threshold to 4.324 sigma (510 detections, 495 found, 30 without a source): on a 1 Mpx field the negated
image has few detections near the threshold, so the purity curve is coarse.

onecat 0.1.1 (segmentation map grown by rings at 3 sigma) with the pull-request branch of aperpy
(`feat/onecat-detection-module` 4891f56, `--sfd`), 2026-12-18: the same 519 detections at 4.264 sigma, separate and
inside again 41 of 41 FITS files identical, chi-mean unchanged (367). Against onecat 0.1.0 the combined catalog keeps
107 of its 230 columns (positions, shapes, the `det_*` columns); aperpy's masked fluxes change where the grown map
masks more of a neighbor: on the Kron image (the PSF-matched LW stack), 0.32" apertures for 44 of 519 sources (median +0.9% of those), 0.7" for 233
(5-95%: -2% to +14%), 1.4" for 338 of 498 (-30% to +16%); the isophotal flux grows with the segments (326 changed,
median +17%).

Detection step alone (`cost.py`), 4 bands of a 4096 x 4096 px UDS window (F250M, F277W, F356W, F444W, with their
overlap region maps), laptop, one process per run; the last two columns scale by the pixel count to 200 Mpx per band
(an 800 MB float32 image):

| | cores | wall | CPU | peak memory | detections | 200 Mpx: time | 200 Mpx: memory |
|---|---|---|---|---|---|---|---|
| aperpy (chi-mean, SEP twice) | 1 | 17.3 s | 16.0 s | 56 B/px | 14644 | 3.4 min | 11 GB |
| onecat | 1 | 73.3 s | 72.4 s | 85 B/px | 8056 | 15 min | 17 GB |
| onecat | 8 | 35.7 s | 86.4 s | 213 B/px | 8056 | 7 min | 43 GB |

Memory: the traced arrays (tracemalloc), input bands included. onecat at 8 cores had all 4 bands in flight at once
(about 45 B/px each); by default it runs as many bands at once as fit 80% of the memory limit.
