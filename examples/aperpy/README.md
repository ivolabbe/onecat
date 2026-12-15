# onecat with aperpy

onecat detects, aperpy measures. Two ways to run them together, on the end-to-end mock (512 x 512 px, ten bands, F606W
to F444W; `../end_to_end/make_mock.py`):

| way | detection | photometry |
|---|---|---|
| separate | `onecat aperpy <config> ALL`, then aperpy's `build_detection.py` finds onecat's products | `source_extract.py`, `combine_catalogs_kronlike.py` |
| inside | aperpy's `build_detection.py` calls onecat (detection method `'onecat'`) | the same |

The aperpy config is `config/config.py` (the end-to-end example's, without ABC-Kron), with

```python
DETECTION_GROUPS = {'ALL': {'filters': tuple(FILTERS), 'method': 'onecat'}}
```

## Run

```bash
APERPY=~/code/aperpy python run.py            # both ways, into work/separate and work/inside, then compared
python run.py separate                        # one way
python run.py --data DIR --work OUT           # another cutout (uds_<band>_{sci,wht}.fits, psfs/<band>_psf.fits)
```

One Python environment needs onecat and aperpy's requirements (the end-to-end environment has them). `APERPY` is an
aperpy checkout with `src/onecat_detection.py` (ivolabbe/aperpy, branch `feat/onecat-detection-module`; aperpy's
combine step also needs the SFD dust maps unless the checkout runs without them, as branch `feat/onecat-connector`).

The same two ways on a full mosaic (`examples/uds/run_catalog.sbatch`):

```bash
sbatch --export=ALL,STEPS="onecat apdetect phot" code/onecat/examples/uds/run_catalog.sbatch   # separate
sbatch --export=ALL,STEPS="apdetect phot" code/onecat/examples/uds/run_catalog.sbatch          # inside
```

## What it writes

Per way, under `work/<way>/`: `output/` (PSF-matched images), `kernels/`, `catalogs/ALL_onecat/`: onecat's G
(`ALL_onecat.fits`, header `DETTHR`: the threshold on G), `_meta.json`, `_segmap.fits`, `_objects.fits`, `_cat.fits`
(`det_peak`, `det_snr`, `det_template`, `det_flag`, `use_det`), `_flags.fits`, `_purity.ecsv`; `catalogs/ALL_onecat/f444w/`:
aperpy's per-band photometry and the combined catalog (`ALL_Kf444w_COMBINED_CATALOG_small.fits`, with onecat's
`det_*` columns). Logs: `log_*.txt`, `onecat.log`.

onecat options in the detection group (optional): `'onecat_bank'`: `'sed'` (default) or `'jwst_flat'` (the JWST bands,
one flat f_nu template); `'onecat_kron_image': True` (onecat also writes aperpy's Kron image of `KRON_COMBINED_BANDS`,
with its noise per overlap region; `source_extract.py` then uses it).

## Result

onecat 822be67 with aperpy 6089bc4 (`feat/onecat-connector`), 2026-12-16, laptop, four threads per step:

| | separate | inside |
|---|---|---|
| sources | 106 | 106 |
| threshold on G (sigma) | 4.559 | 4.559 |
| detection | onecat 3 s, `build_detection.py` 1 s | `build_detection.py` 3 s |
| `source_extract.py` | 95 s | 96 s |

The two ways write the same 41 FITS files (detection products, per-band and combined catalogs), identical in every pixel
and column.
