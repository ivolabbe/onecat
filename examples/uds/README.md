# MINERVA-UDS catalogs with onecat detection and aperpy photometry (OzStar)

Two catalogs of the MINERVA-UDS n3.0 mosaics in the format of the n3.0_v1.3 catalog, made from aperpy configs alone:
onecat detects (exact filter on the 24 native ACS + NIRCam bands, noise per overlap region at the detection kernel's
scale, threshold at p_astro 0.8 from the negated data), and the latest aperpy (upstream ff13c26 with the onecat
connector, branch `feat/onecat-connector`) measures, on the v1.2 PSF-matched mosaics the v1.3 catalog used.

| catalog | config | version directory | totals |
|---|---|---|---|
| 1 | `config.py` | `onecat-v01` | aperpy's Kron rule; Kron image = noise-equal stack of the 24 detection bands (as v1.3) |
| 2 | `abckron/config.py` | `onecat-abckron-v01` | ABC-Kron (`'rescale'`); Kron image = noise-equal stack of the 19 NIRCam bands; detection shared with catalog 1 |

Both keep onecat's IDs, length and order; `id_v1p3` and `match_radius_v1p3` give the v1.3 source within 0.1"
(aperpy's `XCAT_FILENAME`). ABC-Kron is calibrated on the field with injections that are detected as the catalog
was: every injection is rendered in each native band with that band's PSF and onecat's G is rebuilt in its stamp
(abckron `[detection] image = "onecat"`, branch `onecat-injection`), so completeness, the transfer of measured to
true flux and the calibration share the catalog's detection.

## Inputs (`/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0`)

| directory | content | from |
|---|---|---|
| `mosaics/` | native background-subtracted sci, wht (uncompressed), exposure tables `*_wcs.csv`, exposure maps `*_exp.fits.gz` | grizli v8.0 (S3), CANFAR |
| `psf_matched_v1.2/` | the 29 bands PSF-matched to F444W (gzipped and unzipped) | CANFAR `uds/mosaics/nircam/n3.0/psf_matched/v1.2` |
| `release_v1.3/` | v1.3 SUPER catalog, segmentation map, star masks, empirical PSFs, kernels, PSF star lists (`psfs/star_cats/`: aperpy's AUTOSTAR flags), spectroscopic redshifts (`uds_zspec_v1.3.fits`, the SUPER catalog's `z_spec`, by `zspec_v1p3.py`) | CANFAR `uds/catalogs/n3.0_v1.3` |
| `sfddata-master/` | SFD dust maps | github.com/kbarbary/sfddata |

## Run

```bash
# once: inputs and the Python environment (the login environment sets SBATCH_PARTITION=milan: internet jobs get -p)
cd /fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0
sbatch -p datamover fetch_uds_v1p3.sbatch                   # ~91 GB from CANFAR, 4 vcp streams
sbatch gunzip_matched.sbatch                                # after the fetch
../../minerva/UDS/venv-onecat/bin/python <code>/examples/uds/zspec_v1p3.py release_v1.3   # z_spec table
cd /fred/oz030/ilabbe/minerva/UDS
sbatch -p datamover --mem=1500M --export=ALL,STEP=download onecat-v01/code/onecat/examples/uds/setup_venv.sbatch
sbatch -p milan --mem=8G --dependency=afterok:<id> --export=ALL,STEP=build onecat-v01/code/onecat/examples/uds/setup_venv.sbatch
# (the venv includes eazy and an eazy-photoz checkout: aperpy's combine step takes the filter pivots from them)

# code: onecat, aperpy and abckron in <version>/code/ (rsync; CODE_VERSIONS.txt records the commits; write the
# commit to code/onecat/src/CODE_VERSION, which onecat's log header reads in a copy without git)
cd onecat-v01
bash code/onecat/examples/uds/prep_uds.sh                   # links (also run by every job)
../venv-onecat/bin/python code/onecat/examples/uds/fetch_gaia.py code/onecat/examples/uds   # login node: Gaia for aperpy
sbatch -p milan-c --mem=480G --export=ALL,STEPS=detect code/onecat/examples/uds/run_catalog.sbatch
sbatch -p milan-c --mem=480G --dependency=afterok:<detect> --export=ALL,STEPS=phot code/onecat/examples/uds/run_catalog.sbatch
cd ../onecat-abckron-v01
sbatch -p milan-c --mem=480G --dependency=afterok:<detect> \
  --export=ALL,STEPS=phot,SHARE_DETECTION=/fred/oz030/ilabbe/minerva/UDS/onecat-v01,CONFIG_DIR=$PWD/code/onecat/examples/uds/abckron \
  code/onecat/examples/uds/run_catalog.sbatch
```

`run_catalog.sbatch`: `STEPS=detect` runs aperpy's `build_detection.py` (method `'onecat'`: G, threshold, segmentation,
objects, flags, catalog, noise QA, overlap region maps), `STEPS=phot` runs `source_extract.py`,
`combine_catalogs_kronlike.py` and `make_supercatalog.py` (with ABC-Kron for catalog 2); `STEPS=combine` runs the last
two only, after a finished `source_extract.py`. A `phot` or `combine` job first checks that the combine step's imports
(eazy, sfdmap2, extinction, astroquery) and eazy's filter file are there.

Options (`--export=ALL,...`): `BANK=jwst_flat` (the JWST bands with one flat f_nu template; default `sed`, the SED
bank); `NOISE_QA=off|sample|full` (the detect step's noise QA, default `off`); `STEPS=qa` runs the noise QA on its own
after the detection (`onecat noise-qa`, `QA_MODE=full` by default: the whole mosaic), as `STEPS="detect qa"` or a
separate `STEPS=qa` job, so the QA stays out of the detection's run time;
`ONECAT_THREADS`, `ONECAT_BAND_THREADS` and `ONECAT_MEMORY_GB` set limits (default: the job's CPUs, and as many bands
at once as fit its memory); `STEPS=bench` times one 4096 px window and recommends them per node type.

A section, to try the whole chain on real data first: `cut_section.py` cuts every image of a prepared version
directory (the exposure-time maps at their own, coarser scale) into a new one, with the WCS shifted, and links the
PSFs, kernels, star lists, Gaia table and onecat's region maps; `UDS_PREP=0` keeps the job from linking the whole
mosaics back in.

```bash
mkdir -p onecat-sec-v01/code    # then rsync the tracked files of onecat and aperpy into it, as for onecat-v01
../venv-onecat/bin/python onecat-v01/code/onecat/examples/uds/cut_section.py onecat-v01 onecat-sec-v01 13500 13500 2048 2048
cd onecat-sec-v01 && sbatch --export=ALL,STEPS="detect phot",UDS_PREP=0 code/onecat/examples/uds/run_catalog.sbatch
```

`--bands B ...` cuts only those bands (`examples/uds_lw_1k/make_data.py` makes a three-band section for the laptop).

## Output

`<version>/catalogs/ACS+WEBB_onecat/`: onecat's G (`ACS+WEBB_onecat.fits`) and meta, `_segmap`, `_objects`, `_flags`,
`_cat`, `_purity`, `_noise_qa/`, `regions/`; `f444w/`: aperpy's SUPER and single-aperture catalogs
(`MINERVA-UDS_<version>_ACS+WEBB_Kf444w_*_CATALOG.fits`), the KRON images and, for catalog 2, the ABC-Kron catalog
and its calibration.

Catalog 1 (onecat-v01, 2026-12-18; onecat 0.1.0, aperpy `feat/onecat-connector` 6089bc4): 327,132 sources, 287
columns, with onecat's `det_*` columns; 3,474 matched to a spectroscopic redshift.
