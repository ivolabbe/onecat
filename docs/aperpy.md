# onecat with aperpy

onecat detects, aperpy measures. aperpy's detection method `'onecat'` hands detection to onecat; aperpy then measures
all photometry on onecat's segmentation, as it does on its own.

## What aperpy needs

An aperpy with `src/onecat_detection.py`: the branch `feat/onecat-detection-module` of
<https://github.com/ivolabbe/aperpy> (a pull request to aperpy is in preparation). The module adds one hook to
`build_detection.py`, `source_extract.py` and `combine_catalogs_kronlike.py` each; aperpy's other detection methods
run unchanged, and aperpy imports onecat only for this method.

In the aperpy configuration:

```python
DETECTION_GROUPS['ACS+WEBB']['method'] = 'onecat'
```

onecat reads from the same configuration (read-only):

| setting | used for |
|---|---|
| `DETECTION_GROUPS[group]['filters']` | the bands of the detection |
| `DETECTION_IMAGES`, `WHT_REPLACE`, `DIR_IMAGES`, `DIR_OUTPUT` | the science and weight images |
| `DETECTION_PARAMS` | the kernel FWHM (`kernelfwhm`) and SEP's settings (`minarea`, `deblend_nthresh`, `deblend_cont`, `clean`, `clean_param`); `thresh` is not used |
| `DIR_CATALOGS`, `IS_COMPRESSED` | where the products go |
| `WEBB_FILTERS` | the JWST bands, for the `jwst_flat` bank |
| `KRON_COMBINED_BANDS`, `MATCH_BAND` | the Kron image, if onecat writes it |

Optional onecat keys in the detection group:

| key | default | effect |
|---|---|---|
| `'onecat_bank'` | `'sed'` | `'jwst_flat'`: the JWST bands, one flat f_ν template |
| `'onecat_p_astro'` | 0.8 | the probability that the faintest detections are real |
| `'onecat_kron_image'` | `False` | onecat also writes aperpy's Kron image (below) |
| `'onecat_debug_products'` | `False` | onecat also writes its intermediate images |
| `'onecat_ring_snr'` | 3.0 | grow the segmentation map ring by ring while each ring of G is significant at this level (the source's support); `'off'`: the detection segments. Positions and the Kron ellipses stay those of the detection segments |
| `'onecat_thresh_seg'` | `None` | grow the segmentation map down to this G (sigma) in place of the rings; detections and shapes unchanged |
| `'onecat_ring_psf'` | `False` | with `onecat_ring_snr`: each segment first takes the footprint its peak implies for a point source (the match band's PSF) |

## Two ways to run them

| way | detection | then |
|---|---|---|
| separate | `onecat aperpy <config dir> <group>` | aperpy's `build_detection.py` finds onecat's products and keeps them |
| inside | aperpy's `build_detection.py` calls onecat | the same |

Both give identical products. Running onecat on its own first lets you check its detection (G, the threshold, the noise
QA) before the photometry.

aperpy's `source_extract.py` then reads onecat's segmentation map and SEP objects in place of its own `sep.extract`, and
adds onecat's detection columns (`det_peak`, `det_snr`, `det_template`, `det_flag`, `use_det`) to the catalog.
`combine_catalogs_kronlike.py` keeps them.

!!! note "aperpy's FLAG_CLEANED"
    With `FLAG_CLEANED = True` aperpy runs SEP once more on G, with `clean=True` at onecat's threshold, to flag sources
    that SEP's cleaning would remove. This pass sets `FLAG_CLEAN` and leaves the segmentation map unchanged.

## The Kron image

aperpy measures Kron radii and total fluxes on a combined Kron image: the inverse-variance stack of
`KRON_COMBINED_BANDS`, PSF-matched to the kernel band. If that image exists, `source_extract.py` uses it as it is.
`onecat aperpy --kron-image` (or `'onecat_kron_image': True`) writes it at that path, with each band's rms rescaled by
onecat's noise per overlap region:

    DIR_CATALOGS/<group>_onecat/<kernel>/<group>_KRON_K<kernel>_{optavg,opterr,noise-equal}.fits

## A full mosaic

`examples/uds/run_catalog.sbatch` runs the MINERVA-UDS catalog on a SLURM cluster:

```bash
sbatch --export=ALL,STEPS="onecat apdetect phot" code/onecat/examples/uds/run_catalog.sbatch   # separate
sbatch --export=ALL,STEPS="apdetect phot" code/onecat/examples/uds/run_catalog.sbatch          # inside
sbatch --export=ALL,STEPS=qa code/onecat/examples/uds/run_catalog.sbatch                       # noise QA, afterwards
sbatch --export=ALL,STEPS=section code/onecat/examples/uds/run_catalog.sbatch                  # a 2048 px check
```

Further options: `BANK`, `NOISE_QA`, `QA_MODE`, `DEBUG_PRODUCTS`, `SECTION`, and the limits `ONECAT_THREADS`,
`ONECAT_BAND_THREADS`, `ONECAT_MEMORY_GB` (`examples/uds/README.md`).

## Worked example

`examples/aperpy/run.py` runs both ways, and aperpy's own chi-mean detection for comparison, on a 1024 × 1024 px mock
in ten bands with 1000 galaxies and 16 stars at known positions.

```bash
APERPY=~/code/aperpy python examples/aperpy/run.py
```

| | separate | inside | chi-mean |
|---|---|---|---|
| detections | 519 | 519 | 367 |
| threshold | 4.264σ on G | 4.264σ on G | `thresh` 1.2 |
| mock sources found (of 1016, within 3 px) | 501 | 501 | 373 |
| detections without a mock source | 33 | 33 | 5 |

The separate and inside runs write the same 41 FITS files, identical in every pixel and column. At an equal number of
false detections (onecat's catalog cut at G ≥ 5.33, which has chi-mean's 5), onecat finds 453 of the mock sources, 21%
more than chi-mean; at 29-30 mag 78% against 50%.

![Detections and completeness of aperpy's chi-mean and onecat on the 1024 px mock](img/aperpy_mock_detections.png)
