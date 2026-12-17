# onecat on 1024 x 1024 px of MINERVA-UDS in three bands, on its own and inside aperpy

onecat detects sources in 1024 x 1024 px (41" x 41") of the MINERVA-UDS n3.0 mosaics in F277W, F356W and F444W, in two
ways:

| way | config | command | products |
|---|---|---|---|
| standalone | `onecat.toml` (onecat's own config) | `onecat run onecat.toml` | `work/onecat/uds_lw_1k*` |
| inside aperpy | `config/config.py` (an aperpy config, detection method `'onecat'`) | aperpy's scripts (`run.py aperpy`) | `work/aperpy/catalogs/LW_onecat/`, aperpy's catalogs |

Both ways use the same settings: the SED template bank over the three bands, the 3.5 px Gaussian detection kernel, noise
and sky per exposure overlap region, the threshold at which the faintest detections are real with probability 0.8,
SEP with the MINERVA release settings, and the segmentation map grown by rings at 3 sigma. They write the same
detection image G, segmentation map, object table and catalog; `run.py` checks this.

## Data

`make_data.py` cuts the section (x 13500, y 13500 of the 34560 x 25344 px mosaics) from the MINERVA-UDS n3.0 mosaics
and copies the v1.3 empirical PSFs and onecat's exposure region maps. Run it where the mosaics are (OzStar), then copy
its output (about 30 MB) to `data/` here:

```
python examples/uds_lw_1k/make_data.py /tmp/uds_lw_1k
rsync -a <host>:/tmp/uds_lw_1k/ examples/uds_lw_1k/data/
```

`data/` then holds `uds_<band>_{sci,wht}.fits` (native 40 mas science images in 10 nJy and inverse-variance weights),
`psfs/<band>_psf.fits` and `regions/<band>_regions.geojson`.

## Run

Install onecat from its repository (`pip install git+https://github.com/ivolabbe/onecat.git`). The aperpy way also
needs an aperpy checkout with `src/onecat_detection.py` (the branch `feat/onecat-detection-module` of
https://github.com/ivolabbe/aperpy) and aperpy's requirements.

```
onecat run examples/uds_lw_1k/onecat.toml                       # standalone only
APERPY=~/code/aperpy python examples/uds_lw_1k/run.py --sfd DIR  # both ways, and the check that they agree
python examples/uds_lw_1k/run.py standalone                      # one way
```

Upstream aperpy's combine step always opens the SFD dust maps (`SFD_dust_4096_{ngp,sgp}.fits`): give their directory
with `--sfd` (or `SFD_DIR`). The config applies no Milky Way correction (`APPLY_MWDUST = None`); combine only adds the
`EBV` column.

## Configs

`onecat.toml` has one section per onecat settings class: `[data]` (images, weights, bands, region maps), `[detect]`
(`onecat.DetectConfig`), `[segment]` (`onecat.SegmentConfig`; `"off"` stands for None) and `[catalog]`
(`onecat.pipeline.CatalogConfig`). Unknown keys are an error. Every setting not given keeps its default.

`config/config.py` is an aperpy config with the keys of aperpy's `config/config_example.py`. onecat reads from it the
detection group (`DETECTION_GROUPS['LW']`: the bands and `'method': 'onecat'`), `DETECTION_IMAGES`, `DETECTION_PARAMS`
(kernel FWHM and the SEP settings; onecat's threshold replaces `thresh`) and the directories. onecat's optional group
keys are `'onecat_bank'`, `'onecat_p_astro'`, `'onecat_ring_snr'`, `'onecat_thresh_seg'`, `'onecat_kron_image'` and
`'onecat_debug_products'`. The flags that need Gaia, PSF star lists, region masks or bands other than these three are
off.

## Output

| file | contents |
|---|---|
| `uds_lw_1k.fits` (`LW_onecat.fits`) | G, the detection significance (header `DETTHR`: the threshold) |
| `_segmap.fits` | segmentation map, grown by rings at 3 sigma |
| `_objects.fits` | SEP's object table of the detection segments (aperpy's Kron ellipses), with `npix_seg` |
| `_cat.fits` | one row per segment: position, shape, `det_peak`, `det_snr`, `det_template`, `det_flag`, `use_det`, an 8 px aperture flux per band |
| `_purity.ecsv` | data and negated detections per bin of `det_snr`: the threshold's purity |
| `work/aperpy/catalogs/LW_onecat/f444w/` | aperpy's photometry and combined catalog on onecat's segmentation |

## Result

onecat 0.1.1 with aperpy `feat/onecat-detection-module` (054d31b), 2026-12-18, laptop, four threads per step:

| | standalone | inside aperpy |
|---|---|---|
| detections | 429 | 429 |
| threshold on G | 3.977 sigma | 3.977 sigma |
| time | `onecat run` 5 s | `build_detection.py` 4 s, `source_extract.py` 36 s, combine 4 s |

G, the segmentation map, the object table and the catalog are identical in the two ways. 354 detections have
`use_det` (`det_snr` >= 5); the median `det_snr` is 8.1. Purity from the negated data: 117 detections and 18 negated
ones (15%) between 3.98 and 4.73 sigma, 67 and 1 (1.5%) between 4.73 and 5.62, none above. The grown segmentation map
covers 2.0 times the area of the detection segments. aperpy's combined catalog has the 429 sources and 495 columns,
with onecat's `det_*` columns.

`ANBP_USE = False` in the config: G of this section has no holes, and upstream aperpy's combine step fails on an
image without any (an empty list to `wcs.all_pix2world`); aperpy's connector branch `feat/onecat-connector` handles it.
