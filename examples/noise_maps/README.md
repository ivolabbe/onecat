# Noise maps for other packages

`onecat noise-maps` runs onecat's noise model and writes it out as images, so that another package (aperpy, SEP,
photutils) can detect or measure with it. It does not build a detection image.

Per band, from the same measurement as detection (bad native pixels removed; blank sky of the band and of a first
union G; one noise factor and one sky per exposure region; a region with fewer than `region_min_pixels` blank pixels
takes the values of its nearest measured region):

| file | content |
|---|---|
| `<band>_sci_skysub.fits` | science minus the sky of each exposure region |
| `<band>_wht_pixel.fits` | weights for single pixels: 1/sqrt is the measured pixel noise in each region |
| `<band>_wht_kernel.fits` | weights for the detection kernel: put through its matched filter, 1/sqrt gives the measured noise at that scale (pixel correlations included) |
| `<band>_rms_pixel.fits`, `<band>_rms_kernel.fits` | the same as rms (products `rms_pixel`, `rms_kernel`) |
| `<band>_noise_regions.ecsv` | per exposure region: blank pixels, measured or the region it took its values from, factors at both scales, their ratio kappa, sky |
| `phot_sci.fits`, `phot_wht.fits` | product `phot`, one pair for all bands: the photometry image, their inverse-variance flux stack with the kernel-scale noise (band weights `[maps] phot_weights`, default 1: flat f_nu), and its weight; e.g. the template image of a template-fitting code (mophongo). No detection image is built or written |
| `noise_maps.json` | code version, config, kernel FWHM, per band a summary |
| `onecat.log` | the log at DEBUG |

The images keep the input's WCS. Pixels without data (and bad native pixels): sci 0, weight 0, rms inf. A package that
thresholds single-pixel S/N takes `wht_pixel`; one that smooths with the detection kernel and thresholds the
matched-filter S/N takes `wht_kernel`.

## Run

With an onecat config (`[data]` as in the noise-check and strategy configs; `region` optional, default the whole
mosaics; `regions` a GeoJSON pattern, `"auto"`, or absent):

```bash
onecat noise-maps examples/noise_maps/configs/uds_2k_local.toml
```

With an aperpy config: the bands, native science images and weights of a detection group, the kernel FWHM of its
`DETECTION_PARAMS`; output in `DIR_CATALOGS/<nickname>_onecat/noise_maps`:

```bash
onecat noise-maps <aperpy config dir> <nickname> [--regions auto|<pattern with {band}>|none] [--region X0 Y0 W H]
                  [--products sci wht_pixel wht_kernel rms_pixel rms_kernel] [--kernel-fwhm F] [--no-sky] [--out DIR]
```

`--regions auto` (default) builds each band's region map from the grizli exposure table next to its mosaic
(`<root>_wcs.csv`, with regionmap) and keeps it in `<out>/regions`; without a table the band is
one region (warning).

From Python: `onecat.noisemaps.noise_maps(bands, cfg)` returns the maps, `write_noise_maps` writes them.
