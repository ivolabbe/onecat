# Noise check per exposure region

Is the detection noise right everywhere in a section? `onecat noise-check` measures, on blank sky, the width and the
background offset of the smoothed S/N of every band, and of the detection significance G, per exposure region, for
four noise models:

| model | rms |
|---|---|
| `weight` | 1/sqrt(wht) |
| `weight_corr` | kappa/sqrt(wht), kappa the pixel-correlation factor at the kernel scale |
| `aperpy` | 1/sqrt(wht) x aperpy's weight-class factor (no kappa) |
| `regions` | 1/sqrt(wht) x the factor of the exposure region at the kernel scale (onecat's default) |

A calibrated model gives width 1 and offset 0 in every region.

## Run

```bash
onecat noise-check examples/noise_check/configs/uds_4k_local.toml      # -v: per-region lines on the screen too
```

The config names the section (`[data]`, as in the strategy configs: mosaics, weight maps, region maps, bands,
region), the cache of its cuts and the output directory. A cache that holds `<band>_sci.npy`, `<band>_wht.npy` and
`<band>_regions.npy` needs no mosaics.

Region maps (mophongo PSF region maps, GeoJSON) come from the exposures' WCS, in mophongo's environment:

```bash
PYTHONPATH=<onecat>/src <mophongo python> -m onecat.cli region-map <root>_wcs.csv <band>_regions.geojson \
    [--section <mosaic.fits> X0 Y0 W H] [--area-min 100]
```

## Output (in `out`)

| file | content |
|---|---|
| `noise_check.json` | per band and model: width (median, rms over regions in %, range) and offset (mean, scatter, range, sigma), fitted parameters (kappa, class factors); per model in the detection image: the same for G, false groups (negated G) and data groups above each threshold; code version and config |
| `regions.ecsv` | one row per region: check (band or detection), band, model, region, blank pixels, median, width, offset |
| `band_width.png`, `band_offset.png` | maps per band (rows) and model (columns), plus 256 px tiles of the last model |
| `detection.png` | per model: G width and offset per joint region, G with the false groups, G histograms |
| `onecat.log` | the log at DEBUG (always written; the screen shows INFO, `-v` DEBUG) |

Band check: models fitted on half A of a 64 px checkerboard, scored on half B. Blank sky: outside z (or G) > 3 grown
5 px (`mask_sigma`). At 3 sigma pure noise biases the offset by -0.024 sigma and the width by -0.6%; at 5 sigma faint
sources stay in (UDS 4k, G with noise `weight`: offset +0.106 instead of -0.070, width 1.203 instead of 1.130).
