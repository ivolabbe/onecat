# Noise check per overlap region

Is the detection noise right everywhere in a section? `onecat noise-check` measures, on blank sky, the width and the
background offset of the smoothed S/N of every band, and of the detection significance G, per overlap region, for
each noise model. A model is a `DetectConfig.noise` with its options, named `<noise>[@pixel][+sky]`:

| model | rms | sky |
|---|---|---|
| `weight` | 1/sqrt(wht), no reweighting | as it is |
| `classes` | 1/sqrt(wht) x the factor of the pixel's depth class: multi-Otsu classes of wht (`noise_classes`) | as it is |
| `overlap_regions` | 1/sqrt(wht) x the factor of the pixel's overlap region (its set of exposures) | as it is |
| `aperpy` | aperpy's current renormalization, tracked upstream (at ff13c26: weight classes, Gaussian fit to the negative half of the pixel histogram, pixel scale) | as it is |
| `<model>@pixel` | the classes or overlap regions measured on single pixels instead of the kernel-scale S/N | |
| `<model>+sky` | | the sky of every class or overlap region subtracted (onecat's default: `overlap_regions+sky`) |

Classes track depth: every pixel of a class shares one factor wherever it lies. Overlap regions track the sets of
exposures: two areas of the same depth from different visits get their own factors.

The classes and overlap regions measure their factors at the scale of the detection kernel by default: the S/N after
the 4 px Gaussian, which includes the pixel correlations (kappa). Its width on blank sky is the data's autocorrelation
weighted by the kernel's, at every lag, measured without computing the autocorrelation (docs/method.md, "K, kappa and
the pixel correlation C"). At the pixel scale (`@pixel`, and `aperpy`) the noise
of UDS LW at the kernel is 1.8 times and of F250M 2.1 times what the factors give.

A calibrated model gives width 1 and offset 0 in every region.

`aperpy` follows aperpy's main branch at a recorded commit (`onecat.aperpy_sync`). Check an aperpy checkout with
`onecat aperpy-sync <aperpy>/src/build_detection.py`; `ONECAT_APERPY_SRC=<that file> pytest tests/test_aperpy_sync.py`
also compares the chi-mean images of aperpy and onecat on a small mosaic.

## Run

```bash
onecat noise-check examples/noise_check/configs/uds_4k_local.toml      # -v: per-region lines on the screen too
```

The config names the section (`[data]`, as in the strategy configs: mosaics, weight maps, region maps, bands,
region), the cache of its cuts and the output directory. A cache that holds `<band>_sci.npy`, `<band>_wht.npy` and
`<band>_regions.npy` needs no mosaics.

Region maps (regionmap region maps, GeoJSON) come from the exposures' WCS (`pip install onecat[regions]`):

```bash
onecat region-map <root>_wcs.csv <band>_regions.geojson [--section <mosaic.fits> X0 Y0 W H] [--area-min 100]
```

## Output (in `out`)

| file | content |
|---|---|
| `noise_check.json` | per band and model: width (median, rms over regions in %, range) and offset (mean, scatter, range, sigma), fitted parameters (kappa, class factors); per model in the detection image: the same for G, false groups (negated G) and data groups above each threshold; code version and config |
| `regions.ecsv` | one row per region: check (band or detection), band, model, region, blank pixels, median, width, offset |
| `band_width.png`, `band_offset.png` | maps per band (rows) and model (columns), plus 256 px tiles of the last model |
| `detection.png` | per model: G width and offset per joint region, G with the false groups, G histograms |
| `onecat.log` | the log at DEBUG (always written; the screen shows INFO, `-v` DEBUG) |

Band check: models fitted on half A of a 64 px checkerboard, scored on half B. Bad native pixels are removed first
(`Bands.remove_bad_pixels`). Blank sky: `noise.blank_sky`, the same as detection's: no mask in pass 0, then clips at
-5 and +`mask_sigma` (3.5) times the lower-half width around the median, grown 3 px, repeated until the width settles.
No absolute level enters, so the mask is at the same significance for every model. On a mock of drizzle-like noise
(`onecat.noisemock`) the width is within 0.2% of the truth on pure noise; faint sources below the clip widen it by
2-4%.

## Mock check

A config with a `[mock]` table runs the mock check instead (`noisecheck.run_mock`): the noise of every band of the
section is learned per exposure region (`noisemock.learn_band_noise`: pixel and kernel-scale factors, sky, pixel
correlation, bad-pixel fraction), redrawn with one set of sources of known position (`noisemock.survey_mock`, flat
f_nu; the blank-sky median of each band set to zero as by a mosaic's background subtraction, then the data's sky per
region added), and every noise model is scored against the sources.

```bash
onecat noise-check examples/noise_check/configs/uds_2k_mock.toml       # the three data bands
onecat noise-check examples/noise_check/configs/uds_2k_mock10.toml     # ten mock bands, the data bands' noise repeated
```

`[mock]`: `bands` (mock band names; default the data bands), `seed`, `sky` (the data's sky per region, or zero),
`source_density`, `real_snr` (noiseless S/N over the bands of a source counted as recovered, default 2), `false_snr`
(a group whose peak has a noiseless S/N below this is false, default 1), `target` (false groups of the equal-false
comparison; default those of `regions_sky` at the first threshold), `layout`, `learn` (below).

With `layout = "uds_n3.0"` every mock band is built from its exposure layout instead of the data's weight map
(`onecat.layout`): the band's exposure table (shipped in `src/onecat/data/uds_n3.0/wcs`, 24 bands) gives the
exposure-time map and the exposure region map of the section; per region a noise factor over 1/sqrt(wht_per_s x
texp), the extra correlation at the PSF scale on top of the drizzle correlation (square kernel, pixfrac 0.75), and the
sky. With `learn = true` these are learned on the data bands of the section and written to `<out>/noise`; with
`learn = false` they come from the field's tables (`data/uds_n3.0/noise`) and no data are read. A band without its
own values takes those of the data band nearest in wavelength (warning: its depth per second is that band's).

```bash
onecat noise-check examples/noise_check/configs/uds_2k_layout.toml      # the three data bands
onecat noise-check examples/noise_check/configs/uds_2k_layout10.toml    # ten bands, each with its own layout
```

| file | content |
|---|---|
| `mock.md` | per model: G width and median, false groups (no real source in them) against the negated-G estimate, real sources recovered, both per threshold and at an equal number of false groups |
| `mock.json` | the same, the learned noise per band (kappa, corr_sigma, bad-pixel fraction, factors and sky per region), the zero subtracted per band, code version and config |
