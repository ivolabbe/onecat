# How onecat works

`make_catalog` (and `onecat aperpy`) runs these steps. The formulas are in [Method and statistics](method.md); the
settings in [Configuration](configuration.md).

## 1. Read the bands

Each band's science and weight images are memory-mapped (`Bands.from_fits`). onecat reads one band, or one strip of
rows, at a time, so the mosaic never has to fit in memory whole. Each band can carry an exposure region map: an
integer image of the set of exposures that covers each pixel.

Bad native pixels, with a pixel S/N below the median minus 5 widths, are left out of every later step
(`Bands.remove_bad_pixels`).

## 2. Measure the noise and the sky of every band

The weight map says how deep each pixel is, but not exactly: drizzling correlates the noise, and exposures from
different programs or epochs have different calibrations. onecat measures the noise where it is used, at the scale of
the detection kernel.

1. **Matched-filter S/N.** For band b, z_b is the S/N of the band filtered with its kernel K (a Gaussian, FWHM 4 px by
   default; aperpy's 3.5 px on MINERVA), for rms = 1/√wht:

        z(p) = Σ_q K(q−p) sci(q) w(q) / √(Σ_q K(q−p)² w(q))

2. **Blank sky.** Pixels away from the data edges, below the source clip (iterated clips at −5 and +3.5 widths, grown
   by 3 px), and outside the sources of a first-pass detection image of all bands.
3. **Per overlap region.** On the blank sky of each region: the noise factor (the lower-half width, median minus the
   15.87th percentile, which faint sources do not widen) and the sky (the median). A region with fewer than 40 000
   blank pixels takes the factor and sky of its nearest measured region.
4. **Apply.** The rms of the band becomes the weight-map rms times the region's factor, and the region's sky is
   subtracted from the science image for detection only (the photometry uses the science as it is).

After this step z_b is unit normal on blank sky in every region of every band. On MINERVA-UDS the factors differ by up
to 50% between regions of one band; the [noise QA](qa.md) shows them.

Other noise models (`DetectConfig.noise`): `classes` (one factor per depth class of the weights), `weight` (the weight
map as it is), and `aperpy` (aperpy's own renormalization, kept in step with aperpy's code).

## 3. Filter and combine the bands

The default exact filter follows Lang & Hogg (2026): each band is correlated with its own kernel on its native pixels
(no PSF matching), giving per band a flux map N_b and its weight W_b. For a template k with relative fluxes t_kb (its
SED), the matched S/N is

    S_k = Σ_b t_kb N_b / √(Σ_b t_kb² W_b)

**Template banks** (`--bank`, or the aperpy group key `onecat_bank`):

- `sed` (default): one emission line per band, flat f_ν, a quiescent galaxy at z = 3, star-forming dropouts and a
  little red dot at z = 6. Templates whose main band covers less than 10% of the footprint are dropped. On the 19
  JWST bands of MINERVA-UDS this gives 15 lines and 8 SEDs.
- `jwst_flat`: the JWST bands only, one flat f_ν template: a linear inverse-variance stack.

**Combination.** `union` (default) takes the maximum over the templates; `weighted` and `bayes` weight the templates
by a prior ([Method and statistics](method.md)).

## 4. Make G, a significance in Gaussian sigma

The maximum over templates is not unit normal on noise: more templates give more chances. onecat draws Gaussian noise
through the same templates (Monte Carlo, `DetectConfig.null_draws`) and maps the statistic to the sigma of a unit
normal with the same tail probability. The result, G, has the same false-detection rate per pixel for any bank.

onecat also records, per pixel, which template wins (`_template.fits`) and which templates are above the union's
threshold (`_flags.fits`, one bit per template). A source's bits say which SEDs detect it, so a sample can be
selected by SED after the catalog is made.

## 5. Set the threshold from the negated data

1. Build G of the negated science images (sources become holes; only noise peaks remain above zero), with the same
   noise model.
2. Run SEP on G and on the negated G at a low scan threshold (3σ), with the survey's deblending settings (minarea,
   `deblend_nthresh`, `deblend_cont`, `clean`; on MINERVA aperpy's `DETECTION_PARAMS`).
3. Compare the number of detections in the data and in the negated data as a function of their peak on G. The
   threshold is the lowest peak at which the faintest catalog entries are real with probability p_astro (0.8 by
   default; `CatalogConfig.p_astro`, `--p-astro`, or the aperpy group key `onecat_p_astro`).

The purity table (`_purity.ecsv`) records the counts on which the threshold rests.

## 6. Segment and write the catalog

SEP segments G once more, at the threshold, with the same deblending settings and no filter (G is already filtered).
For each segment onecat measures:

| column | meaning |
|---|---|
| `det_peak` | the peak of G in the segment (sigma) |
| `det_snr` | the matched-filter S/N of the best template there |
| `det_template` | the index of that template |
| `det_flag` | bit k set if at least minarea pixels have S_k above the union's threshold |
| `use_det` | `det_snr` ≥ 5 |

and one aperture flux per band (8 px diameter). aperpy reads the segmentation map and objects and measures the full
photometry on them ([onecat with aperpy](aperpy.md)).

Optionally the segments then grow down to a lower level of G (`SegmentConfig.thresh_seg`, `--thresh-seg`, or the
aperpy group key `onecat_thresh_seg`; off by default): each segment takes the pixels down to that level around it, a
watershed that splits neighbors at the saddle between them, and x, y, a, b, theta and npix are measured again on it
(on the S/N of the winning template where the detection image keeps it). The detections, their order and the `det_*`
columns stay those of the threshold; only the segmentation map and the shapes change. A grown segment no longer
depends on where detection stopped: on a 1024² UDS section, |a(T)/a(T+1) − 1| has median 0.105 for the detection
segments and 0.000 grown to 1.5σ (20% of the sources still change by more than 1%, next to a neighbor detected at T
only; `validation/seg_grow.py`). At 1.5σ faint segments also take connected noise, so their a grows by a median 2.3x
(det_snr 5–7); check the level against injected sources before using it.

## 7. Optional products

| product | option |
|---|---|
| aperpy's Kron image: the inverse-variance stack of the PSF-matched `KRON_COMBINED_BANDS`, with onecat's noise per region | `--kron-image`, group key `onecat_kron_image` |
| the flux stack F and its error | `--total-image` |
| noise QA, per region and per tile, before and after the noise model | `--noise-qa sample\|full`, or `onecat noise-qa` afterwards |
| intermediate images (negated G, per band S/N, noise factor, sky) | `--debug-products`, group key `onecat_debug_products` |

## The chi-mean, for comparison

`ChiMeanImage` builds aperpy's kind of detection image (the root mean square of the band S/N, positive or sign-blind)
with onecat's noise model, as a benchmark. The [aperpy example](aperpy.md#worked-example) compares the two.
