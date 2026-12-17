# onecat

*One catalog is all you need.*

One detection image, one segmentation map, one catalog. onecat builds a multi-band detection image that is a matched
filter for every SED in a bank of templates at once (max-matched), records which templates detect each source, and
measures the purity of the detections on the negated data and their completeness by injection. It runs SEP once on
the detection image and writes the segmentation map, the per-SED bit map and a simple one-aperture catalog; the full
photometry and total fluxes stay in aperpy and ABC-Kron, which read onecat's products.

![One catalog, samples selected after the fact by their SED bits, and one simulation per sample](docs/img/select_after_the_fact.png)

Manual: `docs/` (MkDocs; `pip install -e ".[docs]" && mkdocs serve`, built on Read the Docs from `.readthedocs.yaml`).
The data flow of onecat, aperpy and ABC-Kron on one page: [docs/manual/index.html](docs/manual/index.html).

## Install

From the repository (onecat is not on PyPI):

```bash
pip install git+https://github.com/ivolabbe/onecat.git      # numpy, scipy, astropy, scikit-image, sep 1.4.1, regionmap
git clone https://github.com/ivolabbe/onecat.git && cd onecat
pip install -e ".[test]"                                    # a checkout, + pytest, ruff
```

## Input

N bands on one pixel grid, PSF-matched to one band (F444W for MINERVA), each a background-subtracted science image
and a weight (inverse variance) or rms image.

## Use

```python
import onecat as oc

bands = oc.Bands.from_fits({"f444w": ("f444w_sci.fits", "f444w_wht.fits"), ...})   # or Bands.from_arrays
det = oc.DetectionImage.build(bands, oc.default_bank(bands.names))                 # DetectConfig: kernel, threshold
oc.write_detection(det, "uds_onecat.fits")                                           # G, template map, flag map, meta

seg = oc.segment(det.g, det.thresh_sigma)                    # SEP, no filter, MINERVA v1.4 settings
cols = oc.detection_columns(seg.segmap, det, minarea=3)      # det_peak, det_snr, det_template, det_flag, use_det
```

From the command line, with onecat's own config (a TOML file, one section per settings class; full example with data
and a check against the aperpy route: `examples/uds_lw_1k`):

```bash
onecat run examples/uds_lw_1k/onecat.toml      # G, threshold, segmentation map, objects and catalog
```

```toml
name = "uds_lw_1k"
out = "work/onecat"
bank = "sed"                                    # or "flat": one flat f_nu template

[data]
sci = "data/uds_{band}_sci.fits"                # native images and inverse-variance weights
wht = "data/uds_{band}_wht.fits"
bands = ["f277w", "f356w", "f444w"]
regions = "data/regions/{band}_regions.geojson" # exposure overlap regions; "auto"; omit: one region per band

[detect]                                        # onecat.DetectConfig
kernel_fwhm = 3.5
[segment]                                       # onecat.SegmentConfig ("off" for None)
ring_snr = 3.0
[catalog]                                       # onecat.pipeline.CatalogConfig
p_astro = 0.8
```

With aperpy (an aperpy with `src/onecat_detection.py`), set `DETECTION_GROUPS[<group>]['method'] = 'onecat'` and run
aperpy as usual: `build_detection.py` calls `onecat.adapters.aperpy.build`, or run `onecat aperpy <config dir>
<nickname>` first and `build_detection.py` uses its products. onecat runs SEP once with the config's
`DETECTION_PARAMS` (its threshold from the negated data replaces `thresh`); `source_extract.py` reads onecat's
segmentation and objects in place of its own SEP call and adds the `det_*` columns. Both ways, worked on a mock with
identical results: `examples/aperpy`; on 1024 x 1024 px of MINERVA-UDS, with the standalone run for comparison:
`examples/uds_lw_1k`.

Only the noise model, as images for another package (sky-subtracted science, weights or rms at the pixel and the
kernel scale per exposure region; `examples/noise_maps`):

```bash
onecat noise-maps <config.toml>                      # onecat config
onecat noise-maps <aperpy config dir> <nickname>     # an aperpy detection group
```

Purity and threshold:

```python
data, neg = oc.negated_snr(bands, det)                      # det_snr of the detections in the data and the negated data
table = oc.purity_table(data, neg, det.thresh_flag, area_arcmin2=area)
t = oc.threshold_for_purity(data, neg, det.thresh_flag, max_false=0.1)   # faint factor of two at most 10% false
```

Completeness:

```python
pos = oc.empty_positions(rng, seg.segmap, valid, n=220, margin=124)
tab = oc.completeness(bands, det, psf, sed, mags, pos)       # sed: flux per band relative to the magnitude's band
m50, width = oc.logistic_fit(tab["mag"], tab["detected"])
```

The chi-mean as a benchmark (every band's S/N smoothed first, then scaled to unit noise; positive S/N only):

```python
chi = oc.ChiMeanImage.build(bands, oc.DetectConfig(thresh_sigma=4.0))   # positive=False: the sign-blind chi-mean
neg = oc.ChiMeanImage.build(bands, negate=True, like=chi)               # false detections of the noise
seg = oc.segment(chi.image, chi.thresh)                                 # SEP, no filter
win = chi.window(scis, whts)                                            # the same image on a window of the bands
chi.write("uds_chi_pos.fits")                                           # and uds_chi_pos_meta.json
```

The default is the exact filter: per-band matched filters on the native bands (Lang & Hogg 2026), every band with its
own kernel, no PSF matching. The noise is the weight-map rms times one factor per exposure region, measured on the
matched-filter S/N of each band's kernel by `DetectionImage.build`; remove bad native pixels first
(`bands.remove_bad_pixels()`). `combine` is `union` (default), `weighted` (a threshold per
template from `Template.prior`) or `bayes` (mixture over the bank with an exponential flux prior); G comes from the
statistic's distribution on Gaussian noise. `oc.STACK` is the stack filter on PSF-matched bands.

```python
cfg = oc.DetectConfig(combine="bayes")                       # filter="exact", null="mc", noise="overlap_regions"
kern = oc.source_kernels(psfs, re_pix=1.75)                  # PSF_b x exponential source; default: one 4 px Gaussian
print([oc.effective_fwhm(k) for k in kern])                  # closest Gaussian FWHM (px) and overlap per band
det = oc.DetectionImage.build(bands, bank, cfg, kernels=kern)                  # optional corr= (band_correlation)
run = oc.make_catalog(bands, bank, cfg, kernels=kern)                          # purity threshold on G, SEP, catalog
seg = oc.segment(det.g, det.thresh_sigma, oc.SegmentConfig(backend="saddle"))  # legacypipe saddle-point deblending
p_astro = oc.pastro(data, neg, det.thresh_flag)(cat["det_snr"])                # 1 - negated / data at that det_snr
chi = oc.ChiMeanImage.build(bands, scale="exact")            # chi-mean on its exact noise distribution (unit normal)
```

Detection-strategy test (several detection images of one section at equal false count, completeness per SED class),
from one configuration file (`examples/detection_strategies`):

```bash
onecat strategy examples/detection_strategies/configs/uds_cutout.toml      # prepare, inject, summarize
```

SEDs of injected sources from the population mix:

```python
mix = oc.PopulationMix.load()
k = mix.draw(rng, mags)                                      # class of each source, by its F444W AB magnitude
sed = mix.seds(bands.names)[k]                               # flux per band for unit flux in F444W
sed = mix.seds(bands.names, weights=w)[k]                    # or for unit flux in the flux stack with weights w
```

Total-magnitude image for ABC-Kron (flux stack of every band redward of 1 µm and its error):

```python
oc.write_total_image(bands, det, "uds_total.fits")           # also writes uds_total_err.fits
```

## Statistics in onecat

Every statistic below is built from z, each band's matched-filter S/N for rms = 1/√w (K the 4 px Gaussian detection kernel, w = wht, p the pixel, q the pixels within 7 px of p). The noise model makes z_b / f_b unit normal on blank sky in every overlap region or class. Code names in the last column.

    z(p) = Σ_q K(q−p) sci(q) w(q) / √(Σ_q K(q−p)² w(q))

**Per band: noise and its calibration**

| statistic | definition | code |
|---|---|---|
| z, the band S/N at the kernel | z(p) = Σ_q K(q−p) sci(q) w(q) / √(Σ_q K(q−p)² w(q)) | `noise.matched_snr`, `matched.band_maps` |
| pixel S/N | sci √w | `noise.matched_snr(kernel=None)` |
| sky level at the kernel | K ∗ (sci w) / (K ∗ w) | `noise.matched_flux` |
| width and median on blank sky | width = median − 15.87th percentile; blank sky by iterated clips at −5 and +3.5 widths, grown 3 px | `noise.lower_half_sigma`, `noise.blank_sky` |
| noise factor f and sky per region or class | width and median of z per overlap region or weight class; small regions take those of their nearest measured one | `noise.region_noise_factors`, `noise.weight_classes` |
| aperpy's factors | Gaussian fit to the negative half of the pixel histogram per weight class, pixel scale | `noise.aperpy_factors` |
| bad native pixels | pixel S/N below median − 5 widths | `noise.bad_pixel_cut` |
| κ | factor_kernel / factor_pixel; or √(Σ_d A(d) ρ(d) / A(0)), the data's autocorrelation weighted by the kernel's | `width ratio`, `noise.correlation_factor` |
| ρ, pixel autocorrelation | Σ z_i z_(i+d) / Σ m_i m_(i+d) on blank sky, lags ≤ 6 px (mock noise and noise maps only) | `noise.pixel_autocorrelation` |
| R, band correlation | correlation matrix of the unit-variance band maps N_b / √W_b on blank sky | `matched.band_correlation` |

**Detection: combining the bands (exact filter, the default)**

| statistic | definition | code |
|---|---|---|
| template S/N S_k and flux F_k | S_k = Σ_b t_b N_b / √(Σ_b t_b² W_b) (with R if given); F_k its maximum-likelihood flux, σ_F its error | `matched.template_snr` |
| union (default) | max_k S_k | `matched.statistic(combine="union")` |
| weighted union | max_k [ln w_k + S_k \|S_k\| / 2] | `combine="weighted"`, `matched.template_term` |
| SED Bayes | ln Σ_k exp(ln w_k + ln BF_k), ln BF_k = ln β_k + ln Φ(S_k − β_k) − ln φ(S_k − β_k), exponential flux prior | `combine="bayes"`, `matched.log_bayes_factor`, `matched.flux_scales` |
| G, the significance | Φ⁻¹ of the statistic's distribution on Gaussian noise (Monte Carlo body, union-bound tail), or G = Φ⁻¹(Φ(S_max)^K_eff) | `matched.null_table`, `significance.gaussianize` |
| K_eff | the number of independent unit normals with the same median maximum | `matched.effective_templates_vectors`, `significance.effective_templates` |
| stack filter (earlier default) | D_k = Σ_b t_b sci_b / rms_b² / √(Σ_b t_b² / rms_b²) on PSF-matched bands, smoothed, max over k, Gaussianized; F the flux stack | `stack.matched_stack`, `stack.flux_stack`, `detimage.smoothed_max` |
| chi-mean (benchmark) | C = (√Σ_b z_b² − μ_n) / σ_n, positive (max(z_b, 0)) or sign-blind, smoothed first; or Φ⁻¹ of its exact null | `chimean.chi_mean`, `chimean.chi2_significance` |
| aperpy's chi-mean | the same on unsmoothed band S/N with aperpy's factors | `aperpy_sync.chi_mean_image` |

**Catalog and threshold**

| statistic | definition | code |
|---|---|---|
| det_peak, det_snr, det_template | peak of G in the segment (σ); matched-filter S/N and index of the best template there | `catalog.detection_columns` |
| det_flag | bit k if at least minarea pixels of the segment have S_k at or above the union's threshold | `catalog.template_flags`, `significance.flag_threshold` |
| det_contrast | peak of G minus the 16th percentile of G in a 10–20 px annulus | `catalog.annulus_contrast` |
| p_astro | 1 − N_neg / N_data per det_snr, from the negated data (isotonic fit); the catalog threshold at p_astro 0.8 | `purity.pastro`, `purity.threshold_for_pastro` |
| faint false fraction | N_neg / N_data with t ≤ det_snr < 2t | `purity.faint_false_fraction`, `purity.threshold_for_purity` |
| equal false count | the lowest threshold with at most n negated detections | `purity.threshold_for_count`, `noisecheck.threshold_for_false` |

**Validation (onecat noise-check, onecat.noiseqa)**

| statistic | definition | code |
|---|---|---|
| noise statistics of z, the stack and G | widths p16, MAD, clipped std, upper half; offsets median, clipped mean, mode; negative tails below −3, −4, −5 widths against a Gaussian | `noisecheck.noise_stats` |
| width and offset per region and per tile | per overlap region, weight class, joint region or 128 px tile, before and after the model; against the weight | `noisecheck.region_stats`, `noiseqa.noise_qa` |
| statistical error of a region or tile | from the two halves of a checkerboard | `noisecheck.half_errors` |
| false and detected groups | connected groups of at least 5 px above a threshold in the negated G and in G | `noisecheck.detection_noise` |
| mock truth | false: groups whose peak has a noiseless S/N below 1; recovered: sources of noiseless S/N ≥ 2 inside a group; compared at equal true false count | `noisecheck.truth_check`, `noisecheck.threshold_for_truth` |

## What it writes

| File | Content |
|---|---|
| `<name>.fits` | G, the unit-normal significance (float32); header KEFF, DETTHR (SEP threshold, σ), FLAGTHR, KERNFWHM, NTEMPL, TMPLnnn, SIGMnnn |
| `<name>_template.fits` | index of the winning template per pixel (int16, −1 without data) |
| `<name>_flags.fits` | flag map: bit k where S_k of template k is above the union's threshold |
| `<name>_meta.json` | bands, templates and weights, noise factors, σ_k, K_eff, thresholds, kernel; exact filter: combine, kernels, band correlations, null table, flux prior |
| `<name>_snr.fits` | exact filter: S/N of the winning template per pixel (float32) |
| `<name>_segmap.fits` | the catalog run (`make_catalog`): segmentation map, SEP's segments grown ring by ring while each ring of G is significant at 3σ (`SegmentConfig.ring_snr`) |
| `<name>_objects.fits`, `<name>_cat.fits` | SEP's object table of the detection segments (with `npix_seg`, the grown area) and the catalog |

Catalog columns (`detection_columns`): `det_peak` (peak of G, σ), `det_snr` (matched-filter S/N of the best template),
`det_template`, `det_flag` (bit k: detected by template k alone), `use_det` (`det_snr` ≥ 5); with `annulus=(10, 20)`
also `det_contrast` (peak of G minus the 16th percentile of G in a 10-20 px annulus).

## Default templates

One emission line per band (in every band that contains it, flux density ∝ 1/bandwidth), flat f_ν, a quiescent galaxy
at z = 3, a typical star-forming galaxy at the redshift where F090W, F115W, F150W, F200W or F277W has dropped out
(Lyman α at the band's red half-power edge: z = 7.2, 9.5, 12.7, 17.3, 24.7; a dropout template needs its dropout band
among the bands) and a little red dot at z = 6 (band values in
`src/onecat/data/shape_templates.json`, made by `scripts/make_shape_templates.py` from EAZY templates, the odyssey
average LRD SED and the EAZY filter curves). Line templates only for non-HST bands (a line in a broad HST band adds a few percent to its flux;
HST bands still count in the SEDs). Templates whose main band covers less than 10% of the footprint are dropped
(`covered_bank`, `DetectConfig.min_coverage`); on the 19 bands of the MINERVA-UDS detection section this gives 15 lines + 8 SEDs.

![The default bank for the 19 bands of the UDS detection section](docs/img/default_bank.png)

The figure (`scripts/plot_default_bank.py <out.png> [--bands ...]`) shows the bank for the 19 bands of the UDS
detection section: the continuum templates as flux density per band, and every template as a row of band weights.

Prior weights for the weighted and Bayesian combinations, measured on the MINERVA UDS and EGS release catalogs
(`scripts/make_bank_prior.py`; method and table in `docs/method.md`, "The template prior"):

```python
bank = oc.with_priors(oc.default_bank(bands.names))          # flat 64%, F115W dropout 16%, ..., one line 0.03-0.6%
```

## Population mix

`PopulationMix.load()` reads `src/onecat/data/population_mix.json`: 15 SED classes (redshift bins 0-1, 1-2, 2-3,
3-4.5, each split at rest-frame U − V = 0.3 and 0.8 into blue, mid and red; 4.5-6, 6-8 and 8-20 as one class each),
their share of the sources in seven F444W AB bins from 22 to 29, and each class's SED in the 30 ACS and NIRCam
bands. Outside 22.5-28.5 AB the shares of the nearest bin are used. The table is made by
`scripts/make_population_mix.py` from DJA EAZY fits (shares: GOODS-S and GOODS-N; SEDs: PRIMER-UDS). Figure:
`docs/img/population_mix.png`; definitions and limits: `docs/method.md`.

## Tests

```bash
pytest            # about 290 tests on mock images, a few minutes
```

Method: `docs/method.md`. Requirements and design: `docs/REQUIREMENTS.md`, `docs/DESIGN.md`.
