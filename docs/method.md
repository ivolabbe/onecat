# onecat: method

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

## Noise

The statistic every calibration and check runs on is z, each band's matched-filter S/N for rms = 1/√w:

    z_b(p) = Σ_q K(q−p) sci_b(q) w_b(q) / √(Σ_q K(q−p)² w_b(q))

The noise model makes z_b / f_b unit normal on blank sky in every overlap region or class (f_b, the factor, is the
width of z_b there); detection thresholds combinations of these terms; `onecat noise-check` and the noise QA measure
the width and offset of z, of their stack and of G.

Each band's rms is 1/√w from its weight map w, times factors measured on the data. `DetectConfig.noise` sets how
the factors are grouped:

| noise | groups by | sky |
|---|---|---|
| `weight` | nothing: 1/√w as it is | none |
| `classes` | depth buckets: multi-Otsu classes of w (`noise.weight_classes`; w tracks the exposure time) | per class, optional |
| `overlap_regions` | space: each set of exposures, from the band's region map (default) | per region |
| `aperpy` | aperpy's current algorithm, tracked upstream (`onecat.aperpy_sync`; at ff13c26: weight classes at pixel scale) | none |

For `classes` and `overlap_regions`, `noise_scale` is "kernel" (default) or "pixel", and `subtract_sky` is on by
default. The steps below are those of `overlap_regions` (`detimage.measure_region_noise`); `classes` takes the weight
classes in place of the overlap regions. No absolute scale of the weights enters.

1. Bad native pixels: S/N sci·√w below its median − 5 × its lower-half width, on native pixels before any smoothing
   (`Bands.remove_bad_pixels`). They read as weight 0 in every build: data, negated data, injection windows, PSF
   matching.
2. Per band, the matched-filter S/N of its kernel for rms = 1/√w, z = K * (sci w) / √(K² * w) (`noise.matched_snr`, the
   S/N that detection thresholds). Its blank-sky width is one factor for the band. Blank sky (`noise.blank_sky`): no
   mask at first, then clips at −5 and +3.5 times the width around the median, grown 3 px, repeated until the width
   settles.
3. A first G with those factors; its blank sky masks every source of the union, also those faint in one band.
4. Per overlap region (the band's regionmap region map; a band without a map is one region), the
   lower-half width of z on that blank sky (median − 15.87th percentile, `noise.lower_half_sigma`), and the sky: the
   median of the kernel's flux estimate K * (sci w) / (K * w) on that blank sky (`RegionNoise.sky`). A region with fewer
   than 40 000 blank pixels (sampling error of a factor about 2.5%) takes the factor and sky of its nearest measured
   region (`noise.nearest_measured`: the measured region nearest to most of its pixels).
5. Every detection build subtracts the sky of each region from the science pixels (`DetectConfig.subtract_sky`, the
   default; data, negated data, injection windows, PSF matching). A sky that the bands share adds up in G: ten bands
   of white noise with +0.03σ each at the kernel scale give G +0.07σ, and the negated image, which counts the false
   detections, then misses part of those of the data. With the subtraction G is at +0.01σ. The photometry takes the
   science pixels as they are. A G median on blank sky beyond ±0.02σ warns.

The median is the sky estimator. On the 2048² noise mock with faint sources (11% of the pixels above 1σ) it sits
+0.10σ above the noise zero; a Gaussian fitted to the lower half of the histogram sits higher (+0.14 to +0.42σ by fit
range), because faint sources shift the whole distribution, not only its upper half. The zero of a mosaic is set by
its background subtraction in the same way.

The factor contains the pixel correlations at the kernel scale: drizzled pixels correlate, so the noise of single
pixels is lower (UDS LW at 40 mas: 0.55–0.58 × 1/√w) than at the 4 px kernel (0.98–1.06 × 1/√w). On a mock of
drizzle-like noise (`onecat.noisemock`) the width is within 0.2% of the truth on pure noise and with bad pixels; faint
sources below the clip widen it by 1.6–3.2%. `noise="weight"` takes 1/√w as it is.

### K, kappa and the pixel correlation C

Notation: K is the detection kernel, an array (a vector in Kᵀ C K); κ is a number; K_eff, in the maximum over
templates, counts templates.

K is the detection kernel. It is chosen, not measured: a unit-sum 2D Gaussian of FWHM 4 px sampled at pixel centers
(`significance.gaussian_kernel`):

    σ_K = FWHM / 2.35 = 1.702 px
    K(i, j) = exp(−(i² + j²) / (2 σ_K²)) / N,   i, j = −7 … +7 (15 × 15 px),   N such that Σ K = 1

Its peak is 0.0549 and ‖K‖₂ = 0.166 (1 / ‖K‖₂ = 6.03).

C is the pixel correlation matrix of the noise, a property of the data (drizzle, PSF). The noise is stationary, so C
is fixed by the autocorrelation ρ alone: C(p, q) = ρ(p − q).

κ (kappa) is one number per band, or per region: how much K inflates the noise because of C, compared with independent
pixels of rms 1/√w. With A = K ∗ K the autocorrelation of the kernel:

    κ² = Kᵀ C K / Kᵀ K = Σ_d A(d) ρ(d) / A(0)

For white noise κ = 1 for any K. For drizzled UDS at the 4 px Gaussian, κ is 1.77 (F444W), 1.82 (F356W) and 2.10
(F250M); drizzle alone (square kernel, pixfrac 0.75) gives 1.59. A wider K gives a larger κ.

**How κ is measured: directly, without C.** Per band, with w = wht, on blank sky (sources masked by the first-pass G
and the band's own clip, grown 3 px):

    factor_pixel  = width of  sci √w                                        (single pixels)
    factor_kernel = width of  z(p) = Σ_q K(q−p) sci(q) w(q) / √(Σ_q K(q−p)² w(q))   (matched filter, 4 px)
    width         = median − 15.87th percentile
    κ             = factor_kernel / factor_pixel

p is the pixel where z is evaluated; q runs over the pixels within 7 px of p, and K(q−p) is the kernel weight at that
offset. The width is the lower-half σ, so faint sources and sky offsets do not enter. z is the S/N each pixel would
have if the pixels were independent with rms 1/√w.

The variance of the filtered noise is the autocorrelation of the data weighted by the autocorrelation A of the filter:

    Var(K ∗ n) = Σ_d A(d) Cov(d),         A(d) = Σ_i K_i K_(i+d)
    width(z)²  = Σ_d A(d) ρ(d) / A(0) = κ²     (relative to 1/√w; constant w for simplicity)

So the noise detection uses is the data's autocorrelation weighted by the filter's. Detection never computes the
autocorrelation: it filters the data with K and takes the width of z on blank sky, which equals this weighted sum with
every lag included, with no ρ cutoff, no FFT over masked pairs and no correction at mask edges. ρ is computed
explicitly only where a model of the noise is needed: to color mock noise and to split `onecat noise-maps` into pixel
and kernel products; there the sum stops at 6 px. Detection uses factor_kernel per region or class (rms = factor_kernel / √w); κ is a diagnostic. A factor
measured at the pixel scale (`noise_scale="pixel"`, and aperpy) misses κ, and weights the bands wrongly against each
other: (2.10 / 1.77)² = 1.41 for F250M against F444W.

**How C is measured** (only for mock noise and the pixel/kernel split of `onecat noise-maps`):
`noise.pixel_autocorrelation`, on blank sky (mask m = 1), in the central 2048 × 2048 px, with z = sci / rms and its
mean subtracted:

    ρ(d) = Σ_i z_i z_(i+d) / Σ_i m_i m_(i+d)       (FFT; only pixel pairs that are both blank)

normalized to ρ(0) = 1, for lags |d| ≤ 6 px (13 × 13). κ then follows from the formula above
(`noise.correlation_factor`). This route misses correlation beyond 6 px; the direct width ratio does not.

## Matched stack of one template

A template is the relative flux t_b of an SED in each band b. With all bands on one PSF:

D = Σ_b t_b sci_b / rms_b² / √(Σ_b t_b² / rms_b²)

D is the S/N image of a source with that SED; it is the optimal linear combination of the bands for it. The flux
stack

F = Σ_b t_b sci_b / rms_b² / (Σ_b t_b² / rms_b²)

is its total-magnitude image.

## Smoothing and the maximum over templates

Each D_k is smoothed with one Gaussian (FWHM `kernel_fwhm`, default 4 px; the MINERVA release filters with 3.5 px)
and divided by its measured smoothed
noise σ_k (σ-clipped standard deviation on a fixed grid of pixels):

S_k = (kernel ∗ D_k) / σ_k,   S_max = max_k S_k.

A pixel is above a threshold in S_max if and only if it is above it in at least one S_k. S_max is mapped to a
unit-normal significance

G = Φ⁻¹(Φ(S_max)^K_eff),

with K_eff, the effective number of independent templates, from the median of max_k(−S_k): K_eff = ln(1/2) / ln Φ(median).
SEP segments and deblends G without a further filter, at a threshold t in σ. The equivalent threshold on one template
is t_flag = Φ⁻¹(Φ(t)^(1/K_eff)).

## Detection columns

For each segment: the peak of G (`det_peak`), the S/N of the best template there, S_max = Φ⁻¹(Φ(det_peak)^(1/K_eff))
(`det_snr`), the winning template (`det_template`), and `det_flag`, bit k set where at least minarea pixels of the
segment have S_k ≥ t_flag: the source is detected by template k alone. A sample selected on template X is the
catalog with bit X set; its completeness follows from injections and S_X alone (`template_selection`).

## Purity

The negated bands, run through the same detection (same noise factors, σ_k, K_eff and threshold), turn sources into
negative features that G does not detect; noise, its correlation and the reduction artifacts stay. Their detections
estimate the false detections.

The catalog threshold (`make_catalog`, `CatalogConfig.rule = "pastro"`) is the det_snr at which the faintest entries
are real with probability p_astro = 0.8 (`threshold_for_pastro`). p_astro can only rise with det_snr, so the share r
of negated detections among all detections, data and negated, sorted by det_snr, is fitted as a non-increasing step
function (isotonic regression). The fit pools neighbours until the share falls monotonically: the counts set the
width of every step, and one bright negated detection among many data detections cannot move the threshold. Then

    N_neg / N_data = r / (1 − r)
    p_astro = 1 − r / (1 − r)

and the threshold is the lowest det_snr of the first step with p_astro ≥ 0.8. `pastro_at` gives p_astro at one det_snr
from a slice centered on it that holds a set number of negated detections.

The earlier rule (`rule = "faint_fraction"`) takes the lowest threshold t at which the false fraction among detections
with t ≤ det_snr < 2t (the faintest factor of two, 0.75 mag) is at most 10%. False detections pile up just above the
threshold, so a 10% average over that bin means about 30-40% false right at the threshold. To compare detection
methods, set every image to the same number of negated detections (`threshold_for_count`). A `use_det` flag marks
det_snr ≥ 5.

**Names.** Method names follow Lang & Hogg (2026): the SED union is the maximum over the bank (earlier "max-matched"),
SED Bayes the Bayesian mixture, chi-squared the chi-mean smoothed first, chi-positive its positive-only version, and
the single-band union the union with one template per band. Code and run records keep their keys.

## Chi-mean, smoothed first

`ChiMeanImage` is the chi-mean with the smoothing done before the bands are combined, the benchmark next to G. For
band b with science image sci_b and weight-map rms rms_b, and the Gaussian kernel K of the detection:

    y_b  = K * (sci_b / rms_b)
    z_b  = y_b / s_b
    chi2 = sum_b max(z_b, 0)^2
    C    = (sqrt(chi2) - mu_n) / sd_n

s_b is the noise of the smoothed S/N image y_b, measured once per band on the data: the width of a zero-mean
Gaussian fitted to the negative half of the histogram of y_b. The scaling to unit noise therefore follows the
smoothing: a unit-variance white-noise image smoothed with the 4 px kernel has a scatter of ||K|| = 0.17, and
correlated pixels raise it. mu_n and sd_n are the mean and scatter of sqrt(chi2) on unit-normal noise for the n
bands with data at the pixel (for the positive sum, a binomial mixture of chi distributions with E[chi2] = n / 2),
so C has zero mean and unit scatter on noise at any coverage. Its upper tail is chi-like, not Gaussian: the
threshold comes from the detections in the negated data. With `positive=False` the negatives are kept (the
sign-blind chi-mean, which has no negated-data test).

C is not linear in the data. A flux cannot be measured on it and a source cannot be added to it: an injection adds
the source to every band and C is rebuilt in a window with the stored rms factors, s_b and kernel (`window`,
`build(like=)`). Every y_b is linear, so the rebuild is exact farther than the kernel half-width from the window
edge.

s_b assumes a sky level of zero. A constant offset of a few percent of the pixel rms is a large fraction of s_b
(0.19 times the pixel rms for white noise) and the positive sum does not average it out: the background of every
band must be flat and zero to that level.

## Exact filter: per-band matched filters (Lang & Hogg 2026)

The exact filter is the default (`DetectConfig()`, `filter="exact"`, since 2026-12-13; `onecat.STACK` is the stack
filter above, on PSF-matched bands). It builds the detection image from one matched-filter map per native band, as
Lang & Hogg (2026, AJ 171, 231) derive it (`onecat.matched`). Each band b is correlated with its own kernel K_b, and every pixel is
weighted by its inverse variance:

    N_b = K_b ⋆ (sci_b / rms_b²)
    W_b = K_b² ⋆ (1 / rms_b²)

K_b is the profile of a source in band b, with unit sum: one Gaussian for every band (the default, FWHM `kernel_fwhm`
= 4 px), or the band's PSF convolved with a source (`source_kernels(psfs, re_pix)`; "Kernels" below). N_b / W_b is the maximum-likelihood flux of a
source with that profile centered on the pixel, and 1 / √W_b its error. For a template k with relative fluxes t_kb:

    A_k = Σ_b t_kb N_b
    B_k = Σ_b t_kb² W_b
    F_k = A_k / B_k
    S_k = A_k / √B_k

F_k is the maximum-likelihood flux of a source with that SED, in the flux units of a band with t = 1, and S_k its S/N
(Lang & Hogg Eqs. 26 and 27). The bands are not PSF-matched: each keeps its own resolution, and a band with a much
broader PSF (MIRI, IRAC) enters with its own kernel. Injections then render the source with each band's PSF. S_k is
linear in the science images, so a window rebuild with an injected source is exact, as for the stack filter.

Where all bands share one kernel and the depth is flat, S_k equals the stack filter's (K ∗ D_k) / ‖K‖ (test:
G within 0.03 σ). On white noise both filters have unit variance also at depth steps, holes and coverage edges (mock
patch: 1.00 ± 0.02 for either). The exact filter adds the per-band kernel, the flux F_k, and the combinations below.

**Coadd against detection maps.** Two bands with Gaussian PSFs of σ = 1.5 and 3 px and equal single-band S/N: any
coadd, whatever its weight, followed by detection with the coadd's PSF reaches at most 0.948 of the S/N of the
combined detection maps (analytic; measured on injected sources within 1%). Lang & Hogg Fig. 1 shows the same.

![Coadd-then-detect against detection maps](img/lang_fig1_coadd.png)

### Pixel noise and correlations (simulations)

The strategy simulations draw mock noise and PSF-match bands, which needs the noise of single pixels and its
correlations (Noise: K, kappa and the pixel correlation C). `DetectionImage.pixel_noise` measures ρ_b(d), the autocorrelation of sci_b / rms_b on the blank sky of G
at lags up to 6 px (`noise.pixel_autocorrelation`), and κ_b for the band's kernel (`noise.correlation_factor`), with A_K
the autocorrelation of K_b:

    κ_b² = Σ_d A_K(d) ρ_b(d) / A_K(0)

The pixel factors are the region factors over κ_b, so that white noise of the pixel rms colored with ρ_b
(`noise.coloring_kernel`) has the measured noise at the kernel scale. On white noise κ is 1 within 3% (test). Faint
undetected sources: 1500 flat sources below 1 σ per band in 400 × 400 px change the noise factors by less than 5% (test
`test_exact_filter_noise_with_faint_galaxies`).

### Kernels

Two kernel sets, both with unit sum:

- `gaussian_kernels(n, 4.0)`: one Gaussian of FWHM 4 px for every band (the default from 2026-12-13; until then
  3.5 px, the MINERVA release filter).
- `source_kernels(psfs, re_pix)`: the PSF of each band convolved with an exponential source of half-light radius
  re_pix (1.75 px = 0.07" at 0.04"/px; rendered with the pixel integration of the injections). aperpy adapter:
  `--kernels psf --re-arcsec 0.07`.

`effective_fwhm(K)` gives the Gaussian closest to a kernel: the one with the largest overlap Σ K g / (‖K‖ ‖g‖), which
is the fraction of the S/N a source of profile K keeps in white noise when g is the filter. MINERVA-UDS PSFs
(0.04"/px), source r_e = 0.07":

| Band | PSF: closest Gaussian FWHM (px) | PSF × source: closest Gaussian FWHM (px) | overlap, closest Gaussian | overlap, 4 px Gaussian (default) | overlap, 3.5 px Gaussian |
|---|---|---|---|---|---|
| F435W | 2.90 | 4.89 (0.196") | 0.993 | 0.976 | 0.948 |
| F606W | 2.80 | 4.91 (0.196") | 0.991 | 0.974 | 0.946 |
| F814W | 2.92 | 5.16 (0.206") | 0.992 | 0.967 | 0.934 |
| F090W | 1.34 | 3.93 (0.157") | 0.987 | 0.987 | 0.982 |
| F115W | 1.35 | 3.93 (0.157") | 0.988 | 0.988 | 0.983 |
| F150W | 1.52 | 4.09 (0.164") | 0.990 | 0.989 | 0.981 |
| F200W | 1.79 | 4.29 (0.172") | 0.991 | 0.990 | 0.976 |
| F277W | 3.03 | 5.14 (0.206") | 0.994 | 0.969 | 0.937 |
| F356W | 3.48 | 5.48 (0.219") | 0.994 | 0.955 | 0.918 |
| F410M | 3.72 | 5.62 (0.225") | 0.993 | 0.949 | 0.909 |
| F444W | 3.96 | 5.79 (0.231") | 0.993 | 0.940 | 0.897 |
| F480M | 4.27 | 5.96 (0.239") | 0.994 | 0.930 | 0.884 |

The closest Gaussian of the source kernel is 3.9–4.4 px in NIRCam SW, 5.0–6.0 px in LW and 4.9–5.4 px in HST. The
4 px Gaussian keeps 99% of the S/N of this source in SW (as much as the closest Gaussian), 95–98% in F250M–F360M and
HST, and 93–95% in F410M–F480M. The 3.5 px Gaussian keeps 98%, 92–95% and 88–91%.

Kernel width on data: the 512 px UDS cutout (10 bands), union over the bank, 40 positions, exponential sources of
r_e = 0.07", false detections from the negated data. m50 (AB, F444W) at a fixed number of false detections:

| Gaussian FWHM (px) | flat f_ν, 2 false | flat f_ν, 9 false | F410M line, 2 false | F410M line, 9 false | data detections, 2 / 9 false |
|---|---|---|---|---|---|
| 3.0 | 29.27 | 29.43 | 28.61 | 28.72 | 143 / 184 |
| 3.5 | 29.35 | 29.47 | 28.66 | 28.80 | 138 / 181 |
| 4.0 (default) | 29.38 | 29.49 | 28.67 | 28.86 | 135 / 163 |
| 4.5 | 29.37 | 29.48 | 28.70 | 28.83 | 131 / 145 |
| 5.0 | 29.41 | 29.44 | 28.77 | 28.83 | 133 / 140 |

With 40 positions and this few false detections, m50 differences below about 0.1 mag are not significant: between
3.5 and 5 px the completeness for this source is flat within the noise, and 3 px is shallower by 0.01–0.16 mag. The
number of detections in the data falls with the kernel width (2% from 3.5 to 4 px at 2 false detections, 10% at 9).

### Combination over the bank

One term per template and one statistic per pixel:

    union      term_k = S_k                         statistic = max_k term_k
    weighted   term_k = ln w_k + S_k |S_k| / 2      statistic = max_k term_k
    bayes      term_k = ln w_k + ln BF_k            statistic = ln Σ_k exp(term_k)

w_k are the prior weights of the templates (`Template.prior`, normalized to sum 1; "The template prior" below). The union is the maximum over the
bank, the same set of detections as the stack filter's S_max.

**Flag bits.** Bit k of the flag map is set where S_k ≥ t_union, the union's threshold on the S/N at the catalog
threshold on G (`DetectionImage.thresh_flag`), whichever combination makes the detection image. A selection on a bit
then means the same in every run, and the bits do not depend on the prior. A weighted or Bayesian detection can
carry no bit: a common template passes those combinations below t_union. In the weighted union, template k alone reaches a
threshold T on the statistic at

    S_k = √(2 (T − ln w_k))

so a rare template needs a higher S/N: for T = 12.5 + ln w_max, a template ten times rarer than the most common one
needs 5.44 σ where the common one needs 5. BF_k is the Bayes factor of a source with SED k against noise, marginalized
over its flux with the exponential prior p(F) = exp(−F / F0_k) / F0_k (Lang & Hogg Eq. 38, written in the S/N of the
template):

    ln BF_k = ln β_k + ln Φ(S_k − β_k) − ln φ(S_k − β_k)
    β_k     = σ_F,k / F0_k

σ_F,k = √V_k / B_k is the flux error of template k at the pixel (1 / √B_k for independent bands; V_k below). F0_k is `flux_snr` (default 1) times the median of
σ_F,k over the image: the prior expects every template at the same S/N at the median depth, whatever the normalization
of its weights. A fixed F0 in physical units would depend on that normalization (Lang & Hogg Fig. 4).

### The template prior

The union needs no weights. The weighted union and the Bayesian mixture need w_k, the prior weight of each
template. `with_priors(bank)` sets the measured prior of `data/bank_prior.json`
(`scripts/make_bank_prior.py`): w_k is the share of real sources near the detection limit that template k describes
best, the sources it detects best.

**How it is measured.** For every source of the MINERVA UDS (n3.0_m3.1_v1.2.1) and EGS (n2.0_m2.1_v1.3.1) release
catalogs with `use_phot = 1` and data in every band of the field's medium-band area (UDS 19 bands, EGS 24), the S/N of
each template follows from the catalog fluxes f_b and errors e_b:

    S_k = Σ_b t_kb f_b / e_b² / √(Σ_b t_kb² / e_b²)

The source goes to the template with the largest S_k (S_max). Noise moves faint sources to other templates, so the
observed shares are corrected with a confusion matrix simulated with the sources' own error vectors (a flat source at
S_max 7 to 10 stays flat in 95-97% of the cases). The adopted prior is the corrected share at S_max 7 to 10, pooled
over the two fields (39,585 sources):

| template | prior | S/N it needs where flat needs 5 | median z_phot of its sources (UDS / EGS) |
|---|---|---|---|
| flat f_ν | 63.7% | 5.00 | 2.1 / 2.1 |
| F115W dropout (z = 9.5) | 16.3% | 5.27 | 2.4 / 2.5 |
| F090W dropout (z = 7.2) | 5.45% | 5.47 | 5.3 / 5.2 |
| quiescent, z = 3 | 4.93% | 5.49 | 4.2 / 4.1 |
| F150W dropout (z = 12.7) | 3.90% | 5.53 | 3.4 / 3.4 |
| F200W dropout (z = 17.3) | 1.38% | 5.72 | 4.9 / 5.2 |
| little red dot, z = 6 | 0.23% | 6.02 | 6.1 / 6.0 |
| F277W dropout (z = 24.7) | 0.19% | 6.05 | 6.7 / 6.8 |
| one line (20 templates) | 3.85% in total, 0.03-0.60% each | 6.08 at the median weight (0.16%) | |

The third column is the weighted union's threshold, √(25 + 2 ln(w_flat / w_k)).

**What the photometric redshifts show.** They do not enter the weights; they describe what each template catches. A
dropout template is "no flux blueward of a band, flat redward of it", and a Balmer break has that shape too: the
sources of the F115W-dropout template have a median z_phot of 2.4, and only 15% (UDS) to 20% (EGS) have a z_phot that
puts the Lyman break in or beyond F115W (z ≥ 7.3). For the F090W dropout that fraction is 41-43% (z ≥ 5.5), for F150W
12-17% (z ≥ 9.9), for F200W 26-32% (z ≥ 13.4; photometric redshifts of faint sources, not vetted). At S_max 20 to 50
the F115W-dropout sources are at z_phot 1.9-2.2 and 2-3% are Lyman breaks.

**What it means.** The prior follows abundance. Templates of rare sources (little red dots, single lines, the F277W
dropout) need about 6σ where the union asks 5σ of every template, about 0.2 mag less deep for them, in return for a
slightly lower threshold on the common ones. Whether that trade is wanted depends on the science: a search for rare
sources is better served by the union.

**Limits.** The catalogs were detected on the chi-mean, which is less complete for single-line sources near its limit.
The confusion matrix assumes the sources have exactly the template SEDs. Line templates of bands outside both fields
get the median line weight.

![Prior weight of each template](img/bank_prior.png)

### Significance G

`null="mc"`: G = Φ⁻¹(F_0(statistic)), with F_0 the distribution of the statistic on Gaussian noise, pooled over the
pixels of the image. At up to 4000 pixels of a fixed grid, noise draws of the band maps give the body of F_0 (500
draws per pixel). Above a survival of 10⁻³, the union bound Σ_k P(term_k > statistic), scaled to the Monte Carlo at
that point, gives the tail. Against the exact distribution of the maximum of two correlated templates (ρ = 0.6) G is
within 0.006 σ from 2 to 6 σ. On noise of the mock patch, P(G > 3) is 0.132%, 0.137% and 0.138% for union, weighted
and Bayes (unit normal: 0.135%), P(G > 4) 0.0031%, 0.0035% and 0.0030% (0.0032%). G is a monotonic function of the
statistic, so the catalog at a threshold does not depend on it; SEP's deblending and the meaning of a threshold in σ do.
`null="keff"` keeps G = Φ⁻¹(Φ(S_max)^K_eff) (union only).

### Band correlations

Bands that share a detector and pointing correlate on blank sky (6-24% on the UDS section for in-channel bands whose
exposures are aligned; studies/detection/sim/noise_diag). With `corr=R`, the correlation matrix of the smoothed band
noise (`band_correlation`, measured outside a grown segmentation map), the template variance becomes

    V_k = Σ_bc t_kb t_kc R_bc √(W_b W_c)
    S_k = A_k / √V_k

The combination weights stay those of independent bands. On a mock with band correlations of 5-20%, P(G > 3) is
0.218% with `corr=None` and 0.138% with the measured R (unit normal: 0.135%). The correlations are off by default
until their cause and stability on the mosaics are settled.

### Chi-mean on its exact null

`ChiMeanImage.build(..., scale="exact")` maps χ² = Σ_b max(z_b, 0)² to G through its exact distribution on
independent unit-normal bands (Lang & Hogg Eq. 41): a binomial mixture of χ² distributions with k = 1..n degrees of
freedom and weights C(n, k) / 2ⁿ, plus an atom of weight 2⁻ⁿ at zero (all bands negative). P(C > 3) on noise is
0.134-0.135% for n = 1, 4 and 19 (unit normal: 0.135%).

### Deblending, local contrast and p_astro

`SegmentConfig(backend="saddle")` replaces SEP's deblending with the saddle test of legacypipe: peaks are taken
brightest first, and a peak is a new source only if the image drops by at least max(saddle_min, saddle_fraction ×
peak) (2 σ, 10%) between it and every source found before. Pixels above the threshold go to the peaks by a watershed.
`detection_columns(..., annulus=(10, 20))` adds `det_contrast`: the peak of G minus the 16th percentile of G in a
10-20 px annulus, legacypipe's guard against detections on the wings of bright sources. `pastro` turns the purity
table into p_astro(det_snr) = 1 − N_negated / N_data, the empirical counterpart of Lang & Hogg Eq. 15 with the negated
data as the null hypothesis.

### Mock patch: completeness and flux at equal false detections

Six bands with Gaussian PSFs of FWHM 2.0-5.6 px, Gaussian point sources at a quadrature S/N of 5, every method at 2
false detections per 512² px image of noise (`studies/detection/lang/validate_patch.py`; results in
`detection_strategies/v01/lang_validation/v01`). Completeness (%):

| SED (f_ν ∝ λ^slope) | −4 | −2 | 0 | +2 | +4 | +6 | line in band 4 | line in band 2 |
|---|---|---|---|---|---|---|---|---|
| union, PSF kernels | 40 | 50 | 65 | 81 | 71 | 55 | 80 | 2 |
| weighted, PSF kernels | 42 | 53 | 73 | 86 | 75 | 60 | 71 | 3 |
| Bayes, PSF kernels | 39 | 53 | 74 | 84 | 73 | 57 | 63 | 3 |
| union, one Gaussian (FWHM 3.5 px) | 32 | 44 | 55 | 72 | 71 | 57 | 77 | 2 |
| stack filter, PSF-matched to the broadest PSF | 8 | 15 | 33 | 69 | 62 | 44 | 72 | 0 |
| positive chi-mean, exact null | 29 | 35 | 50 | 63 | 62 | 59 | 61 | 34 |

Bank: flat, red (slope +2), blue (−2) and a line in band 4, with prior weights 0.45, 0.30, 0.20 and 0.05. The priors
gain 4-9 percentage points (pp) on the SEDs they favor and lose 9 pp (weighted) and 17 pp (Bayes) on the line in band
4. A line in band 2 has no template: only the chi-mean finds it. PSF matching to the broadest PSF costs point sources
up to 32 pp in the sharp bands; one Gaussian for every band costs 5-10 pp on blue point sources (less for galaxies,
whose profiles are broader than the sharp PSFs).

Every selection raises the mean measured flux of the detected sources near the threshold. At a quadrature S/N of 5,
the mean flux of the true SED at the true position (unbiased before selection) over the true flux is 1.05-1.14 for
the union with PSF kernels. On the SEDs the prior favors (slopes −1 to +3) the weighted union and Bayes give 1.04-1.06
against 1.05-1.08 for the union; on the line in band 4, which the prior disfavors, Bayes gives 1.09 against 1.05. The
prior moves completeness and flux boost from the SEDs it disfavors to those it favors: injections with the right mix
of SEDs measure both.

![Completeness and flux boost on the mock patch](img/lang_completeness_bias.png)

## Detection-strategy test

`onecat.strategy` compares detection images of one section: the exact filter (union, weighted, Bayes; Gaussian or
PSF × source kernels) on the native bands, and the stack filter and the chi-mean on PSF-matched bands
(`onecat.psfmatch`). The matched bands get the rms

    rms_m,b = rms_b × ‖K ∗ k_b ∗ c_b‖ / ‖K‖

with K the detection kernel, k_b the matching kernel of band b and c_b the coloring kernel of its pixel
autocorrelation (`noise.coloring_kernel`), so that the stack filter has unit noise on them. Each image gets two
thresholds on its peak values: p_astro = 0.8 from its own false detections, and the threshold with the false count
of the reference image (exact filter, union, Gaussian) at its p_astro threshold. The false detections come from the
negated data; for an image that does not change sign (the sign-blind chi-mean) from noise with the rms and pixel
correlations of the data (`noise.colored_noise`). Settings, steps and outputs: `examples/detection_strategies`.

## Completeness

Sources (Sérsic, default exponential with r_e = 0.07", convolved with the one PSF, scaled per band by an SED) are added
at empty positions; G is rebuilt in a window around each with the data's noise factors, σ_k, K_eff and threshold.
Every S_k is linear, so this is exact away from the window edge. A detection within 2.5 px recovers the source.

### Population mix

The SED of an injected source can be drawn from a fixed population mix (`PopulationMix`), a table that is the same
for every field. A class is a redshift bin (edges 0, 1, 2, 3, 4.5, 6, 8, 20 in the EAZY z_phot) and, below z = 4.5, a
rest-frame color: blue (U − V < 0.3), mid (0.3 to 0.8) or red (> 0.8), AB, from the EAZY rest-frame fluxes. This
gives 15 classes. Sources are those with a total F444W flux of S/N ≥ 10 and z_phot > 0; stars are not removed.

- **Shares.** The fraction of the sources in each class, in bins of 1 mag from 22 to 29 in total F444W (AB), from
  the DJA catalogs of GOODS-S (v7.2) and GOODS-N (v7.3) together (46,414 sources in the bins). `fractions(mag)`
  interpolates linearly between the bin centers. Brighter than 22.5 and fainter than 28.5 AB it returns the shares of
  the first and last bin: every share fainter than 28.5 AB is an extrapolation.
- **SEDs.** For each class, the median of the rest-frame best-fit spectra (EAZY coefficients times templates, each
  normalized over 5100-5800 Å) of up to 1000 members in the DJA PRIMER-UDS-south catalog (v7.2), placed at the median
  redshift of the class, with the IGM of Inoue et al. (2014), averaged over each band (EAZY filter curves) and divided
  by the F444W value. The z = 8-20 class rests on 66 spectra, the others on 251 to 1000.

![Shares against magnitude and the class SEDs](img/population_mix.png)

Size of the known approximations, in percentage points (pp) of a class share:

| Approximation | Largest change of a class share |
|---|---|
| GOODS-S against GOODS-N (field-to-field difference) | 5.3 pp |
| A 1-5 µm stack magnitude used in place of F444W (class offsets −0.24 to +0.83 mag), 25 to 28.5 AB | 1.3 pp |
| The same, 23 to 25 AB | 4.9 pp |

Sources whose flux sits in one or a few bands (single emission lines, little red dots, z > 15) are not in the mix
at their true, sub-percent shares; their completeness is measured with their own injected sets (the template bank).
