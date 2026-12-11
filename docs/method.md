# onecat: method

## Noise

Each band's rms is 1/√w from its weight map w, times a factor per weight region. The regions come from a multi-Otsu
split of the weights (3 by default). In each region, the factor is the width of a zero-mean Gaussian fitted to the
negative half of the histogram of the science pixels normalized by 1/√w. Sources are positive, so that half is noise.

## Matched stack of one template

A template is the relative flux t_b of an SED in each band b. With all bands on one PSF:

D = Σ_b t_b sci_b / rms_b² / √(Σ_b t_b² / rms_b²)

D is the S/N image of a source with that SED; it is the optimal linear combination of the bands for it. The flux
stack

F = Σ_b t_b sci_b / rms_b² / (Σ_b t_b² / rms_b²)

is its total-magnitude image.

## Smoothing and the maximum over templates

Each D_k is smoothed with one Gaussian (FWHM 3.5 px, the MINERVA release kernel) and divided by its measured smoothed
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
estimate the false detections. The threshold is set so that the false fraction among detections with
t ≤ det_snr < 2t (the faintest factor of two) is at most 10%. In words, f(t) is the fraction of catalog entries in the
faintest 0.75 mag above the limit that are expected to be spurious (2.5 log₁₀ 2 = 0.75 mag); a `use_det` flag marks det_snr ≥ 5.

## Chi-mean, smoothed first

`ChiMeanImage` is the chi-mean with the smoothing done before the bands are combined, the benchmark next to G. For
band b with science image sci_b and weight-map rms rms_b, and the Gaussian kernel K of the detection:

    y_b  = K * (sci_b / rms_b)
    z_b  = y_b / s_b
    chi2 = sum_b max(z_b, 0)^2
    C    = (sqrt(chi2) - mu_n) / sd_n

s_b is the noise of the smoothed S/N image y_b, measured once per band on the data: the width of a zero-mean
Gaussian fitted to the negative half of the histogram of y_b. The scaling to unit noise therefore follows the
smoothing: a unit-variance white-noise image smoothed with the 3.5 px kernel has a scatter of ||K|| = 0.19, and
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
