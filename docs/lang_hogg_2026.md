# Notes: Lang & Hogg (2026), "Principled Point-source Detection in Collections of Astronomical Images"

AJ 171, 231 (2026), doi:10.3847/1538-3881/ae4505. Read 2026-12-13 for onecat (`~/data/minerva/kron_injections/
Lang_2026_AJ_171_231.pdf`). What the paper says, what onecat took from it, and what is still open. The implementation
is described in `method.md` ("Exact filter"); the mock check in `studies/detection/lang/README.md`; the UDS run in
`studies/detection/runs/README_v22.md`.

## Assumptions of the paper

Isolated point sources; zero-mean Gaussian noise of known variance, independent between pixels and images; known PSF;
perfect calibration, astrometry and background; no artifacts (cosmic rays, bad pixels, stray light). Detection is a
first step that produces candidates; properties are measured afterwards from the individual images.

## Key results

1. **Detection map.** Correlating an image with its PSF and dividing by ||psi||^2 gives the maximum-likelihood flux of a
   source centered on each pixel, D = (psi ⋆ I) / ||psi||^2, with error sigma / ||psi||; it saturates the Cramér-Rao
   bound. A Gaussian approximation of the PSF keeps about 97% of the S/N on DECam images.
2. **Combine detection maps, not images.** Filter each image with its own PSF, calibrate, resample, then add the maps
   with inverse-variance weights. A coadd followed by detection is a mismatched filter: with PSFs a factor 2 apart and
   equal depths the best coadd reaches about 95% of the combined S/N whatever its weight (their Fig. 1; onecat mock:
   0.948).
3. **SED-matched filter.** Scale each band's map to a canonical flux with the SED (F_j = D_j / s_j) and combine with
   inverse-variance weights: F = sum D_j s_j / sigma_j^2 / sum s_j^2 / sigma_j^2 (Eqs. 26-27). For a set of SEDs, take
   the union and raise the threshold slightly for the extra trials.
4. **Bayesian mixture.** Marginalize over a discrete SED prior (weights w_i) and an exponential flux prior
   p(F) = alpha exp(-alpha F); the likelihood ratio against noise has a closed form (Eq. 38). The flux prior is not
   scale-free: alpha changes the probabilities and the shape of the decision boundary (Figs. 4, 5).
5. **Chi-squared methods.** Szalay et al. (1999) chi^2 has no stated source model; its implicit model includes sources
   negative in every band. chi^2_+ (positive fluxes only) has the exact null of Eq. 41 and fewer false detections.
6. **Real data (3 DECam bands, equal false-positive rate):** chi^2 9446, chi^2_+ 10014, SED union 10093, SED Bayes
   10312 detections. The extra detections of the SED methods have typical galaxy colors; those of the chi-squared
   methods extreme colors.
7. **Galaxies:** a filter tuned to a 1" round Gaussian gains only a few percent over the PSF filter on typical DECam
   galaxies.

## What they say about the threshold

- "There is nothing special about 5 sigma": a threshold is a trade between false positives and false negatives.
- Frequentist (Neyman-Pearson): the threshold is set by the allowed false-positive rate alone, a property of the null
  hypothesis, independent of the source flux. Example: one false positive per 10^9 tests needs about 6 sigma.
- Bayesian decision theory: claim a detection if p(D|H1) / p(D|H0) > [p(H0) / p(H1)] x [(u(TN) - u(FP)) / (u(TP) -
  u(FN))]. The prior odds come from the source density (DESI DR9: about one source per 2000 pixels; prior odds of
  order 1000). Their example utilities (a false positive costs 1000 times a true positive) give a likelihood-ratio
  threshold of 10^6, about 5.3 sigma.
- p_astro (from gravitational-wave practice): claim a detection if p(H1 | data) > p_astro_hat; the same rule with the
  utilities folded into p_astro_hat. Their H0 leaves out artifacts, "exceedingly hard to model".
- Operationally both frameworks give a threshold on the detection map. Detection should produce candidates: use a
  slightly lower threshold and decide after fitting each source in the individual images (legacypipe keeps a source if
  its penalized chi^2 improvement exceeds 25, about 5 sigma; its default detection threshold is 6 sigma).
- A sky level 0.05 sigma per pixel too high can double the false positives at 5 sigma.

## onecat's purity criterion against theirs

onecat sets the threshold from the negated data: at most 10% of the detections in the faintest factor of two above the
threshold (det_snr from t to 2t, 0.75 mag) are matched by negated detections (`purity.threshold_for_purity`). In their
terms this is an empirical p_astro: relative to the density of real sources (their Bayesian prior odds) instead of a
fixed false-alarm rate per pixel, and with H0 measured on the real noise, its correlations and its sign-symmetric
artifacts. It is a bin average: on the UDS section (v22 test) false detections pile up just above the threshold, so
the marginal false fraction in the first 0.09 mag is about 3.5 times the bin average (2.0% in the factor of two, 6.8%
in the first 0.09 mag, p_astro 0.93 at the threshold, for the exact-filter union). A 10% bin average therefore means
about 30-40% false right at the threshold. Positive-only artifacts (halos and wings of bright sources, cosmic rays)
are not in the negated data, so the purity near bright sources is overestimated.

## Cross-reference with onecat (2026-12-13)

| paper | onecat before | onecat now |
|---|---|---|
| detection maps per image, own PSF | bands PSF-matched, S/N stack smoothed with one Gaussian | `filter="exact"`: per-band kernels (Gaussian or PSF x profile) |
| SED-matched filter, union | max-matched over a bank (same set of detections) | union in the exact filter; `null="mc"` for G |
| Bayesian mixture | none | `combine="bayes"`, flux prior per template in units of its median flux error |
| per-template thresholds (implicit in the prior) | equal threshold for all templates | `combine="weighted"`, `Template.prior` |
| chi^2_+ exact null | moments (zero mean, unit scatter) | `ChiMeanImage(scale="exact")` |
| independent images | not true: in-channel bands correlate 6-24% | `corr=` (off by default, under study) |
| saddle-point peaks (legacypipe) | SEP deblending | `SegmentConfig(backend="saddle")` |
| aperture guard (legacypipe cutonaper) | none | `det_contrast` (opt-in) |
| p_astro | faint false fraction | `purity.pastro` |

Mock patch (Gaussian noise, Gaussian point sources, 6 bands): G is unit normal for all combinations; the Bayes prior
gains 4-9 percentage points (pp) of completeness on the SEDs it favors and loses 17 pp on a template of 5% prior;
detection raises the mean flux of detected sources by 4-15% at S/N 5, more for SEDs the prior disfavors.

## Open

- Threshold criterion: bin average against marginal p_astro at the threshold; the purity of the final science sample
  (after photo-z cuts) is what matters, and it can allow a lower detection threshold (their "detect low, decide after
  fitting").
- v22 on UDS: union against Bayes at equal purity on the negated data; band correlations; source-profile kernels.
- Not done: a second, larger kernel; p_astro as a catalog column; the saddle backend and det_contrast in injection
  runs; minarea = 1.
