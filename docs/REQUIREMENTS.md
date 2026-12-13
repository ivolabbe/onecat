# onecat: requirements

Status: draft 1 (2026-12-10). Owner: Ivo Labbé. This document fixes what onecat must do and how it is validated;
`DESIGN.md` says how.

## 1. Purpose

onecat builds **one detection catalog** from multi-band imaging: one detection image, one segmentation map, one
catalog. Its detection images are optimal for sources of known SED shape, and for unknown SEDs it takes the maximum
over a bank of SED templates (max-matched). Each source records which templates detect it, so a sample selected on
one template after the fact can be simulated exactly. The catalog's purity is measured on the data, and its
completeness by injections through the same code.

Scope, in phases:

1. **Detection (this phase).** Detection images, thresholds and purity, the repeated SEP call for simulations,
   the detection columns, and injection tests of completeness and purity. Segmentation and deblending (SEP),
   photometry, total fluxes, photometric redshifts and the release catalog stay in aperpy and ABC-Kron, which use
   onecat's detection image through a thin adapter.
2. **Later.** onecat grows into a full replacement of aperpy (photometry, total fluxes via ABC-Kron, flags,
   release catalogs). Not part of this phase, but the detection API is designed so that later phases build on it
   without changing it.

## 2. Users and integration

- Survey teams (MINERVA first) and individual users with their own mosaics: onecat takes images the user supplies
  (arrays or FITS paths), with no pipeline-specific layout.
- **SEP**: segments and deblends the detection image, in aperpy as now. onecat builds the image and repeats SEP's
  call (no filter, same settings) only for its simulations and the purity test.
- **aperpy**: using onecat next to aperpy must be trivial (section 2.1). aperpy keeps photometry and catalog
  assembly.
- **ABC-Kron**: onecat writes the total-magnitude image (the flux stack of every band redward of 1 µm) and its
  error, as ABC-Kron's Kron and detection images; ABC-Kron runs unchanged.
- **Reusable primitives**: the injection code is self-contained (no imports from detection internals besides a
  plug-in detect function) so it can later merge with ABC-Kron's injection into a shared package; PSFs by position
  will come from the PSF region map (being split from mophongo).

### 2.1 Drop-in for aperpy's detection step

aperpy already detects in a separate step: `build_detection.py` writes the detection image, `source_extract.py`
runs SEP on it, writes the segmentation map and the detection catalog, and then does the photometry. onecat
replaces the first two parts and nothing else.

- A1. `onecat aperpy <aperpy config.py> <detection group>` reads the bands, image paths and DETECTION_PARAMS from
  the existing aperpy config (read-only) and writes the detection image G (with its threshold in the header), the
  template map and the flag map at the path aperpy uses for that group's detection image.
- A2. aperpy needs one switch of a few lines in `source_extract.py`: for `method = 'onecat'` its SEP call runs
  without a filter at the header threshold, and the detection columns (F9) come from `onecat.detection_columns`
  on its segmentation map; everything else runs unchanged.
- A3. The aperpy catalog equals the catalog of the same SEP call made by onecat on the same image (V12).

## 3. Inputs and assumptions

- I1. N bands on one pixel grid (same WCS and shape), each a science image and a weight (inverse variance) or rms
  image. NaN or zero weight marks missing data.
- I2. **One PSF.** All detection and total-flux bands are PSF-matched to one band (F444W for MINERVA). onecat does
  not PSF-match; it takes matched images. (The release chi-mean and LW stack on native bands exist only as baselines
  for comparison.)
- I3. Band identities (filter names) for the template bank; band edges from a built-in table (HST/ACS, WFC3, JWST
  NIRCam, NIRISS), extendable by the user.
- I4. Images up to full mosaics: 25 bands of 20 000 × 20 000 px, float32.

## 4. Functional requirements: detection

- F1. **Noise model.** Per-band rms from the weights, rescaled per weight region to the measured pixel noise
  (multi-Otsu weight regions, Gaussian fit to the negative half of the noise-normalized histogram), as aperpy's
  `scaled_chi_mean`. Option to pass an rms image directly.
- F2. **SED-matched stack.** For template weights t_b (relative flux per band):
  D = Σ_b t_b sci_b / rms_b² / sqrt(Σ_b t_b² / rms_b²), the S/N image of a source with that SED; and the flux stack
  F = Σ_b t_b sci_b / rms_b² / Σ_b t_b² / rms_b² (the total-magnitude image of that SED, in the flux units of a
  band with t_b = 1).
- F3. **Smoothing.** One Gaussian kernel for every template (default FWHM 4 px from 2026-12-13; the MINERVA release filters with 3.5 px),
  applied to each D_k before anything else; each smoothed stack is divided by its measured smoothed noise σ_k:
  S_k = (kernel * D_k) / σ_k. The segmentation backend then runs without a further filter. No per-template kernels.
- F4. **Template bank.** The default minimum set, for any bands (user, 2026-12-10): one emission line in one band
  (a line at the band center, present in every band whose bandpass contains that wavelength, with flux density
  ∝ 1/bandwidth, so MB/BB overlaps count; deduplicated); flat f_ν; a quiescent galaxy at z = 3; a typical
  star-forming galaxy at z = 7; a little red dot at z = 6. The shapes are band averages of real SEDs through the
  EAZY filter curves, with their sources recorded. A shape without a value for one of the bands is skipped with
  a warning. Users can pass their own templates. Line templates only for non-HST bands, and templates whose main band covers less than 10% of the footprint are
  dropped (user, 2026-12-11: HST single-band lines are not of interest; keep the UDS medium bands F335M and F480M,
  16% of the field). MINERVA-UDS: 17 lines + 4 SEDs.
- F5. **Max-matched image.** S_max = max_k S_k and the index of the winning template; mapped to a unit-normal
  significance G = Φ⁻¹(Φ(S_max)^K_eff), with K_eff (the effective number of independent templates) measured from the
  maximum of the negated S_k. Numerically stable to S/N of several hundred.
- F6. **Threshold.** The segmentation threshold is given in units of the smoothed noise of the detection image (σ).
  A helper converts a release-style threshold (SEP `thresh` on a filtered native image) to σ. The single-template
  threshold that corresponds to a catalog threshold t is t_flag = Φ⁻¹(Φ(t)^(1/K_eff)).
- F7. **Flag segmentation map.** Bit k set where S_k ≥ t_flag (int32 for up to 32 templates, int64 up to 64).
  Since S_k ≤ S_max, every flagged pixel is above the catalog threshold.
- F8. **Segmentation** is SEP's, in the catalog pipeline (aperpy): on G without a filter, at the threshold in σ,
  with the MINERVA v1.4 settings (minarea 3, deblend_nthresh 64, deblend_cont 1e-5, clean False, clean_param 1.0).
  onecat repeats the same call for simulations and purity.
- F9. **Detection columns**, computed from the catalog's segmentation map and onecat's images (pure functions that
  aperpy calls after its SEP run):
  - `det_template`: the winning template at the source position;
  - `det_flag`: bit k set if at least minarea pixels of the segment carry bit k of the flag map;
  - `det_snr`: the matched-filter S/N of the best template at the source peak (S_max at the peak);
  - `use_det`: `det_snr ≥ use_snr` (default 5).
- F10. **Single-template image and selection test.** For a sample selected on template X: the image S_X and a
  function that reproduces the backend's test (peak within a radius at or above t_flag, connected region of at
  least minarea pixels) at given positions, for simulations of that sample.
- F11. **Baselines** for comparison: the release chi-mean (aperpy formula, with its noise rescaling) and the
  noise-equalized LW stack.
- F12. **Large images.** Full mosaics in strips of rows read from memory-mapped files, each strip with a margin of
  the kernel half-width so the smoothing is exact; σ_k and K_eff measured on a fixed global pixel grid, so the
  result does not depend on the strip size; float32 throughout.
- F13. **Outputs.** FITS images: G, the winning-template index, the flag map, optionally each S_k, the flux stacks
  requested as total-magnitude images, and the segmentation map; headers carry K_EFF, NTEMPL, the thresholds
  (σ units and single-template), the kernel, every template name with its σ_k, and the noise factors. The catalog
  as FITS with the run settings in its header.

## 5. Functional requirements: purity and thresholds

- P1. **Negated detection.** The same detection run on the negated bands, with the noise factors, σ_k, K_eff and
  thresholds of the data run (only the sign of the science images changes).
- P2. **Purity table.** In bins of det_snr: detections in the data and in the negated data, their ratio (the false
  fraction), and the false density per arcmin².
- P3. **Threshold from purity.** The catalog threshold t chosen so that the false fraction among detections with
  t ≤ det_snr < 2t (the faintest factor of two) is at most a target (default 10%); the threshold is then verified
  by rerunning the detection at that value.
- P4. **Use flag.** `use_det` from det_snr (default 5); samples are defined by cuts on measured quantities. The
  purity of a sample comes from the negated catalog through the same cuts.
- P5. **Equal-purity calibration for method comparisons.** The threshold of any detection image at which white
  noise of the measured pixel rms, processed like the data, gives a target number of detections. White noise is
  set to zero where a band's rms exceeds 5 times its median (weight-map edges, whose draws PSF matching would
  spread into false peaks).
- P6. The chi-mean is sign-blind; its purity cannot be measured on negated data, and onecat says so rather than
  reporting a number.

## 6. Planned improvements to detection

Part of onecat, after the first working version (phase 1b); each one adopted only if the injection tests show a
clear gain over the SEP result.

- D1. **Deblending better than multi-threshold and watershed** (with the segmentation moving into onecat in a
  later phase). SEP splits a segment by a tree of thresholds and
  photutils adds a watershed; both cut along the saddle between peaks and hand each pixel to one source. Candidates
  to evaluate: deblending on the multi-template information (neighbors whose winning templates or det_flag bits
  differ), and model-based splitting of overlapping light. Validated by injected pairs (J7).
- D2. Further improvements found by the injection and purity tests are added here, with the test that motivates
  them.

## 7. Functional requirements: injection tests

- J1. **Sources.** Sérsic profiles (default exponential, r_e = 0.07″, the size of F444W ~ 30 AB galaxies; r_e = 0 a
  point source), convolved with the one PSF, scaled per band by an SED (fluxes per band or a template), added to the
  bands. Renderer compatible with ABC-Kron's `render_source` (unit total, pixel-integrated), so the two can merge.
- J2. **Positions.** Random positions on valid data, empty (no detection within a radius at the release threshold),
  seeded and reproducible; window size large enough that smoothing edge effects vanish.
- J3. **Recovery.** Detection rerun in a window around each injection (exact, since every S_k is linear); matched if
  a detection lies within 2.5 px; also blended (absorbed by a neighbor) and the template bits of the match.
- J4. **Completeness.** Fraction recovered against magnitude, logistic fit (m50, width), per detection image and per
  selection (full catalog, one template bit, use flag).
- J5. **Purity simulation.** The negated-data purity table (P2) on the same section, reported with the completeness.
- J6. Plug-in interface: the injection runner takes a detect function (images → catalog) and a match function, so
  ABC-Kron's detection and photometry can be plugged in later.
- J7. **Blended pairs** for deblending: two sources at a grid of separations (0.5–3 times the kernel FWHM) and flux
  ratios (1–10), on blank noise and next to real sources; recorded: both recovered, merged into one, or split
  into spurious pieces, and the position error of each.
- C1. **Chi-mean, smoothed first.** The benchmark next to max-matched: every band's S/N image smoothed with the
  one kernel and scaled to unit noise after the smoothing, negatives set to zero (optional), squared, summed and
  standardized for the number of bands with data (`ChiMeanImage`). Its noise scale per band, kernel and
  threshold are stored with the image, so that it can be rebuilt on a window of the bands with an injected
  source (it is not linear: a source cannot be added to the image itself) and on the negated bands.
- J8. **Population mix.** A fixed table of SED classes (redshift bin, rest-frame color) with their share of the
  sources per F444W AB magnitude bin and each class's SED as band values, to draw the SED of an injected source
  from its magnitude without a photometric-redshift catalog of the field (`PopulationMix`). Rare classes
  (single lines, little red dots, z > 15) are not in the mix: they are injected as their own labeled sets.

## 8. Validation (tests and reports)

Unit and mock tests (pytest, fast, no survey data):

- V1. Noise factors recover a known pixel noise per weight region (within 2%).
- V2. On pure noise, G is unit-normal where the threshold acts: median within 0.05 of 0, standard deviation within
  0.1 of 1 (K_eff is calibrated at the median), pixel fraction above 3σ within 0.0005-0.003 (normal: 0.00135); K_eff
  lies between 1 and the number of templates.
- V3. Strips give the same images as one block (exact).
- V4. Flag bits: every flagged source is in the catalog; `det_flag` agrees with the single-template test (F10) for
  ≥ 98% of sources; the single-template test reproduces the backend on its own image (≥ 97%).
- V5. Template choice: a line source picks its line template, an LRD-like source the LRD template, with S/N at
  least 1.1 times the next best.
- V7. Purity: on symmetric noise the negated false fraction is consistent with 1 (data and negated counts within
  Poisson); with injected sources it falls with det_snr.
- V7a. Deblending: on blended pairs (J7), the fraction resolved as two sources against separation and flux ratio,
  for each deblender; a new deblender must resolve more pairs without more spurious splits of single sources.
- V8. Completeness against theory: for a known profile in white noise, the m50 of a matched-filter image agrees with
  the prediction from its noise and threshold to within 0.05 mag.

- V12. aperpy drop-in (A3): on a mock field, aperpy's detection catalog on onecat's image equals onecat's own SEP
  call (positions, labels, detection columns).

Data validation (slow tests and a report, OzStar or a local section):

- V9. Reproduce the MINERVA-UDS injection test (`maxmatched_test` v11: 4096² section, 220 positions, four SEDs,
  four detection images): m50 within 0.02 mag of the reference run.
- V10. Run on a full UDS mosaic in strips within 64 GB of memory; record run time.
- V11. A validation report (docs/validation.md with figures): completeness curves, purity tables, the
  equal-purity comparison with the chi-mean, and the single-template selection check.

## 9. Non-functional requirements

- N1. Simple and modular: small modules with pure functions on arrays; file handling in a thin I/O layer; no global
  state; configs as dataclasses; every default documented in one place.
- N1a. **No copy of aperpy.** onecat reimplements only the algorithms it needs (for example the noise-region
  rescaling), cleanly and with tests that reproduce aperpy's numbers; it does not copy aperpy's code or structure (a
  config module of globals, scripts that run on import, path conventions). The aperpy adapter lives on the aperpy
  side and only calls onecat's public API.
- N2. Python ≥ 3.11; dependencies numpy, scipy, astropy, scikit-image, sep (1.4.1, as aperpy).
- N3. Type hints, Google-style docstrings, `logging` (no print), explicit errors (nothing fails silently),
  astropy units for physical quantities at the API boundary.
- N4. Deterministic: seeded random numbers; same inputs give the same outputs.
- N5. No absolute paths in the package; test data generated in the tests.
- N6. Documentation: README (what it does, install, a quick start), `docs/method.md` (the equations), the API in
  docstrings, `docs/aperpy.md` (the adapter), `docs/validation.md`; a CHANGELOG.
- N7. Tests with pytest; slow and data tests marked; ruff clean.

## 10. Defaults (MINERVA v1.4)

| Setting | Default | Source |
|---|---|---|
| Kernel | Gaussian, FWHM 4 px | closest Gaussian of a NIRCam SW PSF × exponential source of r_e = 0.07" (MINERVA release: 3.5 px) |
| minarea | 3 px | MINERVA v1.4 (aperpy b1ee9dd) |
| deblend_nthresh / nlevels | 64 | MINERVA v1.4 |
| deblend_cont / contrast | 1e-5 | MINERVA v1.4 |
| clean | False (clean_param 1.0) | MINERVA v1.4 |
| Threshold | the release equivalent (SEP thresh 1.2 on a native band filtered with the kernel), in σ | MINERVA release |
| Purity target | false fraction ≤ 10% in t ≤ det_snr < 2t | user, 2026-12-10 |
| use_snr | 5 | user, 2026-12-10 |
| White-noise clip | rms > 5 × band median → 0 | v10 diagnostic |
| Injected sources | exponential, r_e = 0.07″ | user, 2026-12-10 |
| Match radius | 2.5 px | injection tests v01–v11 |

## 11. Out of scope for this phase

Photometry (apertures, Kron), total fluxes (ABC-Kron), PSF construction and matching kernels, background
subtraction, star and artifact masks, photometric redshifts, release catalog assembly. These stay in aperpy,
ABC-Kron and mophongo until later phases.

## 12. Open questions

- License (MIT proposed) and hosting (private GitHub repo `ivolabbe/onecat` until the first release).
- Whether the baselines (F11) stay in onecat or move to a comparison script once the decision on the MINERVA
  detection image is made.
