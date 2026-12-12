# v21: v20 with the rms x corr noise model (test done 2026-12-13; grid not run)

Decision (Ivo, 2026-12-12): future sims use rms x corr. v21 is v20 (README_v20.md: section, bands, classes, bank,
native against PSF-matched, equal purity) with `MM_NOISE_CORR=acf`:

    rms_m,b = c_b kappa_b rms_b

- rms_b: the pixel rms, the weight map times the empty-sky noise factors (what a release RMS map should be).
- c_b: the analytic noise drop of PSF matching for white pixels.
- kappa_b = ||K * k_b * n_b|| / ||K * k_b||: the correction for correlated pixels, from the pixel autocorrelation
  measured on empty sky within MM_ACF_R = 6 px (n_b: its coloring kernel; K: detection kernel; k_b: matching kernel).
  Closed form, no simulated noise. Native max-matched: rms_n,b = kappa_n,b rms_b, kappa_n,b = ||K * n_b|| / ||K||.

Basis (v18 section, `studies/detection/sim/noise_diag/README.md`): smoothed S/N scatter per band 1.00-1.06 on blank
sky (c_b g_b: 1.00-1.16; c_b only: 0.96-1.80); the autocorrelation within 6 px gives the noise of the detection
kernel and of 5 and 8 px apertures to 0.1%, and agrees with random apertures to 2%.

Deploy and run (OzStar; `sbatch` needs Ivo's approval):

    V=$B/v21; mkdir -p $V
    cp studies/detection/sim/{maxmatched_injection.py,mm_onecat.py} studies/detection/runs/{v19_seds.json,v19_bank.json,gen21.sh} $V/
    rsync -a src/onecat $V/onecat_src/     # the package of this branch: $V/onecat_src/onecat
    git rev-parse HEAD > $V/CODE_VERSION
    bash $V/gen21.sh test                  # flat_fnu, 5 positions; then: DEP=<test data job> bash $V/gen21.sh

Not validated at scale: the driver's rms x corr path has a synthetic unit test (tests/test_study_smoke.py) and the
closed form was measured on the v18 section by noise_gauss_diag.py, but no injection run has used it. Run the test
job first and check in its log that kappa_b is 1.4-2.1 on the data and about 1.0 in the mock.

## Test (jobs 22950444 data, 22950445 mock; 2026-12-12/13, both COMPLETED, 2.2 h each, MaxRSS 75 GiB)

Code: onecat wren f4a21db. Output: `$B/v21_test/acf`.

- kappa_b (PSF-matched): 1.44-1.60 in the HST and short-wavelength bands, 1.67-1.85 in the long-wavelength bands on the
  data; 0.997-1.003 in the mock (white noise). Native kappa_n,b: 1.39-1.79 on the data, 0.998-1.002 in the mock.
- The native max-matched image of the mock is valid now: its equal-purity threshold is G 4.630 (c_b g_b: 4.708; c_b
  only, broken: 3.432).

| run (flat f_nu test) | threshold, PSF-matched | detections | negated | threshold, native | detections | negated |
|---|---|---|---|---|---|---|
| v20 c_b only | 5.941 | 30,642 | 136 | 5.465 | 33,876 | 141 |
| v20 c_b g_b | 4.818 | 32,547 | 258 | 4.737 | 35,168 | 272 |
| v21 rms x corr | 4.747 | 33,308 | 333 | 4.630 | 36,090 | 355 |

All at 10 false detections per section in calibration noise (colored with each band's pixel correlations). With
rms x corr the threshold is lower, with 2.3% more detections and 29% more negated detections than c_b g_b: the
calibration noise has no between-band correlation, the negated data do (sim/noise_diag/README.md). Depth needs the grid.
