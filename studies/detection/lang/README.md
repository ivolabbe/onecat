# Per-band matched filters (Lang & Hogg 2026) on a mock patch

`validate_patch.py <out dir> [--quick]` (laptop, about 4 min with 6 threads; `--quick` about 1 min) checks
`onecat.matched` and the exact-filter `DetectionImage` before the v22 injections (`runs/README_v22.md`).

Mock: 6 bands of 512 x 512 px with Gaussian PSFs of FWHM 2.0, 2.2, 2.6, 4.0, 4.6 and 5.6 px; white Gaussian noise with
a depth step (right half 1.6 times shallower in bands 2, 4 and 6), a hole without data in band 1 and band 6 on 70% of
the columns; Gaussian point sources at sub-pixel positions. Bank: flat, red (f_nu ~ lambda^2), blue (lambda^-2) and a
line in band 4, prior weights 0.45, 0.30, 0.20 and 0.05.

| check | result |
|---|---|
| S_k on noise, every region (deep, shallow, step, hole edge, coverage edge) | scatter 1.00 +- 0.02 for the exact and the stack filter |
| G on noise, union / weighted / Bayes | P(G > 3) 0.132 / 0.137 / 0.138% (unit normal 0.135%) |
| G on band-correlated noise, correlations off / on | P(G > 3) 0.218 / 0.138% |
| coadd-then-detect over detection maps (PSF sigma 1.5 and 3 px, equal S/N) | at most 0.948 (analytic; measured within 1%) |
| point sources 0.25 and 0.35 px off the pixel center, PSF kernels | noise-free S 0.958 of a centered source (sub-pixel loss); mean S with noise 0.998 of noise-free |
| completeness at equal false detections | docs/method.md, "Mock patch" table and figure |

Outputs (`~/data/minerva/kron_injections/detection_strategies/v01/lang_validation/v01`): `validate_patch.json` (every
number), `fig1_coadd.png` (Lang & Hogg Fig. 1 reproduced), `completeness_bias.png` (completeness and mean flux over
true flux of the detected sources against the injected SED, by method), `run.log`.
