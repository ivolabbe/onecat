# v22: v21 plus the exact-filter detection maps (Lang & Hogg 2026)

Request (Ivo, 2026-12-13): implement the per-band matched filters of Lang & Hogg (2026, AJ 171, 231) in onecat, check
them on a mock patch, then run the new scheme with the union and with the Bayesian mixture. v22 is v21 (README_v21.md:
the v20 section, bands, classes and bank, native against PSF-matched, the rms x corr noise model) with `MM_LANG=1`,
which adds five detection images (`studies/detection/sim/lang_methods.py`), all on the native bands with the native
rms of v21 (rms_b times kappa_n,b):

| image | kernels | combination |
|---|---|---|
| `lang_union` | one Gaussian, FWHM 3.5 px, every band | union (maximum S/N over the bank) |
| `lang_weighted` | the same | union with a threshold per template from its prior weight |
| `lang_bayes` | the same | Bayesian mixture over the bank, exponential flux prior of one median flux error per template |
| `lang_union_prof` | the injected source profile in each band (PSF_b times the exponential of r_e = 0.07"), 25 x 25 px | union |
| `lang_union_corr` | one Gaussian | union, with the band correlations measured on blank sky of the data |

G of each image comes from the distribution of its statistic on Gaussian noise (onecat.matched.null_table). Every
image is calibrated to equal purity like the others (10 detections in its white-noise image per section, v21's
default). Prior weights (weighted, Bayes): the population mix at 28 AB assigned to the nearest continuum template
at the section's depths: flat 44.0%, quiescent_z3 47.7% (the z = 2-3 classes have the break shape), sf_z7 2.3%,
lrd_z6 1.0% (floor); the 15 line templates 5% in total (0.33% each). Values in results.json under `lang`.

Test (2026-12-13, jobs 23016564/5, flat_fnu, 5 positions; 3.1 h): no errors. At 10 white-noise detections per
section, data / negated detections and faint false fraction (negated over data in the faintest factor of two):
max_matched_native 36090 / 355 / 2.6%, lang_union 35993 / 321 / 2.2%, lang_weighted 36787 / 597 / 4.0%, lang_bayes
35806 / 516 / 3.6%, lang_union_prof 30927 / 469 / 4.6%, lang_union_corr 32642 / 97 / 0.8%. The white-noise
calibration has no band correlations: on the real noise the priors, which favor the continuum templates, give more
false detections, and the correlations taken into account give 3.3 times fewer. Band correlations measured on blank
sky above 0.03: F250M-F300M 0.29, F300M-F460M 0.21, F250M-F460M 0.20, F300M-F360M 0.18, F250M-F360M 0.17, F277W-F356W
0.14, F360M-F460M 0.15, other in-channel pairs 0.03-0.10. Equal purity on the negated data can be set after the run
from the saved section images (flat_fnu data job) and the per-injection cpeak records.

Check on a mock patch before the run (`studies/detection/lang/validate_patch.py`, outputs in
`~/data/minerva/kron_injections/detection_strategies/v01/lang_validation/v01`): G is unit normal on noise for all three
combinations, the coadd of two bands with PSFs a factor 2 apart reaches 0.948 of the detection-map S/N (Lang & Hogg
Fig. 1), and the completeness at equal false detections behaves as in Lang & Hogg Fig. 7.

Cost: the five images add about 9 min per 8192 px image set (data, negated, noise) and about 0.15 s per injection
window (2048 px section and 128 px windows on a laptop, 4 threads), well inside v20's 3-4 h per job.

Deploy and run (OzStar; Ivo approved the v22 run on 2026-12-13):

    V=$B/v22; mkdir -p $V
    cp studies/detection/sim/{maxmatched_injection.py,mm_onecat.py,lang_methods.py} studies/detection/runs/{v19_seds.json,v19_bank.json,gen22.sh,README_v22.md} $V/
    rsync -a src/onecat $V/onecat_src/     # the package of this branch: $V/onecat_src/onecat
    git rev-parse HEAD > $V/CODE_VERSION
    bash $V/gen22.sh test                  # flat_fnu, 5 positions; then: DEP=<test data job> bash $V/gen22.sh

v22 includes every image of v21, so a separate v21 run is not needed for the v21 comparisons (Ivo decides).
