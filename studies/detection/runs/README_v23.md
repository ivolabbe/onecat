# v23: new default regions, p_astro thresholds, the dropout bank and its measured prior

Decisions (Ivo, 2026-12-13):

- **Regions.** The default simulation regions move to image pixel (14500, 14500) of the UDS 40 mas mosaic (first
  set at (14000, 14000), then shifted by +500 px in x and y the same day): small, 2000 x 2000 px (80 arcsec on a side,
  1.78 arcmin^2) at (13500, 13500), the default, for trial runs; large, 8192 x 8192 px (29.8 arcmin^2) at
  (10404, 10404). x0, y0 are zero-based, as `MM_REGIONS` takes them. v20-v22 used
  8192 px at (12800, 5760).
- **Bands.** Every band that covers more than 10% of the regions is in the band list: the 19 of v20-v22 plus F335M and
  F480M (53% of the small region, 37% of the large one), 21 bands. An injection position must be covered by the 19
  bands of at least 90% coverage (`MM_REQUIRED`). Coverage (64 px grid): small, worst required band F090W 97.3%
  (short-wavelength chip gaps), long-wavelength and ACS bands 100%; large, worst required band F435W 95.3%,
  short-wavelength bands 97-98%, long-wavelength bands 100%. F430M, F775W and F850LP have no data there.
  Figure: `coverage/uds_nircam_count.png` (`coverage/plot_coverage.py`).
- **Thresholds.** Relative, from the negated data (`MM_CAL=pastro`, `gen23.sh` default): every image at p_astro = 0.8
  for its faintest entries (dynamic slice of 50 negated detections), and at the false count that max_matched has
  there (equal false count, for comparing methods); the run threshold is the lower of the two and both are in
  results.json (`thresholds.pastro`, `thresholds.equal_false`). The sign-blind chi-means keep 10 white-noise detections
  per section. A mock job takes the thresholds of its class's data job (`MM_CAL_FROM`).
- **Bank.** `v23_bank.json` (`python make_inputs.py v23`): onecat's default bank on the 21 bands, 17 lines, flat,
  quiescent z = 3, the dropout templates of F090W, F115W, F150W, F200W and F277W (z = 7.25, 9.52, 12.72, 17.26, 24.72)
  and the little red dot, with the prior measured on the MINERVA UDS and EGS catalogs (onecat `with_priors`; flat
  63.7%, F115W dropout 16.3%, ...; docs/method.md, "The template prior"). The weighted and Bayesian exact-filter images
  use these weights. The injected SED classes are those of v19 on the 21 bands (`v23_seds.json`; the catalog and random
  classes are new draws).

Everything else is v22 (README_v22.md): the exact-filter images (`MM_LANG=1`), rms x corr noise, native against
PSF-matched. Statistics on the small region are 17 times lower than on 8192 px: about 30 negated detections at the
reference threshold (v22 quick check on 2048 px: 28), so a threshold from the small region has a Poisson error of
about 20% in the false count.

Fixes in the driver for small regions: the section catalogs no longer fail when an image has no data detections (a
mock at the data thresholds), and a section cache holds one region (a cached cut of another region is an error; each
region has its own cache, `$B/sections/<x0>_<y0>_<w>_<h>`).

Deploy and run (OzStar; `sbatch` needs Ivo's approval):

    V=$B/v23; mkdir -p $V
    cp studies/detection/sim/{maxmatched_injection.py,mm_onecat.py,lang_methods.py,equal_negated.py,grid_tables.py} \
       studies/detection/runs/{v23_seds.json,v23_bank.json,gen23.sh,README_v23.md} $V/
    rsync -a src/onecat $V/onecat_src/
    git rev-parse HEAD > $V/CODE_VERSION
    SIZE=small bash $V/gen23.sh test          # cuts the section cache; then: DEP=<test data job> SIZE=small bash $V/gen23.sh
    SIZE=large bash $V/gen23.sh test          # the same for the large region
