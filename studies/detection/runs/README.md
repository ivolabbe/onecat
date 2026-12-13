# Detection-study runs: conventions

- **Default sim regions (Ivo, 2026-12-13).** Small: 2048 x 2048 px centered on mosaic pixel (14000, 14000) (DS9,
  1-based; 80" box), `MM_REGIONS="12975,12975,2048,2048"`. Large: 8192 x 8192 px on the same center,
  `MM_REGIONS="9903,9903,8192,8192"`. Iterate on the small region; run the large one only once the method and settings
  are settled, and only with Ivo's yes for that grid. Section caches in the driver's format: `$B/sections/uds_c14000_2048`
  and `$B/sections/uds_c14000_8192` (`sim/cut_section.py`; `MM_CACHE=<that dir>`). Coverage (64 px blocks): small,
  short-wavelength NIRCam 95.7-97.2% (chip gaps), the others 100%; large, F435W 92%, short-wavelength 96.5-98%, the
  others 99.9-100%; F335M and F480M cover 23% (small) and 39% (large). The earlier 8192^2 section at (12800, 5760) (v20-v22)
  stays for those runs. To settle at the first small run: the equal-purity count per section (10 per 8192^2 is 0.6 per
  2048^2), the number of injection positions that fit, and the memory and time per job.
- **Noise model:** rms x corr (`MM_NOISE_CORR=acf`) from v21 on.
- **Code:** every script, input and launch wrapper that drives a run is committed on `wren` and pushed; each run
  directory on OzStar has a `CODE_VERSION` with the commit.
- **Thresholds:** the grids calibrate every image to 10 detections in simulated noise per section (option 2 on the
  method page); compare strategies at equal negated counts after the run (`sim/equal_negated.py`, option 3).
- One `README_v<NN>.md` per run version.
