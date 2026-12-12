# Detection-study runs: conventions

- **Trial runs on 2k first (Ivo, 2026-12-13).** Iterate on the central 2048 x 2048 px of the 8192^2 section:
  `MM_REGIONS="15872,8832,2048,2048"` (the 8192^2 section is at (12800, 5760)). Run the full 8192^2 section only once
  the method and settings are settled, and only with Ivo's yes for that grid. To settle at the first 2k run: the
  equal-purity count per section (10 per 8192^2 is 0.6 per 2048^2), the number of injection positions that fit, and
  the memory and time per job.
- **Noise model:** rms x corr (`MM_NOISE_CORR=acf`) from v21 on.
- **Code:** every script, input and launch wrapper that drives a run is committed on `wren` and pushed; each run
  directory on OzStar has a `CODE_VERSION` with the commit.
- **Thresholds:** the grids calibrate every image to 10 detections in simulated noise per section (option 2 on the
  method page); compare strategies at equal negated counts after the run (`sim/equal_negated.py`, option 3).
- One `README_v<NN>.md` per run version.
