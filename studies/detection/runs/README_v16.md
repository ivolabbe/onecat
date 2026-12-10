# v16: weight-map noise

Same as v15 (bank 4 SEDs + 17 lines, colored-noise equal-purity calibration on the data, white-noise mock, chi-means
and LW stack as in v15) except that the onecat-family images (max-matched, NIRCam opt stack, union of single bands,
oracle) take their noise from the weight maps, never from the data:

- rms of PSF-matched band b: c_b / sqrt(wht_b), c_b = ||K * k_b|| / ||K|| (k_b its matching kernel; the mock: c_b times
  the mock's known pixel rms);
- sigma_k = ||K|| for every template; K_eff from the template correlations at the weight maps' inverse variances.

Why: in v15 sigma_k was measured on the data and faint sources inflated it by x1.4 for broad templates (flat,
quiescent, sf_z7, lrd_z6) against single-band templates; max-matched lost 0.37 mag on continuum SEDs against its own
flat stack. Positions: those of v15 (MM_POSITIONS), so v16 and v15 compare source by source.

Run: `bash gen16.sh` on OzStar (16 jobs). Code: onecat branch feat/weight-noise (553153f), studies/detection/sim.
