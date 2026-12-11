# v18: correlated-noise correction and per-injection records

Same as v17 (bank 4 SEDs + 17 lines, weight-map noise, v15 positions, colored-noise equal-purity calibration on the
data, white-noise mock, nine detection images) with two changes:

1. Noise of the PSF-matched bands (MM_NOISE_CORR=1). v16/v17 took rms_m,b = c_b / sqrt(wht_b), with
   c_b = ||K * k_b|| / ||K|| the noise drop of white pixels under the matching kernel k_b. Drizzled pixels are
   correlated, so the drop is smaller, most of all in the SW bands (c_b 0.66). In v17 the data's oracle stacks needed
   5.2-5.4 sigma for 10 false detections per section (mock 4.4) and max-matched G = 6.89 (t' = 7.26 per template), a
   search cost of 0.33 mag instead of the 0.14 mag of the mock. v18 multiplies rms_m,b by g_b, the robust sigma of
   K * (noise_m,b / rms_m,b) over ||K|| on the calibration noise (colored with the masked-sky autocorrelation of the
   data; no sources). Mock: g_b = 1 expected.
2. Records. injections_<class>.fits: one row per injection (class, SED index, magnitude, y, x; per detection image the
   distance to the nearest detection in the window, its cpeak and the number of detections; the selection flags).
   The flat_fnu jobs also write section/: every detection image, the max-matched segmentation map, and the catalogs
   of each image on the data, the negated data and the calibration noise at the equal-purity thresholds. Every
   catalog row carries what is needed to tell why a detection is there: band photometry on the bands it was found in
   (8 px diameter, errors from empty-sky apertures), the template with the largest S_k at its peak (max-matched,
   union), the nearest data detection (distance, cpeak), whether it lies in a data segment, the distance to the
   coverage edge and the local depth. Bright false detections (negated detections at >= 2x the threshold) and the
   faint false fraction follow from these catalogs.

Run: `bash gen18.sh test` (5 positions, flat_fnu), then `bash gen18.sh` (16 jobs). Code: onecat wren,
studies/detection/sim; onecat package: the v17 copy ($B/v17/onecat_src).
