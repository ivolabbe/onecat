# v19: two fully covered regions, native against PSF-matched

Same as v18 (onecat with the gaussianize fix, weight-map noise with g_b, colored-noise equal-purity calibration on the
data, white-noise mock, per-injection records, section catalogs) with three changes:

1. Section. Two disjoint 3072 x 6144 px (h x w) regions of the UDS 40 mas mosaics, together the area of a 6144^2
   section: (x0, y0) = (10944, 5760) and (19776, 5568). In both, each of the 19 bands used covers at least 99.86% of
   the region: the 16 NIRCam bands with wide coverage (F090W F115W F140M F150W F162M F182M F200W F210M F250M F277W
   F300M F356W F360M F410M F444W F460M) and ACS F435W, F606W, F814W. F335M and F480M (11.5% of the mosaic, single
   tilted pointings about 3300 px across) and F430M fit no fully covered region larger than about 2500 px, so they are
   left out, as are F775W (no data) and F850LP (29% of one region). The regions sit side by side on one 3072 x 12544
   canvas, 256 empty columns apart; injection windows lie wholly inside data. Equal purity: 10 false detections per
   canvas in the calibration noise (v18: per 4096^2 section).
2. Classes. The one-line class moves from F335M to F410M (inside F444W, at the bandwidth ratio 0.394). The bank on
   the 19 bands: 15 line templates + 4 SEDs (v18: 17 + 4). Inputs: `python make_inputs.py v19`.
3. Native against PSF-matched (MM_NATIVE_CMP=1). Two more detection images: max-matched on the native bands
   (max_matched_native: the same bank, each template smoothed with the release kernel, rms_n,b = g_n,b / sqrt(wht_b),
   g_n,b measured like g_b on the calibration noise, its own K_eff) and the positive-only chi-mean smoothed first on
   the PSF-matched bands (chi_pos_matched). Their partners: max_matched (PSF-matched) and chi_pos (native).

Run: `bash gen19.sh test` (flat_fnu, 5 positions; the data job writes the section cache, the mock job follows),
then `bash gen19.sh` (16 jobs). Code: onecat wren, studies/detection/sim; onecat package: $B/v19/onecat_src.

Cancelled 2026-12-12: the test was stopped during setup (no results). Superseded by v20 (one 8192^2 section).
