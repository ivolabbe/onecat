# v20: one 8192^2 section near the middle of UDS, native against PSF-matched

v19 on a single section, now the driver's default (DEFAULT_REGION, BANDS, REQUIRED in maxmatched_injection.py):

1. Section. One 8192 x 8192 px square of the UDS 40 mas mosaics at (x0, y0) = (12800, 5760), 2761 px below the middle
   of the 16-band NIRCam footprint, outside the F335M/F480M pointings. Bands: the 16 NIRCam bands with wide coverage
   (F090W F115W F140M F150W F162M F182M F200W F210M F250M F277W F300M F356W F360M F410M F444W F460M) and ACS F435W,
   F606W, F814W, all required at injection positions. Coverage on the 64 px grid: SW bands 97.6-97.8% (chip gaps),
   LW 99.6-100%, ACS 100%; no 8192^2 window anywhere has a worst band above 97.9%. Equal purity: 10 false detections
   per 8192^2 section in the calibration noise (v18: per 4096^2).
2. Classes and bank as v19 (v19_seds.json, v19_bank.json: line in F410M, 15 line templates + 4 SEDs).
3. Native against PSF-matched as v19 (MM_NATIVE_CMP=1).
4. Two max-matched noise treatments, each in its own directory: `cbgb` (rms_m = c_b g_b / sqrt(wht), v18) and `cb`
   (rms_m = c_b / sqrt(wht), v16; the model of the onecat ebdbe30 run on the v18 section). `NOISE=cb bash gen20.sh`.
   Both weight by the DJA grizli weight maps (`uds-grizli-v8.0-minerva-v3.0-40mas-<band>_drc_wht`), which are right for
   NIRCam; MIRI bands, if ever added, must be weighted by their RMS maps (`..._drz_rms_extrabkg`), not wht.
5. `noise_gauss_diag.py` (in $B/v20, output in $B/v20/noise_diag): blank-sky G on the v18 section for five noise
   models (c_b; c_b g_b; realistic pixel rms, white; realistic pixel rms with the measured correlations; empirical).

Coverage maps, the section search and the overview figures:
`~/data/minerva/kron_injections/detection_strategies/v01/injection/v20/coverage` (copy in $B/v20/coverage).

Run: `[NOISE=cb] bash gen20.sh test` (flat_fnu, 5 positions; the data job writes the section cache, the mock job follows), then
`DEP=<test data job> bash gen20.sh` (16 jobs, 128G each; MEM=<mem> overrides). Code: onecat wren, studies/detection/sim;
onecat package: $B/v20/onecat_src.

## Results (2026-12-12)

Jobs 22863613-22863648 (4 tests, 16 + 16 grid jobs), all COMPLETED; 2.1-4.2 h each, MaxRSS 66-76 GiB of 128G.
Records (no images): `~/data/minerva/kron_injections/detection_strategies/v01/injection/v20/{cbgb,cb}`; tables:

    python studies/detection/sim/grid_tables.py <v20>/cbgb <v20>/cbgb/tables
    python studies/detection/sim/grid_tables.py <v20>/cb <v20>/cb/tables
    python studies/detection/sim/grid_compare.py <v20>/cbgb <v20>/cb "c<sub>b</sub> g<sub>b</sub>" "c<sub>b</sub> only" max_matched_native
    python studies/detection/sim/grid_tables.py <v20>/cbgb <v20>/cbgb/tables      # again: adds the comparison tables

Findings: `<v20>/cbgb/tables/notes.html` (shown on the page), numbers in `<v20>/README.md`.

Known limitation: with MM_NOISE_CORR=0 and MM_MOCK=1 the native max-matched image is not valid. The mock noise is white
at the measured pixel rms (rmss: the weight-map rms times the empty-sky noise factors, 0.55-0.89 of it by band), while
the native rms is the weight-map rms (rms0) with g_n = 1. With MM_NOISE_CORR=1 the measured g_n absorbs the ratio.
`grid_compare.py` takes the schemes to leave out of the mock comparison as its fifth argument. Fix for a later run: in
the mock, take rmss as the base of the native rms (as psf_match does with `base=rmss`).
