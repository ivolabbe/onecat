# Release notes

## 0.2.0 (2026-12-18)

- **Photometry image without detection.** `onecat noise-maps --products phot` (`noisemaps.phot_image`) writes
  `phot_sci.fits` and `phot_wht.fits`: the inverse-variance flux stack of PSF-matched bands, with each band's noise at
  the kernel scale per exposure region, and its weight. Band weights from `[maps] phot_weights` (default 1, flat f_ν).
  No detection image is built. Use: the template (prior) image of a template-fitting code such as mophongo; first used
  for the UNCOVER A2744 F277W+F356W+F444W template.

## 0.1.1 (2026-12-18)

- **Segmentation map grown by significant rings, the new default.** Every detection segment takes distance shells of
  its watershed basin, about two noise correlation areas per ring, while the ring's summed G is significant at 3σ
  (`SegmentConfig.ring_snr`, `--ring-snr S|off`, aperpy group key `onecat_ring_snr`). Only the written map grows:
  positions, shapes, `npix`, the `det_*` columns and the object table aperpy builds its Kron ellipses from stay those
  of the detection segments; the catalog and object table add `npix_seg`. aperpy masks neighbors with the grown map
  and mophongo cuts its template footprints from it, so their photometry changes. `ring_snr = "off"` keeps 0.1.0's
  map.
- **Growth to a fixed level**, in place of the rings: `--thresh-seg`, aperpy group key `onecat_thresh_seg`.
- **onecat's own config.** `onecat run <config.toml>` (`onecat.run`): the images, the bank and one section per settings
  class (`[detect]`, `[segment]`, `[catalog]`); unknown keys are an error. It writes the same detection as the aperpy
  route with the same settings.
- **Examples.** `examples/uds_lw_1k`: 1024 x 1024 px of MINERVA-UDS in F277W, F356W and F444W, standalone and inside
  aperpy. `examples/uds`: `cut_section.py` (a section of a prepared run directory, `--bands`), the v1.3 PSF star lists
  and spectroscopic redshifts reused for aperpy's combine step.

## 0.1.0 (2026-12-18)

The first release: onecat runs the MINERVA-UDS detection for aperpy.

- **Detection.** Exact filter (per-band matched filters on the native bands, Lang & Hogg 2026) over an SED template
  bank (`sed`) or one flat f_ν template on the JWST bands (`jwst_flat`); G from the statistic's distribution on
  Gaussian noise; per-template flag bits.
- **Noise.** Noise factor and sky per exposure overlap region of every band, at the detection kernel's scale (region
  maps from regionmap); the sky subtracted for detection only. Other models: depth classes, the weight map, aperpy's.
- **Threshold.** From the negated data: the faintest catalog entries are real with probability p_astro (0.8).
- **aperpy.** `onecat aperpy` and aperpy's detection method `'onecat'` (`src/onecat_detection.py` in aperpy); the
  group keys `onecat_bank`, `onecat_p_astro`, `onecat_kron_image`, `onecat_debug_products`; onecat can write aperpy's
  Kron image with its noise per region.
- **Checks.** Noise QA per region and per tile, with one figure per band, the stack and G, in the run or afterwards
  (`onecat noise-qa`); intermediate images
  (`--debug-products`); sections (`--region`); a leveled log with the code version.
- **Speed and memory.** Bands, strips, regions and templates in threads; bands at once chosen from the memory limit;
  32-bit images; strips for the local steps; `onecat bench`.
- **Examples.** `examples/aperpy` (both ways on a mock, the cost against aperpy), `examples/uds` (the MINERVA-UDS
  run on a SLURM cluster), `examples/end_to_end`, `examples/noise_maps`, `examples/noise_check`,
  `examples/detection_strategies`.
- **Install** from the repository: `pip install git+https://github.com/ivolabbe/onecat.git`.
