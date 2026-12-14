# MINERVA-UDS n3.0 layout data

The exposure layout of the MINERVA-UDS n3.0 mosaics (grizli v8.0, minerva v3.0, 40 mas), for mock noise without the
mosaics (`onecat.layout`).

| file | content |
|---|---|
| `wcs/<band>_wcs.csv.gz` | grizli's per-exposure WCS table (`uds-grizli-v8.0-minerva-v3.0-40mas-<band>[-clear]_wcs.csv`; F162M from `...-f150w2-f162m_wcs.csv`): one row per exposure and detector, WCS with SIP terms, exposure time, dates |
| `mosaic_40mas.hdr` | the WCS of the 40 mas mosaics (all bands share the grid), with their drizzle settings (square kernel, pixfrac 0.75; input over output scale 1.5725 for LW) |
| `noise/<band>_noise.ecsv` | per exposure region, learned on the data (`layout.learn_band_params`): noise factor over the layout's rms, kappa, extra correlation at the PSF scale, sky; the table meta give the weight per second of exposure and where the values were learned |

Sources: the exposure tables and the F444W mosaic header of the MINERVA-UDS n3.0 release (grizli v8.0, minerva
v3.0, 40 mas), copied 2026-12-15. The noise tables of F250M, F277W, F356W and F444W were learned on the 8192 × 8192 px
section at (9903, 9903) with `onecat noise-check examples/noise_check/configs/uds_8k_layout.toml` (onecat 9328377
with the layout work, later 54f5fb8); other bands take the table of the band nearest in wavelength (with a warning).
