# Outputs

`make_catalog` with `path=<name>.fits`, or `onecat aperpy` (`<name>` = `DIR_CATALOGS/<group>_onecat/<group>_onecat`),
writes these files. Images are on the grid of the input bands, with its WCS.

## Detection products

| file | content |
|---|---|
| `<name>.fits` | G, the significance in Gaussian sigma (float32) |
| `<name>_meta.json` | everything needed to rebuild or reuse G (below) |
| `<name>_template.fits` | index of the winning template per pixel (int16; −1 without data) |
| `<name>_flags.fits` | bit k set where template k's S/N is above the union's threshold (int32, or int64 for more than 32 templates) |
| `<name>_snr.fits` | matched-filter S/N of the winning template per pixel (float32) |
| `<name>_segmap.fits` | the segmentation map (int32; 0 is no source): SEP's segments at the threshold, grown by rings at 3σ per ring (`SegmentConfig.ring_snr`; header of the catalog `RINGSNR`) |
| `<name>_objects.fits` | SEP's object table of the detection segments, one row per segment, in segment order; with growth also `npix_seg` (grown area) and `n_rings` |
| `<name>_cat.fits` | the detection catalog, one row per segment |
| `<name>_purity.ecsv` | the counts the threshold rests on |

### Header of G

| keyword | meaning |
|---|---|
| `ONECAT` | onecat version |
| `DETTHR` | the catalog threshold on G (sigma): the SEP threshold aperpy reads |
| `FLAGTHR` | the union's threshold on a template's S/N, for the flag bits |
| `KERNFWHM` | the detection kernel FWHM (px) |
| `KEFF` | the effective number of templates (stack filter; absent for the exact filter's Monte Carlo null) |
| `NTEMPL`, `TMPLnnn`, `SIGMnnn` | the number of templates, the name of template nnn and its noise sigma |

### `_meta.json`

| key | content |
|---|---|
| `onecat` | version |
| `bands`, `templates` | the bands in order; each template's name, weights per band and prior |
| `noise` | per band: the noise model (weight-class thresholds and factors, or one factor and sky value per overlap region) |
| `kernel_fwhm`, `kernels` | the kernel FWHM and every band's kernel |
| `thresh_sigma`, `thresh_flag`, `k_eff`, `sigmas` | the thresholds and the noise of every template |
| `filter`, `combine`, `corr`, `null`, `null_union`, `flux_scale` | the filter, the combination, the band correlations, the null table from Gaussian noise (statistic to sigma) and the flux prior |

`onecat.read_detection(<name>.fits)` reads G with its meta back into a `DetectionImage`; `read_detection(path,
images=False)` reads the meta only. `onecat noise-qa` and the injection tools use it to rebuild G on any window.

### `_cat.fits`

| column | meaning |
|---|---|
| `id` | segment number in the segmentation map |
| `x`, `y`, `a`, `b`, `theta`, `npix` | SEP's position (0-based pixels), shape and area of the detection segment |
| `npix_seg` | area of the grown segment in the segmentation map (with `ring_snr` or `thresh_seg`) |
| `ra`, `dec` | position (deg), when the bands have a WCS |
| `det_peak` | peak of G in the segment (sigma) |
| `det_snr` | matched-filter S/N of the best template at the peak |
| `det_template` | index of that template (`TMPLnnn` in the header of G) |
| `det_flag` | bit k: at least minarea pixels of the segment have S_k above the union's threshold |
| `use_det` | `det_snr` ≥ `DetectConfig.use_snr` (5) |
| `f_<band>`, `e_<band>` | flux and error in one circular aperture (8 px diameter), in the units of the science image |

The meta of the catalog records the threshold (`THRESH`, `SNRTHR`), the rule (`THRRULE`, `PASTRO`), the filter and
combination, the templates, and the growth of the segmentation map (`RINGSNR`, `PSFLEVEL`, or `THRSEG`).

### `_purity.ecsv`

One row per bin of `det_peak`: `snr_lo`, `snr_hi`, `n_data` (detections in the data), `n_negated` (in the negated
data) and `false_fraction`. Its meta holds the threshold (`threshold_sigma`, `threshold_det_snr`), the rule and
`p_astro`, the scan threshold and the faint false fraction at the threshold.

## Optional products

| file or folder | option | content |
|---|---|---|
| `<name>_total.fits`, `<name>_total_err.fits` | `--total-image` | flux stack F and its error (flat f_ν over the bands of a one-template bank, else NIRCam 1-5 µm) |
| `<group>_onecat/<kernel>/<group>_KRON_K<kernel>_{optavg,opterr,noise-equal}.fits` | `--kron-image` | aperpy's combined Kron image, with onecat's noise per region ([onecat with aperpy](aperpy.md#the-kron-image)) |
| `<name>_noise_qa/` | `--noise-qa sample\|full`, `onecat noise-qa` | `noise_qa.json`, `noise_qa.ecsv`, `noise_qa_maps.png`, `noise_qa_wht.png` ([Checks, logs and QA](qa.md)) |
| `<name>_debug/` | `--debug-products` | `g_negated.fits`, `g_blank_sky.fits`, `<band>_snr.fits`, `<band>_noise_factor.fits`, `<band>_sky.fits` |
| `regions/` | region maps `auto` | each band's region map: `<band>_regions.geojson` and its raster on the mosaic grid (`.npy`) |

The debug products take about 12 bytes per pixel per band of disk (200 GB for 19 bands of MINERVA-UDS).

## In aperpy's catalogs

aperpy's detection catalog, per-band photometry and combined catalog carry onecat's `det_peak`, `det_snr`,
`det_template`, `det_flag` and `use_det` next to aperpy's own columns.
