# Noise diagnostics of the max-matched G (v18 UDS section)

Why G = Phi^-1(Phi(S_max)^K_eff) is wider than a unit normal on blank sky, and which noise model to use.
Section: 4096^2 at (11584, 13952), 21 covered bands, v15 bank (21 templates). Blank sky: the v18 max-matched
segmentation map grown 10 px, 20 px inside coverage (45.8% of the section).

## Scripts

Cluster side (OzStar; `MM_BASE` as for the driver). The first is a SLURM job (28 min, 15 GB); the others are light
(20-30 s, 1.5-3 GB) and read only the section cache `$B/v01/section` and the v18 segmentation map.

| script | output | content |
|---|---|---|
| `../noise_gauss_diag.py <out>` | `noise_gauss_diag.json/.png` | blank-sky G for six noise models, counts at the 10%-negated threshold |
| `wht_sample.py <out.npz>` | `wht_sample.npz` | weight maps on a 16 px grid and the blank mask, for the Monte Carlos |
| `band_xcorr.py <out.json>` | `band_xcorr.json` | cross-band correlation of the smoothed S/N against lag and distance to sources (6 bands) |
| `band_xcorr_groups.py <out.json> [bands]` | `band_xcorr_groups.json`, `band_xcorr_21.json` | correlation matrix of the bands on blank sky |
| `aperture_noise_scales.py <out.json>` | `aperture_noise_scales.json` | aperture noise from the pixel autocorrelation within R px against random apertures |
| `band_xcorr_map.py <out.json> [cell] [pairs]` | `band_xcorr_map*.json` | the band correlation in square cells of the section |

Laptop side (`<dir>` holds the outputs above; needs the onecat package):

| script | content |
|---|---|
| `pure_noise_mc.py <dir>` | G on independent Gaussian band noise (what the Phi^K_eff form leaves), and with a band-coherent signal |
| `pure_noise_mc_cbgb.py <dir>` | the same baseline for the c_b g_b model with the per-band noise as measured |
| `corr_noise_mc.py <dir>` | G with the measured band correlations; noise of each template over its independent-band value |
| `source_xcorr.py <dir> <v18 section dir>` | G statistics on blank sky against the distance to detected sources, by F444W flux class |
| `band_xcorr_alignment.py <band_xcorr_21.json> <wcs dir> <mosaic>` | pair correlation against the share of exposures aligned between the two bands (exposure WCS tables `*_wcs.csv`) |
| `band_xcorr_exposures.py <map.json> <wcs dir> <mosaic>` | the cell map against the detector module and the aligned share of each cell |

## Results (2026-12-12)

Width of G on blank sky (empirical model: every band scaled to unit smoothed noise):

| case | lower-half sigma | MAD sigma | P(G < -3) (%) | P(G > 3) (%) |
|---|---|---|---|---|
| unit normal | 1 | 1 | 0.135 | 0.135 |
| Monte Carlo, independent bands | 1.074 | 1.061 | 0.286 | 0.177 |
| Monte Carlo, measured band correlations | 1.139 | 1.120 | 0.522 | 0.277 |
| negated data | 1.144 | 1.125 | 0.519 | 0.390 |
| data | 1.186 | 1.178 | 0.617 | 0.667 |

1. K_eff matches only the median of the maximum of the correlated S_k: on ideal noise G has MAD 1.06.
2. Band noise is correlated between bands that share a detector channel and an observing program, at the pixel scale
   and independent of the distance to sources: F277W/F356W/F410M/F444W 6-14%, F250M/F335M/F480M 17-24%,
   F300M/F360M/F460M 9-13%, F090W/F115W/F150W/F200W 2.5-3.7%, F140M/F182M/F210M 4.5-5.1%. Same channel but
   different program (F277W x F300M): 1.6%. Different channel or HST: 0-1.7%. A sky signal would correlate
   neighbouring bands whatever the program, so this part is instrumental (confirmed below: it needs exposures that
   put the same detector pixels on the same sky pixels in both bands). With it the SED templates have 11-16% more
   noise than sigma_k = ||K|| assumes (flat 1.138, quiescent 1.156, sf_z7 1.149, lrd 1.111); line templates 1.00-1.03.
3. With the measured correlations the Monte Carlo reproduces the negated image. The data are wider than the negated
   image by the positive sky signal: sources below the detection limit and, within 0.8 arcsec of the brightest 1% of
   sources, their halos (median G +0.33, P(G > 3) 2.3 times the field value; 1.6% of the blank pixels). Near sources
   of every class G is lower by 0.1-0.15 and P(G < -3) is 0.6-0.7% against 0.2-0.35% beyond 1.6 arcsec.

Aperture noise over its white-noise value sqrt(N) rms_pix (F115W, F200W, F277W, F444W): closed form from the pixel
autocorrelation within R px against random apertures on blank sky.

| shape | R that reaches 99.9% | closed form, R = 32 | random apertures |
|---|---|---|---|
| D = 5 px (0.20 arcsec) | 4 | 1.365, 1.350, 1.632, 1.585 | 1.360, 1.347, 1.660, 1.606 |
| D = 8 px (0.32 arcsec) | 6 | 1.479, 1.456, 1.730, 1.654 | 1.467, 1.443, 1.756, 1.676 |
| D = 12.5 px (0.50 arcsec) | 12 | 1.631, 1.598, 1.842, 1.734 | 1.615, 1.582, 1.873, 1.756 |
| detection kernel (FWHM 3.5 px) | 6 | 1.429, 1.411, 1.726, 1.669 | 1.418, 1.402, 1.749, 1.689 |

The autocorrelation is needed only out to the aperture diameter (no pixel pair is further apart); the two methods
agree within 2%.

## Cause of the band correlation (2026-12-12)

Two bands are "aligned" where both have an exposure on the same detector at the same pointing (within 0.02 arcsec, a
third of a LW pixel): the same detector pixels then see the same sky pixels in both bands. Exposures on the section,
from the WCS of every exposure (`*_wcs.csv`): program 1837 (F090W, F115W, F150W, F200W, F277W, F356W, F410M, F444W),
7814 (F162M, F300M, F360M, F460M; 30-45% of F140M, F182M, F210M, F250M) and 6368 (F335M, F480M; 55-70% of F140M,
F182M, F210M, F250M). Within a program the filters of one channel repeat the pointings to 0.0015 arcsec (median).

| NIRCam band pairs (153) | pairs | correlation, median (range) |
|---|---|---|
| short x long wavelength channel (different detectors) | 80 | 0.6% (-0.1 to 1.7%) |
| same channel, no aligned exposures | 46 | 0.7% (0.1 to 1.6%) |
| same channel, 50-90% of the exposure time aligned | 9 | 3.9% (1.7 to 23.9%) |
| same channel, at least 90% aligned | 18 | 7.4% (2.5 to 21.8%) |

Every pair above 1.7% has aligned exposures; every same-channel pair without them is at the level of pairs on
different detectors. The correlation is therefore a pattern fixed in detector pixels, common to all exposures of a
detector, and not a sky signal. It depends on the detector: F335M x F480M (one program, fully aligned) is 16.9 +- 0.2%
in cells covered by module A only (96 cells of 256 px) and 26.3 +- 0.2% in cells covered by module B only (91 cells).

Not done: the same test with split mosaics of one filter (needs exposure-level data), and the pattern itself (a
stack of source-masked exposures in detector coordinates, per detector).

## onecat.background on real data (2026-12-12)

`background_section_test.py <band> <out dir> [prior] [clip]` (cluster side, light): F250M `sci_bkgsub` on the v18
section, region map from the WCS of the 49 exposures on the section (794 regions), one pedestal per exposure, fitted
outside the grown segmentation map. Scatter of the blank-sky means over its white-noise value (correlated pixels alone
give about 1.8):

| fit | regions (413 with at least 400 px), rms | 128 px cells, rms | pedestals (pixel rms) |
|---|---|---|---|
| before | 2.25 | 2.01 | |
| mask only, prior 0.05 pixel rms | 2.02 | 1.92 | -0.05 to +0.08 |
| mask and 3 sigma residual clipping, prior 0.05 | 3.61 | 2.68 | -0.16 to +0.03 |
| mask and 3 sigma residual clipping, no prior | 3.67 | 2.70 | -2.3 to +2.0 |

The released background-subtracted mosaic has little step structure left in this section (a 10% gain). Residual
clipping makes the background worse on real data: it removes fainter sources where more exposures overlap, so the
fitted level follows the depth. Without a prior, exposures that only differ in slivers get pedestals of +-2 pixel rms
of opposite sign. Not tested: the mosaic before background subtraction (`_drc_sci`, on CANFAR only), where the steps
are large.

## Noise correction against the weight (2026-12-13)

`weight_dependence.py` (cluster side, light; 8192^2 section of v20): z = sci sqrt(wht) on blank sky in 16 bins of
equal pixel count in wht. f_pix: pixel noise over the weight-map rms; f_sm: noise after the detection Gaussian over its
white-noise value (f_pix kappa).

| band | w / median, bins | f_pix | kappa | f_sm | f_sm: constant / 3 regions / power law, rms residual |
|---|---|---|---|---|---|
| F115W | 0.43-3.66 | 0.80-0.84 | 1.45-1.39 | 1.14-1.19 | 1.1 / 1.0 / 1.0% |
| F200W | 0.43-2.97 | 0.80-0.84 | 1.44-1.37 | 1.13-1.17 | 1.1 / 0.9 / 0.9% |
| F250M | 0.33-2.25 | 0.53-0.76 | 2.27-1.70 | 1.20-1.33 | 3.8 / 1.5 / 1.3% |
| F277W | 0.38-2.76 | 0.47-0.65 | 2.21-1.62 | 1.04-1.09 | 1.6 / 0.9 / 0.4% |
| F300M | 0.35-2.20 | 0.51-0.74 | 2.25-1.67 | 1.16-1.29 | 3.7 / 1.3 / 1.2% |
| F444W | 0.38-3.88 | 0.45-0.60 | 2.11-1.61 | 0.95-1.00 | 1.3 / 0.6 / 0.5% |

In the long-wavelength bands the pixel factor changes by 34-44% with the weight and kappa changes the other way, so
the noise at the scale of the detection kernel changes by only 5-11%: drizzling moves noise between the pixel scale
and the pixel correlations, and the weight map tracks the noise on the scale of the kernel. F250M's pixel factor is not
monotonic in the weight (different programs at similar weights). Correcting the pixel noise per weight region and then
multiplying by one global kappa (the injection driver now) is off by up to 9% in the shallowest F250M areas.

### Empty apertures against the weight

`emptyaper_weight.py` (cluster side, light): aperpy's empty-aperture noise (sums of z = sci sqrt(wht) in apertures whose
whole box lies outside the segmentation map; one scatter per diameter; source error sigma_ap / sqrt(w_src)) in 10 bins of
equal count in the mean weight of a 9 x 9 px box, 300,000 apertures per band, native bands of the 8192^2 section.
Scatter per bin over the global value (what aperpy uses), and the rms error of the global value and of a power law
sigma_ap(w) = s0 (w / w_med)^beta over the bins:

| band | beta (0.20-0.70") | per bin / global | global: rms error | power law: rms error |
|---|---|---|---|---|
| F115W | -0.005 to -0.001 | 0.98-1.04 | 0.9-1.6% | 0.9-1.6% |
| F200W | +0.007 to +0.012 | 0.98-1.02 | 1.0-1.2% | 0.7-1.1% |
| F250M | +0.059 to +0.062 | 0.90-1.04 | 3.9-4.1% | 2.2-2.6% |
| F277W | +0.029 to +0.038 | 0.96-1.04 | 1.6-2.3% | 0.7-1.3% |
| F300M | +0.059 to +0.070 | 0.89-1.05 | 3.6-4.6% | 2.1-2.9% |
| F444W | +0.019 to +0.033 | 0.97-1.05 | 1.3-2.1% | 0.4-0.8% |

With one global value per diameter, the errors in the shallowest tenth of F250M and F300M are 10-12% too large.

### The default regions centered on (14000, 14000) (job 23062380, 2026-12-13)

`weight_dependence.py` and `emptyaper_weight.py` on the new default sections (`$B/sections/uds_c14000_{8192,2048}`, all
19 bands, blank sky outside the release n3.0_v1.2 segmentation map grown 10 px). Outputs:
`~/data/minerva/kron_injections/detection_strategies/v01/injection/noise_c14000`.

- 18 of 19 bands as on the v20 section: the smoothed noise over the weight-map value changes by 1-8% across the weight
  bins; constant, 3 weight regions and power law fit it to 0.5-2.3%, 0.3-1.8% and 0.2-1.4% rms.
- F250M does not: 1.20-1.27 for w <= 1.35 w_med and 1.72-1.77 for w >= 3.5 w_med (the deep F250M pointing), a step
  of 40% between exposure sets, not a smooth trend. Constant 23.4% rms, power law 5.1%, 3 weight regions 1.5% (the
  Otsu threshold at 2.67 w_med happens to separate the two sets). Empty apertures (0.32"): one global value is off by
  -16% to +30% per weight bin (17% rms); the power law leaves 5%.
- So the noise correction follows the exposure set. A model per exposure-set class (or per weight region where the
  weight separates the sets), measured on the filtered image, fits every band to 2%; a smooth function of the weight
  does not.
