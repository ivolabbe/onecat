# Detection-strategy test

Several detection images of one section of a field, each at its own purity threshold and at a common false count,
and their completeness for injected sources of several SEDs. The code is `onecat.strategy`; this directory holds the
configuration files and the SLURM script. Every setting of a run is in its TOML file.

## Run

```bash
onecat strategy configs/uds_cutout.toml                  # all steps, on the laptop (7 min)
onecat strategy configs/uds_small.toml prepare           # or step by step
onecat strategy configs/uds_small.toml inject --sed flat_fnu
onecat strategy configs/uds_small.toml summarize
bash submit.sh configs/uds_small.toml                    # SLURM: prepare, one inject job per SED class, summarize
bash submit.sh configs/uds_small.toml dry                # write the sbatch files only
```

Needs onecat (this repository) and photutils (matching kernels).

| Config | Data | Region | Bands |
|---|---|---|---|
| `configs/uds_cutout.toml` | the cutout of `examples/end_to_end/data` (`../end_to_end/prep/cut_uds.py`) | 512 × 512 px | 10 |
| `configs/uds_small.toml` | MINERVA-UDS n3.0 mosaics on OzStar | 2000 × 2000 px at (13500, 13500) | 21 |
| `configs/uds_large.toml` | the same | 8192 × 8192 px at (10404, 10404) | 21 |

`configs/uds_bank.json` is the bank of the UDS runs (25 templates on the 21 bands, with the measured prior) and
`configs/uds_seds.json` their injected SEDs (8 classes); `configs/cutout_seds.json` holds the two classes of the cutout.

`submit.sh` copies `src/onecat` of the checkout into the run directory (`onecat_src/`, commit in `CODE_VERSION`) and
runs from that copy. It refuses a checkout with uncommitted changes in `src/`.

## Steps

1. Section: the region cut from the mosaic of every band, cached (`onecat.section`).
2. Reference image: exact filter, union, one 3.5 px Gaussian per band. It gives the noise of every band: empty-sky
   factor per weight region, pixel autocorrelation ρ and κ (`docs/method.md`, "Noise of the exact filter").
3. PSF-matched bands for the stack filter and the chi-mean, with rms_m = rms × ‖K ∗ k_b ∗ c_b‖ / ‖K‖
   (`onecat.psfmatch`).
4. One detection image per `[[method]]` at `scan_sigma`, and its false detections: the image of the negated data
   or, for the sign-blind chi-mean, of noise with the rms and pixel correlations of the data.
5. Thresholds on the peak of each image: `pastro` (the lowest threshold where p_astro = 1 − N_false / N_data reaches
   `p_astro`) and `equal_false` (the threshold with as many false detections as the reference has at `pastro`).
6. Injections at empty positions of the reference image that the `required` bands cover: every method on the same
   positions, magnitudes and SEDs, at both thresholds.
7. m50 from a logistic fit per method, SED class and rule.

## Outputs (run directory `out`)

| File | Content |
|---|---|
| `config.toml` | copy of the configuration |
| `prepare.json` | onecat version and commit, coverage, templates and prior, noise (empty-sky factors, κ, matched-rms factors), closest Gaussian FWHM of the source kernels, thresholds and counts per method and rule, positions |
| `images/<method>.fits` | the detection image at the scan threshold, with its template map, flag map and meta |
| `matched/<band>_{sci,wht}.npy`, `matched/kernels.npy` | PSF-matched bands and matching kernels |
| `catalogs/<method>_{data,false}.fits` | detections at `scan_sigma`: x, y, npix, peak |
| `injections_<class>.ecsv` | one row per injection, method and rule: stack, rule, x, y, mag, sed_index, detected, det_peak, det_snr, det_flag, det_template |
| `results.json`, `results.md` | m50 per method, class and rule; the table below |

## Results: UDS cutout (`configs/uds_cutout.toml`, 2026-12-13)

512 × 512 px, 10 bands, 15 templates, 40 positions, magnitude step 0.3, exponential sources of r_e = 0.07". κ for
the 3.5 px Gaussian: 1.34–1.45 (F606W to F200W), 1.57–1.64 (F277W to F444W). m50 in AB magnitudes (F444W). With 40
positions and 9 false detections, differences below about 0.1 mag are not significant.

Every method at 9 false detections (the count of `union_gauss` at p_astro = 0.8):

| Method | Threshold (σ) | Data detections | m50 flat f_ν | m50 F410M line |
|---|---|---|---|---|
| union_gauss (default) | 4.14 | 181 | 29.44 | 28.76 |
| weighted_gauss | 4.23 | 174 | 29.50 | 28.59 |
| bayes_gauss | 4.27 | 165 | 29.50 | 28.50 |
| union_psf | 4.14 | 173 | 29.51 | 28.86 |
| weighted_psf | 4.06 | 177 | 29.59 | 28.70 |
| bayes_psf | 3.99 | 177 | 29.62 | 28.66 |
| stack (PSF-matched) | 4.33 | 162 | 29.41 | 28.76 |
| nircam_opt (PSF-matched) | 4.27 | 157 | 29.44 | 27.86 |
| chi_pos (PSF-matched) | 4.21 | 175 | 29.37 | 28.67 |
| chi_mean, sign-blind (PSF-matched) | 3.87 | 188 | 29.30 | 28.69 |

Each method at p_astro = 0.8: thresholds 3.75–4.58 σ, false detections 3–12, m50 flat f_ν 29.32–29.58, F410M line
27.81–28.85 (`runs/uds_cutout_v01/results.md`).

## Earlier runs

v01–v23 ran from `studies/detection/sim/maxmatched_injection.py` with settings in environment variables
(`studies/detection/runs/gen*.sh`, `README_v*.md`). That script holds its own noise and threshold code and stays as
the record of those runs. From v24 the test runs from `onecat.strategy` and the files here.
