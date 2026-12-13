# onecat: design

Status: draft 1 (2026-12-10). Implements `REQUIREMENTS.md` (references F*, P*, D*, J*, V*, N* are to that document).

## Principles

- Pure functions on arrays at the core; files only in `io.py` and the `Bands` reader. No global state, no work at
  import, no config module: settings are frozen dataclasses passed explicitly.
- One code path for small and large images: every image is processed in strips of rows with a margin of the kernel
  half-width; an in-memory image is a single strip.
- One meaning per name: `D_k` the matched stack of template k, `S_k` its smoothed, noise-normalized image, `S_max` the
  maximum over k, `G` the unit-normal significance of `S_max`. Thresholds on `G` are in σ; single-template thresholds
  are on `S_k`.
- Not a copy of aperpy (N1a): algorithms are reimplemented and checked against aperpy's numbers in tests.

## Package layout

```
src/onecat/
  __init__.py        public API
  config.py          DetectConfig (kernel, threshold, strips), SegmentConfig (SEP settings, MINERVA v1.4)
  bands.py           band edges; Bands: science and weights from arrays or memory-mapped FITS, read in strips/windows
  noise.py           weight-region noise factors, rescaled rms (F1); clipped white noise (P5)
  templates.py       Template; line, flat and shape templates; default_bank, covered_bank (F4); data/shape_templates.json
  stack.py           matched stack D and flux stack F (F2)
  significance.py    kernel, smoothing, K_eff, gaussianize and its inverse, flag threshold (F3, F5, F6)
  detimage.py        DetectionImage.build: strips -> G, winning template, flag map (F5, F7, F12); negated and
                     like= builds (P1); single-template image S_X (F10); filter="exact" path
  matched.py         per-band matched-filter maps N_b, W_b; template S/N and flux; union, weighted and Bayesian
                     combination; Monte Carlo null table; band correlations; profile kernels (Lang & Hogg 2026)
  chimean.py         ChiMeanImage: the chi-mean smoothed first, positive by default; window rebuild for
                     injections (C1)
  segment.py         SEP on G (no filter), for simulations and purity (F8); saddle-point peaks and watershed
                     segments (backend="saddle", from legacypipe)
  catalog.py         detection_columns from a segmentation map (F9); annulus contrast (det_contrast)
  select.py          single-template selection test (F10)
  purity.py          negated detections, purity table, threshold from purity, equal-purity calibration (P1-P5);
                     p_astro from the negated data
  inject.py          renderer, empty positions, completeness, logistic fit (J1-J5)
  inject/population.py  PopulationMix: SED classes and their shares against magnitude (J8);
                     data/population_mix.json
  totals.py          total-magnitude image for ABC-Kron
  io.py              write_detection / read_detection (F13)
  noisecheck.py      noise width and background offset per exposure region for four noise models, per band and
                     in G (onecat noise-check <config.toml>; examples/noise_check)
  adapters/aperpy.py aperpy drop-in (A1)
  cli.py             `onecat aperpy`, `strategy`, `noise-check`, `region-map`
scripts/             make_shape_templates.py (band values of the shapes), make_population_mix.py (population mix
                     from EAZY fits of DJA catalogs)
validation/          uds_section.py (V9, on OzStar)
tests/               pytest on mock images
```

## Data flow

```
Bands (arrays or FITS) ──noise.py──> rms per band
        │
        ├─ templates.default_bank(names) ──> bank (K templates)
        │
        └─ detimage.DetectionImage.build(bands, bank, DetectConfig)
              pass 1: noise factors per band (whole image, one band at a time)
              pass 2: sigma_k and K_eff on a fixed global pixel grid
              pass 3: per strip: S_k for every k -> S_max, winning k, flag bits
              -> G = gaussianize(S_max, K_eff)
                    │
                    ├─ SEP (aperpy, or segment.segment) ──> segmentation map
                    │        └─ catalog.detection_columns(segmap, det) ──> det_peak, det_snr, det_template, det_flag, use_det
                    │
                    ├─ purity: DetectionImage.build(bands, negate=True, meta=data meta) -> segment -> purity table
                    │
                    └─ inject.run: add rendered sources to band windows -> rebuild G in the window with the same
                       meta -> segment -> match -> completeness
```

## Key types

```python
@dataclass(frozen=True)
class DetectConfig:
    kernel_fwhm: float = 4.0          # px; one Gaussian for every band (exact) or template (stack)
    thresh_sigma: float = 4.0         # catalog threshold on G, in sigma (~ the MINERVA release threshold on UDS)
    n_regions: int = 3                # weight regions for the noise factors
    strip_rows: int = 1024
    grid_pixels: float = 1e6          # size of the global sampling grid for sigma_k and K_eff
    use_snr: float = 5.0

@dataclass(frozen=True)
class SegmentConfig:
    minarea: int = 3
    deblend_nthresh: int = 64
    deblend_cont: float = 1e-5
    clean: bool = False
    clean_param: float = 1.0

@dataclass
class DetectionImage:
    g: np.ndarray                     # unit-normal significance (float32)
    kmax: np.ndarray                  # winning template index (int16, -1 without data)
    bits: np.ndarray                  # flag map (int32 or int64)
    bank: list[Template]
    sigmas: np.ndarray                # smoothed noise of each template
    k_eff: float
    thresh_sigma: float               # catalog threshold on G
    thresh_flag: float                # single-template threshold on S_k
    noise_factors: dict[str, ...]     # per band, for the negated build and injections
```

Public API (sketch):

```python
import onecat as oc

bands = oc.Bands.from_fits({"f444w": ("f444w_sci.fits", "f444w_wht.fits"), ...})   # or Bands.from_arrays
bank = oc.default_bank(bands.names)
det = oc.DetectionImage.build(bands, bank, oc.DetectConfig())
seg = oc.segment(det.g, det.thresh_sigma, oc.SegmentConfig(backend="sep"))
cat = oc.detection_catalog(seg, det, wcs=bands.wcs)
oc.write_detection(det, seg, cat, "out/uds")                 # G, template, flag map, segmap, catalog

neg = oc.DetectionImage.build(bands, bank, cfg, negate=True, like=det)
table = oc.purity_table(cat, oc.detection_catalog(oc.segment(neg.g, det.thresh_sigma), neg), area=bands.area)
t = oc.threshold_for_purity(table, max_false=0.1)
```

## Decisions

- **Strips always.** The full-mosaic path (F12) is the only path; tests check that the strip size does not change
  the result (V3).
- **det_template and det_snr at the peak pixel** of the segment in G (the pixel that made the detection), not at the
  centroid.
- **Segmentation** is SEP's, in aperpy; onecat repeats the same call (no filter, threshold on G in σ) only for its
  simulations and the purity test.
- **Negated and injection builds reuse the data's meta** (noise factors, sigma_k, K_eff, thresholds), so they are
  the same detection experiment with only the science pixels changed.
- **Injection windows**: the rebuild in a window is exact because every S_k is linear; the window has a margin of the
  kernel half-width plus the source extent.
- **Renderer**: onecat's own unit-total Sersic renderer with the interface of ABC-Kron's `render_source`
  (`psf, shape, x, y, re_pix, n, q, theta`), so the two can later merge into one injection package.
- **aperpy drop-in**: onecat writes G at aperpy's detection-image path with the threshold in its header; aperpy's
  SEP call runs on it without a filter and `onecat.detection_columns` adds the det_* columns (A1-A3).
- **Exact filter is the default** (`DetectConfig.filter="exact"`, `null="mc"`, `combine="union"`; decision
  2026-12-13). Native bands, each with its own kernel (no PSF matching), the maximum-likelihood flux, the weighted
  and Bayesian combinations and a G scale from the null distribution. `onecat.STACK` keeps the stack filter on
  PSF-matched bands. Band correlations (`corr=`) are off by default: their cause and stability are under study
  (studies/detection/sim/noise_diag).
- **Noise of the exact filter is derived in the library** (`noise="rms_corr"`, 2026-12-13): weight-map rms × empty-sky
  factor per weight region × κ of the pixel correlations for the band's kernel. No noise step lives in a driver
  script.
- **No critical step in a driver script** (2026-12-13): noise (empty-sky factors, pixel autocorrelation, κ), PSF
  matching (`onecat.psfmatch`), the section cache (`onecat.section`), correlated mock noise, thresholds and the
  detection-strategy test (`onecat.strategy`) are library code with tests. A run is one TOML file in
  `examples/detection_strategies/configs`; the run directory records the onecat commit. The script of v01–v23
  (`studies/detection/sim/maxmatched_injection.py`) stays as the record of those runs.
- **Gaussian kernel of FWHM 4 px** (default, 2026-12-13; before: 3.5 px, the MINERVA release filter). The closest
  Gaussian of a NIRCam SW PSF convolved with an exponential source of r_e = 0.07" is 3.9–4.4 px; the 4 px Gaussian
  keeps 99% of that source's S/N in SW and 93–97% in LW (3.5 px: 98% and 88–94%). The aperpy adapter takes the FWHM
  from the aperpy config (`DETECTION_PARAMS['kernelfwhm']`); `--kernel-fwhm` on the command line overrides the config.
- **Flag bits at the union threshold** (2026-12-13): bit k where S_k ≥ the union's threshold on the S/N, under every
  combination, so a bit selection means the same in every run and does not depend on the prior.
- **Thresholds on G for the exact filter**: the statistic of the weighted and Bayesian combinations is not a function
  of det_snr alone, so the purity threshold of `make_catalog` is found on G (det_peak) directly.
- **Saddle-point segmentation** reimplements legacypipe's peak test (BSD-3-Clause, commit ce11c33,
  `py/legacypipe/detection.py`); on 12 random images it finds the same 575 peaks as legacypipe's own code.
- **Dependencies**: numpy, scipy, astropy, scikit-image (multi-Otsu, watershed), sep 1.4.1.

- **Detection noise per exposure region (default since 2026-12-13).** The noise of a drizzled mosaic follows the
  set of exposures that covers a pixel (program, detector, ACS chip), not its weight: UDS F250M steps by up to 40%
  between regions of the same weight. `DetectConfig.noise = "regions"` measures one factor per region of the band's
  exposure region map at the scale of its detection kernel, on the blank sky of a first pass (G > 5 grown by 5 px).
  The region maps are mophongo PSF region maps (GeoJSON, one feature per exposure set, slivers below 100 arcsec^2
  merged), rasterized onto the section by `background.rasterize_regions`: `cut_section(..., regions=...)`, the
  strategy config's `data.regions` pattern, or `Bands(regions=...)`. Bands without a map take the weight-region
  factors times kappa, with a warning. Evidence: `onecat noise-check` (`noisecheck.py`; before 2026-12-13 the study
  scripts noise_models_maps.py and pipeline_noise_check.py, in git history); on a 4k UDS section 86 false
  detections above 4 sigma against 256 for the weight regions. `region_noise_factors` also logs the background
  offset of every region (diagnostic, not subtracted) and warns on steps between regions above 0.1 sigma (the absolute
  offset depends on the source mask by about 0.1 sigma).

## Logging

`onecat.logs`, following the standing rule for reusable software: short feedback on the screen, a detailed leveled log
in a file, and a warning whenever a number does not make sense.

- **Library modules** log to `logging.getLogger(__name__)` (under `onecat`). They never add handlers or print.
- **Entry points** (the `onecat` CLI, drivers, study scripts) call `setup_logging(log_file, verbose, quiet)` once.
  The CLI takes `-v/--verbose`, `-q/--quiet` and `--log FILE`. Default log files: `<run dir>/onecat.log` (strategy)
  and `<config dir>/onecat_<nickname>.log` (aperpy).
- **Screen:** INFO by default: one line per step or result, with the key numbers, their units and the time taken
  (`step` gives the timing). `-v` adds DEBUG; `-q` shows warnings and errors only.
- **Log file:** always DEBUG and above, with time, level and module. The first lines give the code version (commit,
  `+` for a changed tree), the command, the host and the Python, numpy and astropy versions. Python warnings are
  routed to it.
- **Levels:**
  - DEBUG: per band, per region, per template; parameters and intermediate values (for example the noise factor of
    every exposure region).
  - INFO: results a reader checks (noise factors per band, kappa, thresholds, detection counts, files written).
  - WARNING: a sanity check failed but the run can go on. `check_range(log, what, value, lo, hi, why=...)` writes
    the value, the expected range and why that range is expected. `check(log, ok, msg)` covers other conditions.
  - Errors raise; nothing logs an error and continues.
- **Checks in place:**
  - kappa per band in 1.0-2.5;
  - first-pass blank sky at least 50% of the coverage;
  - exposure-region noise factors within a factor of 1.5 of their median;
  - at most 10% of the blank pixels in regions too small for their own factor;
  - median region factor against weight-region factor times kappa within 0.8-1.25;
  - background-fit residual scatter in 0.7-1.5.
- New code adds its own checks next to the numbers it produces. `tests/test_logs.py` tests the scheme.

## Tests (mapping to V*)

| Test module | Checks |
|---|---|
| test_noise.py | V1: factors recover known noise per region; equal to aperpy's numbers on a seeded mock |
| test_significance.py | V2: G unit-normal on noise, K_eff in [1, K]; gaussianize inverse and tail |
| test_detimage.py | V3: strips equal one block; V5: line and LRD sources pick their templates |
| test_catalog.py, test_select.py | V4: flags inside the catalog; det_flag equals the single-template test |
| test_purity.py | V7: negated fraction consistent with 1 on symmetric noise; falls with det_snr with sources |
| test_inject.py | V8: m50 against the matched-filter prediction; J7 pair designs |
| test_chimean.py | C1: unit scatter on noise for any number of bands; a negative source adds nothing; window equals the full image; the smoothed S/N is linear |
| test_inject_population.py | J8: packaged table sums to 1 and keeps its numbers; interpolation, draws, stack normalization |
| test_aperpy.py | V12: aperpy catalog from onecat outputs equals aperpy's own SEP run (needs aperpy installed) |
| test_uds.py (slow) | V9: reproduces maxmatched_test v11 m50 within 0.02 mag (needs the UDS section) |

## Milestones

1. Core images: `bands`, `noise`, `templates`, `stack`, `significance`, `detimage` (V1, V2, V3, V5).
2. Catalog: `segment`, `catalog`, `select`, `io` (V4, V6).
2a. aperpy drop-in: `adapters/aperpy.py`, `onecat aperpy`, the switch in aperpy's `source_extract.py` (V12), `docs/aperpy.md`.
3. Purity: negated build, `purity` (V7).
4. Injections: `inject/*`, completeness and theory check (V8); UDS validation on OzStar (V9, V10); `docs/validation.md`.
5. Phase 1b: deblending (D1) with the pair tests (J7, V7a).
