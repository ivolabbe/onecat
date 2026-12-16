# onecat

*One catalog is all you need.*

onecat makes one detection image, one segmentation map and one catalog from a set of images in many bands. It is
built for deep multi-band surveys such as MINERVA and UNCOVER with JWST/NIRCam, where every band has its own depth,
PSF and set of overlapping exposures.

![One catalog, samples selected after the fact by their SED bits, and one simulation per sample](img/select_after_the_fact.png)

## What onecat does

- **Matched filters per band.** Each band is filtered with its own kernel on its native pixels, without PSF matching,
  and the bands are combined for each SED template of a bank (the exact filter of Lang & Hogg 2026, AJ 171, 231).
- **Noise and background per exposure overlap region.** In every band onecat measures the true noise and the residual
  sky in each set of overlapping exposures (region maps from
  [regionmap](https://github.com/ivolabbe/regionmap)), rescales the weight map and subtracts the sky before detection.
- **A significance image G that is unit normal on noise.** The combined statistic is mapped to Gaussian sigma through
  its distribution on simulated noise, so a threshold on G means the same everywhere in the mosaic.
- **A threshold from the data.** The catalog threshold is set from the negated data: the faintest detections are real
  with probability p_astro (0.8 by default).
- **One SEP run.** SEP segments G once with the deblending settings of the survey (for MINERVA, aperpy's
  `DETECTION_PARAMS`); onecat writes the segmentation map, SEP's objects, a per-template bit map and a catalog with
  its detection columns.
- **Photometry elsewhere.** Total fluxes and colors stay in [aperpy](https://github.com/astrowhit/aperpy) and
  ABC-Kron, which read onecat's products. onecat can also write aperpy's Kron image.

![Exposure overlap regions of F250M on a UDS section and onecat's noise factor in each](img/uds_regions_f250m.png)

*Left: the 16 exposure overlap regions of F250M in a 2048 px section of MINERVA-UDS (regionmap). Right: the noise
onecat measures in each region, as a factor on the weight-map rms (1.18 to 1.73).*

## Where to start

| | |
|---|---|
| [Install](install.md) | from the repository |
| [Quick start](quickstart.md) | Python, the command line, and inside an aperpy run |
| [How onecat works](how-it-works.md) | the steps from images to catalog |
| [onecat with aperpy](aperpy.md) | the two ways to run them together |
| [Outputs](outputs.md) | every file and column |
| [Speed and memory](performance.md) | threads, memory, cost against aperpy |
| [Command line](cli.md), [Configuration](configuration.md), [Python API](api.md) | reference |

An overview of onecat's components: <https://claude.ai/artifact/9xoqKNV9oDyAu1pyy7oGaT>. The data flow of onecat,
aperpy and ABC-Kron as one page: [manual/index.html](manual/index.html).

## Citing

The matched-filter detection follows Lang & Hogg (2026), "Principled Point-source Detection in Collections of
Astronomical Images", AJ 171, 231, doi:[10.3847/1538-3881/ae4505](https://doi.org/10.3847/1538-3881/ae4505).

onecat is MIT licensed. Source: <https://github.com/ivolabbe/onecat>.
