# Checks, logs and QA

## Logs

onecat's command line writes two streams:

- **screen** (INFO): one line per step or result, with the key numbers and the time taken; warnings and errors carry
  their level. `-v` adds the DEBUG lines, `-q` shows warnings only.
- **log file** (always DEBUG): time, level and module on every line. Default `<config dir>/onecat_<group>.log`, or
  `--log FILE`. Its first lines record the onecat version and commit, the command, the host and the versions of
  Python, numpy and astropy; Python warnings go to the same file.

In a copy of onecat without git (for example on a cluster), the commit comes from `src/CODE_VERSION`; write it when
you copy the code (`git rev-parse --short HEAD > src/CODE_VERSION`).

A MINERVA-UDS run of 19 bands writes about 15 000 lines: every overlap region of every band (its blank pixels, noise
factor and sky offset), the band summaries, and warnings that name the region and the value.

**Warnings** mean that a check failed and the run went on. The message names the value, the expected range and why
that range is expected. Examples:

```text
WARNING onecat.detimage: first-pass G: width on blank sky = 1.16 outside the expected 0.9-1.15 (its bands are normalized at the kernel scale; faint sources widen it by a few percent)
WARNING onecat.noise: background steps between exposure regions above 0.10 sigma (offset of all blank pixels -0.011; regions {2: -0.127, 297: -0.128}): ...
WARNING noise QA: no data in f430m: left out
```

Errors stop the run.

## Noise QA

The noise QA shows how well the noise model works: per band, for the stack of all bands and for G, the width and the
offset of the matched-filter S/N on blank sky, per overlap region and per 128 px tile, before and after the model.
After the model each is about 1 (width) and 0 (offset) to within its statistical error.

```bash
onecat noise-qa <aperpy config dir> ACS+WEBB                 # the whole mosaic (default --mode full)
onecat noise-qa <aperpy config dir> ACS+WEBB --mode sample   # two 4096 px windows with the most overlap regions
onecat aperpy <aperpy config dir> ACS+WEBB --noise-qa sample # in the run itself (default off)
```

It writes `<name>_noise_qa/`:

| file | content |
|---|---|
| `noise_qa_maps.png` | per band: noise factor per region, sky per region, width and offset per tile |
| `noise_qa_wht.png` | width and offset against the weight, before and after the model |
| `noise_qa.ecsv` | one row per region and per tile per band, with the statistical errors |
| `noise_qa.json` | summaries per band, the stack and G |

The QA reads only G, its meta and the bands, so it can run after the detection in a job of its own, and gives the same
result as in the run. It leaves out a band with no data in the image (for example a band that misses a section).

![noise QA of a UDS section](img/uds_regions_f250m.png)

## Intermediate images

`--debug-products` writes the images between the steps into `<name>_debug/`: G of the negated data, G's blank-sky
mask, and per band the matched-filter S/N after the noise model, the noise factor and the subtracted sky. They allow
any check after the run without running it again.

## Noise maps for other packages

`onecat noise-maps` writes onecat's noise model as images: per band the sky-subtracted science and the calibrated
weight or rms at the pixel and the kernel scale, and the region table. mophongo and other codes can use them as their
weights.

```bash
onecat noise-maps <aperpy config dir> ACS+WEBB --products sci wht_kernel
```

## Comparing noise models

`onecat noise-check` measures the noise width and the background offset per overlap region for every noise model
(`weight`, `classes`, `overlap_regions`, `aperpy`), per band and in the detection image, on a section or a mock
(`examples/noise_check`).

## Before the full mosaic

Run a section first:

```bash
onecat aperpy <aperpy config dir> ACS+WEBB --region 13500 13500 2048 2048 --total-image --noise-qa full
```

It writes into `DIR_CATALOGS/<group>_onecat_x13500_y13500_2048x2048/` in about a minute and shows the threshold, the
number of sources, the noise QA and the flux stack of that section.
