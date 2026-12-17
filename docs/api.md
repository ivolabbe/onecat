# Python API

The main entry points, from their docstrings. `import onecat as oc` exposes most of them at the top level
(`oc.Bands`, `oc.make_catalog`, `oc.DetectionImage`, ...).

## Run

::: onecat.run.run

::: onecat.pipeline.make_catalog

::: onecat.pipeline.CatalogRun

::: onecat.pipeline.purity_threshold

## Bands

::: onecat.bands.Bands
    options:
      members: [from_fits, from_arrays, remove_bad_pixels, read_band, read_rows, window, coverage, region_window, shape, npix]

## Detection image

::: onecat.detimage.DetectionImage
    options:
      members: [build, pixel_noise, template_image]

::: onecat.io.write_detection

::: onecat.io.read_detection

## Templates

::: onecat.templates.Template

::: onecat.templates.default_bank

::: onecat.templates.covered_bank

::: onecat.templates.with_priors

## Segmentation and catalog

::: onecat.segment.segment

::: onecat.catalog.detection_columns

## Purity

::: onecat.purity.pastro

::: onecat.purity.threshold_for_pastro

::: onecat.purity.purity_table

## Noise

::: onecat.noise.NoiseFactors

::: onecat.noise.blank_sky

::: onecat.noise.lower_half_sigma

::: onecat.noise.rescaled_rms

::: onecat.noisemaps.load_bands

## aperpy

::: onecat.adapters.aperpy.build

::: onecat.adapters.aperpy.noise_qa

::: onecat.adapters.aperpy.write_kron_image

::: onecat.adapters.aperpy.group_bank

## QA and debug products

::: onecat.noiseqa.detection_qa

::: onecat.debug.write_debug_products

## Totals

::: onecat.totals.total_image

::: onecat.totals.write_total_image

## Threads and memory

::: onecat.parallel
    options:
      members: [n_threads, n_band_threads, memory_limit, bands_that_fit, describe, thread_map]

## Logging

::: onecat.logs.setup_logging
