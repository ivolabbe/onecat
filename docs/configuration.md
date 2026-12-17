# Configuration

Three dataclasses hold the settings of a run; their attributes below come from the code. onecat's own config file
(`onecat run`, a TOML file) sets them directly, one section each. On the command line the main ones are also options
of `onecat aperpy`; with aperpy, `DETECTION_PARAMS` sets the kernel and SEP's settings, and the detection group's
`onecat_*` keys set the rest ([onecat with aperpy](aperpy.md)).

## The run config

`onecat run <config.toml>`; paths are relative to the file. Unknown keys are an error; a setting not given keeps its
default. TOML has no null: `"off"` stands for None (for example `ring_snr = "off"`: the detection segments).

```toml
name = "uds_lw_1k"                      # G is <out>/<name>.fits; _segmap, _objects, _cat, _purity.ecsv next to it
out = "work/onecat"
bank = "sed"                            # "sed": the SED template bank over the bands; "flat": one flat f_nu template
cache = "work/section"                  # optional: the section cache (default <out>/section)

[data]
sci = "data/uds_{band}_sci.fits"        # patterns with {band}, and {key} when bands is a table
wht = "data/uds_{band}_wht.fits"
bands = ["f277w", "f356w", "f444w"]     # or a table: f277w = "f277w-clear"
regions = "data/regions/{band}_regions.geojson"   # exposure overlap regions; "auto": from <root>_wcs.csv; omit: none
region = [13500, 13500, 2048, 2048]     # optional: x0, y0, width, height of a section

[detect]                                # DetectConfig
kernel_fwhm = 3.5

[segment]                               # SegmentConfig
ring_snr = 3.0

[catalog]                               # CatalogConfig
p_astro = 0.8
```

::: onecat.run.RunConfig
    options:
      show_root_heading: false
      show_root_toc_entry: false

## Environment

## Environment

| variable | effect |
|---|---|
| `ONECAT_THREADS` | threads on strips, regions and templates |
| `ONECAT_BAND_THREADS` | whole bands at once |
| `ONECAT_MEMORY_GB` | the memory limit that sets the bands at once |

Defaults and their effect: [Speed and memory](performance.md).

## DetectConfig

::: onecat.config.DetectConfig
    options:
      show_root_heading: false
      show_root_toc_entry: false

## SegmentConfig

::: onecat.config.SegmentConfig
    options:
      show_root_heading: false
      show_root_toc_entry: false

## CatalogConfig

::: onecat.pipeline.CatalogConfig
    options:
      show_root_heading: false
      show_root_toc_entry: false
