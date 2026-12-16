# Configuration

Three dataclasses hold the settings of a run; their attributes below come from the code. On the command line the
main ones are options of `onecat aperpy`; with aperpy, `DETECTION_PARAMS` sets the kernel and SEP's settings, and the
detection group's `onecat_*` keys set the rest ([onecat with aperpy](aperpy.md)).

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
