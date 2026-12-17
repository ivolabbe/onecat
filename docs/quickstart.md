# Quick start

Three ways to run onecat: from Python, from the command line on an aperpy configuration, or from inside an aperpy run.
All three need the same inputs.

## Inputs

For each band, on one pixel grid:

- a background-subtracted science image, and
- its weight map (inverse variance).

The bands keep their own resolution: the default (exact) filter needs no PSF-matched images. For the noise per
exposure overlap region, each band also needs a region map. onecat builds it with regionmap from the exposure table
that grizli writes next to a mosaic (`<root>_wcs.csv`). Without a region map a band is one region.

## From Python

```python
import onecat as oc

files = {"f277w": ("uds_f277w_sci.fits", "uds_f277w_wht.fits"),
         "f356w": ("uds_f356w_sci.fits", "uds_f356w_wht.fits"),
         "f444w": ("uds_f444w_sci.fits", "uds_f444w_wht.fits")}
bands = oc.Bands.from_fits(files).remove_bad_pixels()          # memory-mapped; bad native pixels left out
bank = oc.default_bank(bands.names)                             # the SED template bank

run = oc.make_catalog(bands, bank, oc.DetectConfig(), oc.SegmentConfig(), oc.CatalogConfig(),
                      path="uds_onecat.fits")                   # G, threshold, SEP, catalog, all written
print(len(run.catalog), run.det.thresh_sigma)                   # sources and the threshold on G (sigma)
```

With region maps, built once from each mosaic's exposure table and kept in `out/regions/`:

```python
from pathlib import Path

from onecat.noisemaps import load_bands

bands, header = load_bands(files, {b: b for b in files}, "auto", out=Path("out"))
```

`make_catalog` returns the detection image (`run.det`), the segmentation map, the catalog and the purity table; with
`path` it writes them next to `uds_onecat.fits` ([Outputs](outputs.md)).

The steps one by one:

```python
det = oc.DetectionImage.build(bands, bank)                      # G at DetectConfig.thresh_sigma
seg = oc.segment(det.g, det.thresh_sigma, oc.SegmentConfig())   # SEP on G, no filter
cols = oc.detection_columns(seg.segmap, det, minarea=3)        # det_peak, det_snr, det_template, det_flag, use_det
oc.write_detection(det, "uds_onecat.fits")                      # G, template map, flag map, meta
```

## From the command line, with onecat's own config

A TOML file names the images and holds one section per settings class ([Configuration](configuration.md)):

```bash
onecat run examples/uds_lw_1k/onecat.toml        # writes <out>/<name>.fits (G) and its segmap, objects, catalog
```

[`examples/uds_lw_1k`](https://github.com/ivolabbe/onecat/tree/main/examples/uds_lw_1k) runs it on 1024 x 1024 px
of MINERVA-UDS in F277W, F356W and F444W, and checks that aperpy's call of onecat writes the same detection.

## From the command line, on an aperpy configuration

onecat reads an aperpy `config.py` (read-only): the bands of a detection group, their science and weight images, the
output directory and `DETECTION_PARAMS`.

```bash
onecat aperpy path/to/config_dir ACS+WEBB                        # writes catalogs/ACS+WEBB_onecat/
onecat aperpy path/to/config_dir ACS+WEBB --bank jwst_flat       # the JWST bands, one flat f_nu template
onecat aperpy path/to/config_dir ACS+WEBB --region 13500 13500 2048 2048   # a 2048 px section, to check first
onecat noise-qa path/to/config_dir ACS+WEBB                      # the noise QA of that detection, afterwards
```

## Inside an aperpy run

In the aperpy configuration:

```python
DETECTION_GROUPS['ACS+WEBB']['method'] = 'onecat'
DETECTION_GROUPS['ACS+WEBB']['onecat_bank'] = 'jwst_flat'      # optional; default 'sed'
```

Then run aperpy as usual. `build_detection.py` calls onecat, and `source_extract.py` measures on onecat's segmentation.
[onecat with aperpy](aperpy.md) has the details and a worked example.

## Logs

The command line writes a log file at DEBUG level next to the configuration (or at `--log`), and short INFO lines on
the screen. Its first lines record the onecat version, the command, the host and the package versions
([Checks, logs and QA](qa.md)).
