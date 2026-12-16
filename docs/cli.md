# Command line

`onecat <command> --help` prints the options of each command. Every command takes `-v` (DEBUG on the screen), `-q`
(warnings only) and `--log FILE` (the log file, always at DEBUG).

| command | does |
|---|---|
| `onecat aperpy` | the detection of an aperpy detection group: G, threshold, segmentation, catalog; optionally the Kron image, the flux stack, the noise QA, the debug products, a section |
| `onecat noise-qa` | the noise QA of a detection already written, on its own |
| `onecat bench` | times a window of the data and recommends threads, bands at once and strip rows per kind of node |
| `onecat noise-maps` | onecat's noise model as images for other packages |
| `onecat noise-check` | noise width and background offset per overlap region for every noise model |
| `onecat strategy` | the detection-strategy test of a section, from a TOML file |
| `onecat region-map` | the exposure region map (GeoJSON) of a mosaic from its exposures' WCS |
| `onecat aperpy-sync` | does an aperpy checkout still match the code onecat's noise model `aperpy` reimplements? |

The help below is generated from the installed onecat when this manual is built.

<!-- cli-help -->
