# MINERVA-UDS with onecat (OzStar)

aperpy config for the MINERVA-UDS n3.0 mosaics (24 ACS + NIRCam bands, 40 mas) with onecat detection and ABC-Kron
totals: `config.py` (aperpy's MINERVA-UDS config with the onecat changes marked `# onecat:`).

Needs: aperpy branch `feat/onecat-detection` (`APERPY`), onecat branch `wren` and ABC-Kron branch `onecat-injection`
installed in the Python environment.

```bash
bash prep_uds.sh                                         # links mosaics and PSFs into the run directory
python $APERPY/src/make_psfs.py   $PWD                   # matching kernels to F444W from the linked PSFs
python $APERPY/src/convolve_images.py $PWD f444w         # PSF-matched bands
python $APERPY/src/build_detection.py $PWD ACS+WEBB      # onecat: G, threshold, SEP, segmap, bit map, catalog
python $APERPY/src/source_extract.py  $PWD ACS+WEBB f444w
python $APERPY/src/combine_catalogs_kronlike.py $PWD ACS+WEBB f444w
python $APERPY/src/make_supercatalog.py $PWD ACS+WEBB f444w   # + ABC-Kron (USE_ABCKRON = True)
```

Writes to `$UDS_RUNS/UDS/onecat-v01/` (default `/fred/oz030/ilabbe/minerva/UDS/onecat-v01/`): onecat's products in
`catalogs/ACS+WEBB_onecat/` (detection image, `_segmap`, `_flags`, `_objects`, `_cat`, `_purity`), aperpy's catalogs
in `catalogs/ACS+WEBB_onecat/f444w/`. Run the heavy steps as SLURM jobs, not on a login node.

Not yet run end to end on UDS; the onecat example `examples/end_to_end` runs the same chain on a mock field.
