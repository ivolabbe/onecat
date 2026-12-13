# UDS band coverage and the default simulation regions

Default regions from 2026-12-13 (v23), both centered on image pixel (14500, 14500): small 2000 x 2000 px at
(13500, 13500), large 8192 x 8192 px at (10404, 10404). `plot_coverage.py [<dir with the npz files>]` draws them on the
band-count map (`uds_nircam_count.png`). Worst required band: small F090W 97.3%, large F435W 95.3% (64 px grid); long-wavelength
bands 100%. Every band above 10% coverage is in the band list of the simulations (Ivo, 2026-12-13): F335M and F480M
(53% of the small region, 37% of the large one) join the 19 bands of v20; injection positions need only those 19. The text below describes the v20 section and the
window pairs searched on 2026-12-12; their rectangles are no longer drawn.


Coverage of the MINERVA UDS mosaics on a 64 px grid of the 40 mas pixels (fraction of pixels with wht > 0 per block),
and the choice of the v20 injection section.

The coverage maps themselves (`coverage.npz`, 20 MB; `coverage_miri.npz`, 3 MB) are not in git: on OzStar in
$B/v20/coverage (and $B/v01/coverage.npz), on the laptop in
~/data/minerva/kron_injections/detection_strategies/v01/injection/v20/coverage. Copy them here to rerun the scripts.

Files:
- `coverage.npz`: 24 bands (ACS F435W F606W F775W F814W F850LP, 19 NIRCam), 396 x 540 blocks (y, x); written by
  maxmatched_injection.py (block_reduce of wht > 0) into its coverage cache on OzStar.
- `coverage_miri.npz`, `miri_cov.py`: MIRI v3.1 80 mas F770W F1280W F1500W F1800W on the same grid (32 px blocks).
- `section_8k.py` -> `section_8k.json`: the v20 default section, (12800, 5760), 8192 x 8192 px.
- `pairs.py` -> `pairs.json`: per NIRCam band set (19; 18 without F430M; 16 without F335M/F430M/F480M) the largest
  pair of equal, disjoint windows (aspect <= 2) in which every band of the set is >= 99% covered.
- `plot_coverage.py` -> `uds_nircam_count.png` (NIRCam bands covered per block, the window pairs, the v20 section,
  the cancelled v19 regions, the MIRI F770W footprint) and `uds_band_thumbs.png` (coverage per band).

Run (any Python with numpy and matplotlib): `python section_8k.py; python pairs.py; python plot_coverage.py`.

Results:

| NIRCam bands fully covered | largest equal pair (w x h px) | each |
|---|---|---|
| 19 | 960 x 1152 | 0.5 arcmin^2 |
| 18 (no F430M) | 1344 x 2688 | 1.6 arcmin^2 |
| 16 (no F335M, F430M, F480M) | 10496 x 5376 | 25 arcmin^2 |

v20 section (12800, 5760, 8192 x 8192): worst band F090W 97.6% (SW chip gaps), LW 99.6-100%, ACS F435W/F606W/F814W
100%, no F335M pointing inside.
