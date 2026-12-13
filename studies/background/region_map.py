"""mophongo PSF region map of a mosaic from the WCS of its exposures (grizli *_wcs.csv): every distinct set of
overlapping exposures is one region. Needs mophongo (its own environment).
Usage: <mophongo python> region_map.py <wcs.csv> <out.geojson> [<mosaic fits> <x0> <y0> <n>: only exposures touching that section
       [<min area arcsec^2>: regions below it merge into their neighbor; mophongo's default 100]]
Needs mophongo with the iterative sliver merge (2026-12-13); before it, one pass left most slivers small."""
import logging
import sys
import time

import numpy as np
from mophongo.psf import DrizzlePSF
from mophongo.psf_map import PSFRegionMap

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("region_map")
csv, out = sys.argv[1], sys.argv[2]
t0 = time.time()
keys, wcs, footprints, hdrs = DrizzlePSF.read_wcs_csv(csv.replace("_wcs.csv", "_drc_sci.fits"), csv_file=csv)
log.info("%d exposures (%.0f s)", len(keys), time.time() - t0)
if len(sys.argv) > 6:                                            # only the exposures that touch a section of the mosaic
    from astropy.io import fits
    from astropy.wcs import WCS
    from shapely.geometry import Polygon
    mos = WCS(fits.getheader(sys.argv[3]))
    x0, y0, n = (int(v) for v in sys.argv[4:7])
    box = Polygon(np.column_stack(mos.all_pix2world([x0, x0 + n, x0 + n, x0], [y0, y0, y0 + n, y0 + n], 0))).buffer(5 / 3600)
    footprints = {k: f for k, f in footprints.items() if f.intersects(box)}
    log.info("%d exposures touch the section (%d, %d, %d)", len(footprints), x0, y0, n)
area_min = float(sys.argv[7]) if len(sys.argv) > 7 else 100.0  # arcsec^2; 2000 px at 40 mas = 3.2 arcsec^2
rmap = PSFRegionMap.from_footprints(footprints, area_factor=area_min, name=csv.split("-")[-2].upper() if "-" in csv else "band")
log.info("regions below %.1f arcsec^2 merged into their neighbors", area_min)
reg = rmap.regions
n_frames = np.array([len(f) for f in reg["frame_list"]])
log.info("%d regions (%.0f s); exposures per region: min %d, median %d, max %d; columns %s", len(reg), time.time() - t0,
         n_frames.min(), np.median(n_frames), n_frames.max(), list(reg.columns))
rmap.to_file(out)
log.info("wrote %s", out)
