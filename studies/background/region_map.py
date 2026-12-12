"""mophongo PSF region map of a mosaic from the WCS of its exposures (grizli *_wcs.csv): every distinct set of
overlapping exposures is one region. Needs mophongo (its own environment).
Usage: <mophongo python> region_map.py <wcs.csv> <out.geojson>"""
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
rmap = PSFRegionMap.from_footprints(footprints, name=csv.split("-")[-2].upper() if "-" in csv else "band")
reg = rmap.regions
n_frames = np.array([len(f) for f in reg["frame_list"]])
log.info("%d regions (%.0f s); exposures per region: min %d, median %d, max %d; columns %s", len(reg), time.time() - t0,
         n_frames.min(), np.median(n_frames), n_frames.max(), list(reg.columns))
rmap.to_file(out)
log.info("wrote %s", out)
