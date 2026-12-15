"""Gaia stars of the field for aperpy's combine_catalogs_kronlike.py (GAIA_USE, FN_REGMASK 'AUTO'), fetched once on a
node with internet (the OzStar login node) into <DIR_OUTPUT>/gaia.fits, where aperpy reads it: compute nodes have no
internet. The query is aperpy's own (combine_catalogs_kronlike.py, "GAIA selection").

    python fetch_gaia.py <config dir>
"""
import os
import sys

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astroquery.gaia import Gaia

sys.path.insert(0, sys.argv[1])
from config import DEC_RANGE, DIR_OUTPUT, GAIA_ROW_LIMIT, RA_RANGE

out = os.path.join(DIR_OUTPUT, "gaia.fits")
if os.path.exists(out):
    sys.exit(f"{out} exists")
Gaia.ROW_LIMIT = GAIA_ROW_LIMIT
coord = SkyCoord(ra=np.mean(RA_RANGE) * u.deg, dec=np.mean(DEC_RANGE) * u.deg, frame="icrs")
radius = u.Quantity(np.hypot((RA_RANGE[1] - RA_RANGE[0]) / 2, (DEC_RANGE[1] - DEC_RANGE[0]) / 2), u.deg)
gaia = Gaia.cone_search_async(coord, radius=radius).get_results()
tab = Table(gaia)["solution_id", "source_id", "ra", "dec", "ref_epoch", "pmra", "pmdec", "phot_g_mean_mag"]
tab.write(out, format="fits", overwrite=True)
print(f"wrote {out}: {len(tab)} Gaia sources within {radius.to(u.arcmin):.1f} of {coord.to_string('decimal')}"
      f" (row limit {GAIA_ROW_LIMIT})")
