"""The spectroscopic redshifts of aperpy's ZSPEC match, from the MINERVA-UDS n3.0_v1.3 SUPER catalog's z_spec column
(archival: 3D-HST, MOSDEF Z_QUAL > 4, DJA NIRSpec v4.4 grade 3), at the v1.3 positions. No separate z_spec table was
released; this reuses the one inside the catalog.

usage: python zspec_v1p3.py RELEASE_V1P3_DIR    (writes <dir>/uds_zspec_v1.3.fits: id_v1p3, ra, dec, z, use)
"""
from __future__ import annotations

import logging
import sys

import numpy as np
from astropy.table import Table

log = logging.getLogger("zspec_v1p3")


def main(release: str) -> None:
    src = f"{release}/MINERVA-UDS_n3.0_v1.3_ACS+WEBB_Kf444w_SUPER_CATALOG.fits"
    t = Table.read(src)
    z = np.ma.filled(np.ma.asarray(t["z_spec"], dtype=float), np.nan)
    ok = np.isfinite(z) & (z > 0)
    out = Table({"id_v1p3": np.asarray(t["id"])[ok], "ra": np.asarray(t["ra"], float)[ok],
                 "dec": np.asarray(t["dec"], float)[ok], "z": z[ok], "use": np.ones(ok.sum(), dtype=int)})
    out.meta["COMMENT"] = ["z_spec of the MINERVA-UDS n3.0_v1.3 SUPER catalog (archival: 3D-HST, MOSDEF Z_QUAL>4,",
                           "DJA NIRSpec v4.4 grade 3) at the v1.3 positions, for the ZSPEC match of aperpy combine."]
    out.meta["SOURCE"] = src.split("/")[-1]
    out.write(f"{release}/uds_zspec_v1.3.fits", overwrite=False)
    log.info("%d of %d sources with z_spec (z %.3f to %.3f) into %s/uds_zspec_v1.3.fits", ok.sum(), len(t),
             z[ok].min(), z[ok].max(), release)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main(sys.argv[1])
