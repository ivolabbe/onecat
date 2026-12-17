"""The data of the 3-band UDS example: 1024 x 1024 px (40 mas) of the MINERVA-UDS n3.0 mosaics in F277W, F356W and
F444W, with their v1.3 empirical PSFs and onecat's exposure region maps. Run it where the mosaics are (OzStar), then
copy OUT (about 30 MB) next to this script as data/.

usage: python make_data.py OUT [--version-dir DIR] [--psfs DIR] [--region X0 Y0 W H]

Writes OUT/uds_<band>_{sci,wht}.fits (cut, WCS shifted), OUT/psfs/<band>_psf.fits and
OUT/regions/<band>_regions.geojson (exposure overlap regions in sky coordinates, from regionmap).
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "uds"))
from cut_section import cut_file

log = logging.getLogger("make_data")
BANDS = ("f277w", "f356w", "f444w")
UDS = "/fred/oz030/ilabbe/minerva/UDS/onecat-v01"            # prepared by examples/uds/prep_uds.sh
PSFS = "/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0/release_v1.3/psfs/empirical_psfs"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--version-dir", type=Path, default=Path(UDS), help="UDS run directory with external/ and the "
                    "region maps in catalogs/ACS+WEBB_onecat/regions/")
    ap.add_argument("--psfs", type=Path, default=Path(PSFS), help="directory of <band>_psf.fits")
    ap.add_argument("--region", type=int, nargs=4, default=(13500, 13500, 1024, 1024), metavar=("X0", "Y0", "W", "H"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    src, out, region = args.version_dir, args.out, tuple(args.region)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    full = fits.getdata(src / "external" / f"uds_{BANDS[0]}_sci.fits", memmap=True).shape
    for b in BANDS:
        for kind in ("sci", "wht"):
            log.info("cut %s", cut_file(src / "external" / f"uds_{b}_{kind}.fits", out / f"uds_{b}_{kind}.fits",
                                        region, full))
        for f, d in ((args.psfs / f"{b}_psf.fits", out / "psfs"),
                     (src / "catalogs" / "ACS+WEBB_onecat" / "regions" / f"{b}_regions.geojson", out / "regions")):
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, d / f.name)
    log.info("wrote %s: %d bands, section x %d, y %d, %d x %d px of a %d x %d mosaic", out, len(BANDS), *region,
             full[1], full[0])


if __name__ == "__main__":
    main()
