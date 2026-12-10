"""Cut the worked example's input from the MINERVA-UDS n3.0 mosaics (OzStar): 512 x 512 px, 10 bands, sci + wht + PSF.

The cutout lies in the v15 injection section (x0 11584, y0 13952, 4096 px) where all 10 bands have data in every pixel,
closest to the section center. Usage: python cut_uds.py <mosaic dir> <psf dir> <out dir>
"""
import logging
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS

BANDS = ["f606w", "f814w", "f115w", "f150w", "f200w", "f277w", "f335m", "f356w", "f410m", "f444w"]
SIZE, X0, Y0, SEC = 512, 11584, 13952, 4096
PREFIX = "uds-grizli-v8.0-minerva-v3.0-40mas-"
log = logging.getLogger("cut")


def mosaic(d: Path, band: str, kind: str) -> Path:
    tag = band if band in ("f606w", "f814w") else f"{band}-clear"
    return d / f"{PREFIX}{tag}_drc_{kind}.fits.gz"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    mos, psfs, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    (out / "psfs").mkdir(parents=True, exist_ok=True)
    ok = None
    for b in BANDS:                                   # full coverage in the section, 32 px blocks
        w = fits.getdata(mosaic(mos, b, "wht"))[Y0:Y0 + SEC, X0:X0 + SEC]
        cov = (w > 0).reshape(SEC // 32, 32, SEC // 32, 32).all(axis=(1, 3))
        ok = cov if ok is None else ok & cov
        log.info("%s: coverage %.3f", b, cov.mean())
    n = SIZE // 32
    good = np.array([[ok[j:j + n, i:i + n].all() for i in range(ok.shape[1] - n + 1)] for j in range(ok.shape[0] - n + 1)])
    jj, ii = np.nonzero(good)
    if not len(jj):
        raise SystemExit("no 512 px window with all 10 bands in the section")
    c = (ok.shape[0] - n) / 2
    k = int(np.argmin((jj - c) ** 2 + (ii - c) ** 2))
    cx, cy = X0 + ii[k] * 32 + SIZE // 2, Y0 + jj[k] * 32 + SIZE // 2
    log.info("cutout center (x, y) = (%d, %d) in the mosaic", cx, cy)
    for b in BANDS:
        for kind, name in (("sci_bkgsub", "sci"), ("wht", "wht")):
            with fits.open(mosaic(mos, b, kind)) as h:
                cut = Cutout2D(h[0].data, (cx, cy), SIZE, wcs=WCS(h[0].header), copy=True)
                head = cut.wcs.to_header()
                for key in ("PHOTFNU", "PHOTFLAM", "PHOTPLAM", "ZP", "ABZP", "FILTER", "TELESCOP", "INSTRUME", "BUNIT"):
                    if key in h[0].header:
                        head[key] = h[0].header[key]
                head["CUTX"], head["CUTY"] = (cx, "cutout center x in the n3.0 mosaic (0-based)"), (cy, "center y")
                fits.writeto(out / f"uds_{b}_{name}.fits", cut.data.astype(np.float32), head, overwrite=True)
        psf = fits.getdata(psfs / f"{b}_psf_norm.fits").astype(np.float32)
        fits.writeto(out / "psfs" / f"{b}_psf.fits", psf / psf.sum(), overwrite=True)
        log.info("%s written", b)


if __name__ == "__main__":
    main()
