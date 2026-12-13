"""Section caches of the UDS mosaics in the injection driver's format (<cache>/section/<band>_sci.npy, _wht.npy: the
background-subtracted science and the weight of one square region, rows y0..y0+n, columns x0..x0+n, 0-based).

Every mosaic is decompressed once and cut into all requested sections. Bands without any coverage in a section are
written all the same (zero weight), so the driver's band list decides what is used.
Usage: python cut_section.py <mosaic dir> <bands, comma list> <n workers> <cache dir>:<x0>,<y0>,<n> [<cache dir>:<x0>,<y0>,<n> ...]"""
import logging
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from astropy.io import fits

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("cut_section")
MOS = Path(sys.argv[1])
BANDS = sys.argv[2].split(",")
WORKERS = int(sys.argv[3])
SECTIONS = [(Path(s.split(":")[0]), *(int(v) for v in s.split(":")[1].split(","))) for s in sys.argv[4:]]


def mosaic(band: str, kind: str) -> Path:
    found = sorted(MOS.glob(f"*-40mas-{band}*_drc_{kind}.fits*")) or sorted(MOS.glob(f"*-40mas-*{band}_drc_{kind}.fits*"))
    if not found:
        raise FileNotFoundError(f"no {kind} mosaic for {band} in {MOS}")
    return found[0]


def cut(job: tuple[str, str]) -> str:
    band, kind = job
    t0 = time.time()
    f = mosaic(band, kind)
    data = fits.getdata(f)
    for cache, x0, y0, n in SECTIONS:
        out = cache / "section" / f"{band}_{'sci' if kind == 'sci_bkgsub' else 'wht'}.npy"
        np.save(out, np.ascontiguousarray(data[y0:y0 + n, x0:x0 + n]))
    return f"{band} {kind}: {f.name} ({time.time() - t0:.0f} s)"


if __name__ == "__main__":
    for cache, *_ in SECTIONS:
        (cache / "section").mkdir(parents=True, exist_ok=True)
    with Pool(WORKERS) as pool:
        for msg in pool.imap_unordered(cut, [(b, k) for b in BANDS for k in ("sci_bkgsub", "wht")]):
            log.info(msg)
