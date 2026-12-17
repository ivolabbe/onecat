"""Cut a section of a prepared UDS version directory (aperpy layout) into a new version directory, for a quick run of
the whole chain (onecat, aperpy's detection, photometry and combine step) on real data.

usage: python cut_section.py SRC DST X0 Y0 W H [--bands B ...] [--workers N]

SRC is a version directory prepared by prep_uds.sh (e.g. /fred/oz030/ilabbe/minerva/UDS/onecat-v01); DST gets the same
layout with every image cut to the section (x0, y0, width, height in mosaic pixels, zero-based), its WCS shifted:
    external/uds_<band>_{sci,wht}.fits, external/uds_<band>_exp.fits.gz (on a coarser grid: cut at its own scale)
    output/uds_<band>_{sci,wht}_f444w-matched.fits, output/star_masks/<PROJECT>_<DST name>_<band>_starmask_dilated.fits.gz
and links to what does not depend on the section: the PSFs, kernels and PSF star lists (intermediate/), the Gaia table
and region file (output/), and onecat's exposure region maps (catalogs/<group>_onecat/regions/*.geojson, rasterized
onto the cut images by onecat). Run aperpy in DST with run_catalog.sbatch and UDS_PREP=0 (prep_uds.sh would link the
whole mosaics back in).
"""
from __future__ import annotations

import argparse
import logging
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits

log = logging.getLogger("cut_section")


def cut_file(src: Path, dst: Path, region: tuple[int, int, int, int], full: tuple[int, int]) -> str:
    """Cut every 2D HDU of src to region, at the HDU's own scale (full mosaic shape / HDU shape), into dst."""
    x0, y0, w, h = region
    with fits.open(src) as hdul:
        out = []
        for hdu in hdul:
            if hdu.data is None or hdu.data.ndim != 2:
                out.append(hdu.copy())
                continue
            ny, nx = hdu.data.shape
            s = full[0] // ny
            if s * ny != full[0] or s * nx != full[1] or any(v % s for v in region):
                raise ValueError(f"{src}: shape {ny} x {nx} is not the mosaic's {full} over an integer factor that "
                                 f"divides the section {region}")
            header = hdu.header.copy()
            for k, v in (("CRPIX1", x0 // s), ("CRPIX2", y0 // s)):
                if k in header:
                    header[k] -= v
            data = np.ascontiguousarray(hdu.data[y0 // s:(y0 + h) // s, x0 // s:(x0 + w) // s])
            cls = fits.PrimaryHDU if isinstance(hdu, fits.PrimaryHDU) else fits.ImageHDU
            out.append(cls(data, header))
        dst.parent.mkdir(parents=True, exist_ok=True)
        fits.HDUList(out).writeto(dst, overwrite=False)
    return f"{dst.relative_to(dst.parents[1])} (scale {s})"


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        raise FileExistsError(dst)
    dst.symlink_to(src.resolve())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("region", type=int, nargs=4, metavar=("X0", "Y0", "W", "H"))
    ap.add_argument("--group", default="ACS+WEBB", help="detection group whose region maps are linked")
    ap.add_argument("--bands", nargs="+", help="only these bands (default: every band of SRC)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    src, dst, region = args.src.resolve(), args.dst.resolve(), tuple(args.region)
    held = [d for d in ("external", "output", "intermediate", "catalogs") if (dst / d).exists()]
    if held:                                            # a version directory with code/ only is fine
        raise SystemExit(f"{dst} already has {held}: give a new version directory")

    scis = sorted((src / "external").glob("uds_*_sci.fits"))
    full = fits.getdata(scis[0], memmap=True).shape
    bands = [b.lower() for b in args.bands] if args.bands else None
    keep = lambda name: bands is None or not re.search(r"(^|_)f\d{3}[a-z]{1,2}(_|\.)", name) or any(
        re.search(rf"(^|_){b}(_|\.)", name) for b in bands)          # files of no band (Gaia) always
    jobs = []                                           # (source, destination): every image cut
    for d, pattern in (("external", "uds_*_sci.fits"), ("external", "uds_*_wht.fits"), ("external", "uds_*_exp.fits.gz"),
                       ("output", "uds_*_f444w-matched.fits"), ("output/star_masks", "*_starmask_dilated.fits.gz")):
        for f in sorted((src / d).glob(pattern)):
            if keep(f.name):
                jobs.append((f, dst / d / f.name.replace(f"_{src.name}_", f"_{dst.name}_")))
    log.info("cutting %d images of %s (mosaic %d x %d) to x %d, y %d, %d x %d px into %s with %d workers", len(jobs),
             src, full[1], full[0], *region, dst, args.workers)
    with ProcessPoolExecutor(args.workers) as pool:
        for msg in pool.map(cut_file, *zip(*jobs), [region] * len(jobs), [full] * len(jobs)):
            log.info("cut %s", msg)

    links = [f for d in ("intermediate/PSF", "intermediate/kernels", "intermediate/diagnostics")
             for f in sorted((src / d).glob("*"))]
    links += [src / "output" / "gaia.fits", *sorted((src / "output" / "star_masks").glob("*.reg"))]
    links += sorted((src / "catalogs" / f"{args.group}_onecat" / "regions").glob("*_regions.geojson"))
    links = [f for f in links if keep(f.name)]
    for f in links:
        link(f, dst / f.relative_to(src))
    log.info("linked %d files (PSFs, kernels, PSF star lists, Gaia, region maps)", len(links))
    (dst / "catalogs").mkdir(exist_ok=True)


if __name__ == "__main__":
    main()
