"""onecat on 1024 x 1024 px of MINERVA-UDS in F277W, F356W and F444W, two ways, and a check that they agree:

    standalone   onecat run onecat.toml: onecat's own config; G, purity threshold, segmentation map, catalog
    aperpy       aperpy with detection method 'onecat' (config/config.py): convolve_images.py, build_detection.py
                 (which calls onecat with the same settings), source_extract.py on onecat's segmentation,
                 combine_catalogs_kronlike.py

usage: python run.py [standalone|aperpy|both] [--data DIR] [--work DIR] [--sfd DIR]

Needs the data (make_data.py; default data/ next to this script), onecat, and for the aperpy way an aperpy checkout
with src/onecat_detection.py in APERPY (default ~/code/aperpy) and aperpy's requirements. Upstream aperpy's combine step
opens the SFD dust maps: give their directory with --sfd (or SFD_DIR); no Milky Way correction is applied.
"""
from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

HERE = Path(__file__).resolve().parent
APERPY = Path(os.environ.get("APERPY", Path.home() / "code" / "aperpy"))
BANDS = ["f277w", "f356w", "f444w"]
THREADS = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "ONECAT_THREADS": "4"}
log = logging.getLogger("uds-lw-1k")


def step(cmd: list[str], env: dict[str, str], logfile: Path) -> None:
    t = time.time()
    with open(logfile, "w") as f:
        r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=False)
    if r.returncode:
        raise SystemExit(f"{' '.join(cmd[1:4])} failed (exit {r.returncode}): see {logfile}")
    log.info("%s: %.0f s", Path(cmd[1]).name if cmd[1] != "-m" else " ".join(cmd[2:4]), time.time() - t)


def standalone(data: Path, work: Path) -> Path:
    """onecat run on onecat.toml, its data and work directories replaced by --data and --work."""
    text = (HERE / "onecat.toml").read_text().replace('"data/', f'"{data}/').replace('"work/onecat"',
                                                                                     f'"{work / "onecat"}"')
    (work / "onecat").mkdir(parents=True, exist_ok=True)
    cfg = work / "onecat" / "onecat.toml"
    cfg.write_text(text)
    step([sys.executable, "-m", "onecat.cli", "run", str(cfg), "-q"], os.environ | THREADS, work / "log_standalone.txt")
    return work / "onecat" / "uds_lw_1k.fits"


def aperpy(data: Path, work: Path, sfd: Path | None) -> Path:
    """aperpy with detection method 'onecat': kernels from the PSFs, PSF matching, detection (onecat), photometry."""
    spec = importlib.util.spec_from_file_location("onecat_e2e_run", HERE.parent / "end_to_end" / "run.py")
    e2e = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e2e)
    out = work / "aperpy"
    for d in ("output", "kernels", "catalogs/LW_onecat"):
        (out / d).mkdir(parents=True, exist_ok=True)
    regions = out / "catalogs" / "LW_onecat" / "regions"    # where onecat looks for the region maps ('auto')
    if not regions.exists():
        regions.symlink_to(data / "regions")
    env = os.environ | THREADS | {"UDS_LW_DATA": str(data), "UDS_LW_WORK": str(out), "APERPY": str(APERPY),
                                  "SFD_DIR": str(sfd or os.environ.get("SFD_DIR", ""))}
    cfg = str(HERE / "config")
    run = lambda script, *args: [sys.executable, str(APERPY / "src" / script), cfg, *args]
    e2e.kernels(data, out, BANDS)
    step(run("convolve_images.py", "f444w"), env, work / "log_aperpy_1_convolve.txt")
    step(run("build_detection.py", "LW"), env, work / "log_aperpy_2_detect.txt")       # calls onecat
    step(run("source_extract.py", "LW", "f444w"), env, work / "log_aperpy_3_extract.txt")
    step(run("combine_catalogs_kronlike.py", "LW", "f444w"), env, work / "log_aperpy_4_combine.txt")
    return out / "catalogs" / "LW_onecat" / "LW_onecat.fits"


def same(a: Path, b: Path) -> bool:
    """FITS image or table a equals b (every pixel, every column)."""
    try:
        ta, tb = Table.read(a), Table.read(b)
        return ta.colnames == tb.colnames and len(ta) == len(tb) and all(
            np.array_equal(np.asarray(ta[c]), np.asarray(tb[c]), equal_nan=np.asarray(ta[c]).dtype.kind == "f")
            for c in ta.colnames)
    except (ValueError, TypeError):
        x, y = fits.getdata(a), fits.getdata(b)
        return np.array_equal(x, y, equal_nan=x.dtype.kind == "f")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("way", nargs="?", default="both", choices=("standalone", "aperpy", "both"))
    ap.add_argument("--data", type=Path, default=HERE / "data", help="make_data.py's output (default data/)")
    ap.add_argument("--work", type=Path, default=HERE / "work", help="output directory (default work/)")
    ap.add_argument("--sfd", type=Path, help="SFD dust maps (SFD_dust_4096_{ngp,sgp}.fits), for upstream aperpy")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    data, work = args.data.resolve(), args.work.resolve()
    if not all((data / f"uds_{b}_sci.fits").exists() for b in BANDS):
        raise SystemExit(f"{data}: no uds_<band>_sci.fits; make the data with make_data.py")
    if args.way in ("aperpy", "both") and not (APERPY / "src" / "onecat_detection.py").exists():
        raise SystemExit(f"{APERPY}: no src/onecat_detection.py; set APERPY to an aperpy with detection method 'onecat'")
    paths = {}
    if args.way in ("standalone", "both"):
        paths["standalone"] = standalone(data, work)
    if args.way in ("aperpy", "both"):
        paths["aperpy"] = aperpy(data, work, args.sfd)
    for way, g in paths.items():
        cat = Table.read(str(g).replace(".fits", "_cat.fits"))
        log.info("%s: %d detections at %.3f sigma on G (%s)", way, len(cat), fits.getheader(g)["DETTHR"], g.parent)
    if len(paths) == 2:
        a, b = paths["standalone"], paths["aperpy"]
        diff = [ext for ext in (".fits", "_segmap.fits", "_objects.fits", "_cat.fits")
                if not same(Path(str(a).replace(".fits", ext)), Path(str(b).replace(".fits", ext)))]
        log.info("standalone vs aperpy: G, segmentation map, objects and catalog %s",
                 "identical" if not diff else "DIFFER in " + ", ".join(diff))
        if diff:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
