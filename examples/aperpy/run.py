"""onecat with aperpy, the two ways, on a mock field (1024 x 1024 px, ten bands, 1000 galaxies and 16 stars; the
end-to-end example's make_mock.py --size 1024):

    separate   onecat detects on its own (onecat aperpy <config> ALL); aperpy's build_detection.py finds onecat's products
               and source_extract.py measures on onecat's segmentation
    inside     aperpy's build_detection.py calls onecat itself (detection method 'onecat'); source_extract.py measures
    chi-mean   aperpy's own detection (method 'chi-mean'), for comparison

Each then runs combine_catalogs_kronlike.py. The script compares separate with inside (the same detection image,
segmentation and catalogs are expected) and draws the detections and completeness of onecat and chi-mean against the
mock's truth (figure.py) into work/detections.png.

usage: python run.py [separate|inside|chi-mean|all] [--work DIR] [--data DIR] [--p-astro P] [--sfd DIR]

Needs one Python environment with onecat and aperpy's requirements, and an aperpy checkout with src/onecat_detection.py
in APERPY (default ~/code/aperpy).
"""
from __future__ import annotations

import argparse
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
E2E = HERE.parent / "end_to_end"
APERPY = Path(os.environ.get("APERPY", Path.home() / "code" / "aperpy"))
THREADS = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "ONECAT_THREADS": "4"}
log = logging.getLogger("aperpy-example")


def step(cmd: list[str], env: dict[str, str], logfile: Path) -> None:
    t = time.time()
    with open(logfile, "w") as f:
        r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=False)
    if r.returncode:
        raise SystemExit(f"{' '.join(cmd[1:4])} failed (exit {r.returncode}): see {logfile}")
    log.info("%s: %.0f s", "onecat aperpy" if cmd[1] == "-m" else Path(cmd[1]).name, time.time() - t)


def run(mode: str, data: Path, work: Path, p_astro: float | None = None, sfd: Path | None = None) -> None:
    """One way, into work/: PSF-matching kernels and images, detection, photometry, combined catalog."""
    import importlib.util  # the end-to-end example's PSF-matching kernels

    spec = importlib.util.spec_from_file_location("onecat_e2e_run", E2E / "run.py")
    e2e = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e2e)

    for d in ("output", "kernels", "catalogs"):
        (work / d).mkdir(parents=True, exist_ok=True)
    method = "chi-mean" if mode == "chi-mean" else "onecat"
    env = os.environ | THREADS | {"ONECAT_E2E_DATA": str(data), "ONECAT_E2E_WORK": str(work), "APERPY": str(APERPY),
                                  "APERPY_EXAMPLE_METHOD": method, "APERPY_EXAMPLE_P_ASTRO": str(p_astro or ""),
                                  "APERPY_EXAMPLE_SFD": str(sfd or "")}
    cfg = str(HERE / "config")
    aperpy = lambda script, *args: [sys.executable, str(APERPY / "src" / script), cfg, *args]
    e2e.kernels(data, work, sorted({p.name.split("_")[1] for p in data.glob("uds_*_sci.fits")}))
    step(aperpy("convolve_images.py", "f444w"), env, work / "log_1_convolve.txt")
    if mode == "separate":                                    # onecat first, on its own
        step([sys.executable, "-m", "onecat.cli", "aperpy", cfg, "ALL", "--log", str(work / "onecat.log")], env,
             work / "log_2a_onecat.txt")
    step(aperpy("build_detection.py", "ALL"), env, work / "log_2_detect.txt")      # inside: calls onecat
    step(aperpy("source_extract.py", "ALL", "f444w"), env, work / "log_3_extract.txt")
    step(aperpy("combine_catalogs_kronlike.py", "ALL", "f444w"), env, work / "log_4_combine.txt")
    det = work / "catalogs" / f"ALL_{method}"
    cat = Table.read(next(det.glob("f444w/*_DET_CATALOG.fits")))
    thresh = (f"{fits.getheader(det / 'ALL_onecat.fits')['DETTHR']:.3f} sigma on G" if method == "onecat"
              else "thresh 1.2 on the chi-mean image")
    log.info("%s: %d detections at %s (%s)", mode, len(cat), thresh, det)


def compare(a: Path, b: Path) -> list[str]:
    """Files under catalogs/ that differ between two runs (FITS images and tables, every column)."""
    differ = []
    for pa in sorted((a / "catalogs").rglob("*.fits")):
        pb = b / pa.relative_to(a)
        if not pb.exists():
            differ.append(f"{pa.relative_to(a)} (missing)")
            continue
        try:
            ta, tb = Table.read(pa), Table.read(pb)
            same = ta.colnames == tb.colnames and len(ta) == len(tb) and all(
                np.array_equal(np.asarray(ta[c]), np.asarray(tb[c]), equal_nan=np.asarray(ta[c]).dtype.kind == "f")
                for c in ta.colnames)
        except (ValueError, TypeError):                       # an image
            x, y = fits.getdata(pa), fits.getdata(pb)
            same = np.array_equal(x, y, equal_nan=x.dtype.kind == "f")
        if not same:
            differ.append(str(pa.relative_to(a)))
    return differ


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", default="all", choices=("separate", "inside", "chi-mean", "all"))
    ap.add_argument("--work", type=Path, default=HERE / "work", help="output directory (default work/)")
    ap.add_argument("--data", type=Path, default=HERE / "mock_data", help="input cutout (default: the mock, made once)")
    ap.add_argument("--p-astro", type=float, help="onecat's purity of the faintest detections (default 0.8)")
    ap.add_argument("--sfd", type=Path, help="SFD dust maps (SFD_dust_4096_{ngp,sgp}.fits): needed by an aperpy "
                    "whose combine step always opens them (upstream); no Milky Way correction is applied")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if not (APERPY / "src" / "onecat_detection.py").exists():
        raise SystemExit(f"{APERPY}: no src/onecat_detection.py; set APERPY to an aperpy with detection method 'onecat'")
    data, work = args.data.resolve(), args.work.resolve()
    if not any(data.glob("uds_*_sci.fits")):
        subprocess.run([sys.executable, str(E2E / "make_mock.py"), str(data), "--size", "1024"], check=True)
    modes = ("separate", "inside", "chi-mean") if args.mode == "all" else (args.mode,)
    for mode in modes:
        run(mode, data, work / mode, args.p_astro, args.sfd.resolve() if args.sfd else None)
    if {"separate", "inside"} <= set(modes):
        differ = compare(work / "separate", work / "inside")
        n = len(list((work / "separate" / "catalogs").rglob("*.fits")))
        log.info("separate vs inside: %d of %d FITS files identical%s", n - len(differ), n,
                 "" if not differ else "; different: " + ", ".join(differ))
    if {"inside", "chi-mean"} <= set(modes) and (data / "truth.fits").exists():
        sys.path.insert(0, str(HERE))
        from figure import main as figure

        figure(data, work / "chi-mean", work / "inside", work / "detections.png")


if __name__ == "__main__":
    main()
