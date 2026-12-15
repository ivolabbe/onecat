"""Time and memory of the detection step alone, aperpy against onecat, on one cutout:

    aperpy   build_detection.py's scaled_chi_mean (n_regions 3, positive only), then SEP as source_extract.py runs it
             (filter 3.5 px, thresh 1.2, deblending 64 / 1e-5) and again with clean=True (FLAG_CLEANED)
    onecat   make_catalog (noise per band and overlap region, G, threshold from the negated data, SEP, detection
             columns), noise QA off, at each thread count

Every run is its own process. Wall and CPU time from one run without tracing; the peak memory of the arrays from a
second run under tracemalloc (numpy reports its arrays to it), in bytes per pixel of the cutout, input bands included.
The result scales to an image of --scale-mpx megapixels per band (time and memory grow with the pixels).

usage: python cost.py DATA [--regions DIR] [--threads 1 8] [--scale-mpx 200] [--out cost.json]
DATA holds uds_<band>_sci.fits and uds_<band>_wht.fits; --regions DIR <band>_regions.npy (overlap region maps on the
same grid; without them every band is one region). Needs aperpy's src on APERPY (default ~/code/aperpy).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

APERPY = Path(os.environ.get("APERPY", Path.home() / "code" / "aperpy"))

RUN = r'''
import json, os, resource, sys, time, tracemalloc
from pathlib import Path
import numpy as np
from astropy.io import fits
data, regions, what, trace = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4] == "1"
bands = sorted(p.name.split("_")[1] for p in data.glob("uds_*_sci.fits"))
sci = {b: str(data / f"uds_{b}_sci.fits") for b in bands}
wht = {b: str(data / f"uds_{b}_wht.fits") for b in bands}
ny, nx = fits.getdata(sci[bands[0]], memmap=True).shape
if trace:
    tracemalloc.start()
t, c = time.perf_counter(), time.process_time()
if what == "aperpy":
    sys.path.insert(0, os.path.join(os.environ["APERPY"], "src"))
    import build_detection as bd, sep
    from astropy.convolution import Gaussian2DKernel
    out = Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True)
    bd.scaled_chi_mean(bands, str(out / "aperpy"), sci, wht, outpath=str(out), nreg=3, positive_only=True,
                       is_compressed=False, save_plots=False, overwrite=True)
    img = fits.getdata(out / "aperpy_chi-mean.fits").astype(np.float32)
    kernel = np.array(Gaussian2DKernel(x_stddev=3.5 / 2.35, factor=1))
    sep.set_extract_pixstack(10_000_000); sep.set_sub_object_limit(10_000)
    p = dict(thresh=1.2, minarea=3, deblend_nthresh=64, deblend_cont=1e-5, clean_param=1.0, err=None,
             filter_type="matched", filter_kernel=kernel, segmentation_map=True)
    obj, _ = sep.extract(img, clean=False, **p)
    sep.extract(img, clean=True, **p)
    n = len(obj)
else:
    import onecat as oc
    from onecat.pipeline import CatalogConfig, make_catalog
    maps = {b: np.load(Path(regions) / f"{b}_regions.npy") for b in bands} if regions != "-" else None
    b = oc.Bands.from_fits({k: (sci[k], wht[k]) for k in bands}, regions=maps).remove_bad_pixels()
    r = make_catalog(b, oc.default_bank(bands), oc.DetectConfig(kernel_fwhm=3.5), oc.SegmentConfig(minarea=3),
                     CatalogConfig(noise_qa="off"))
    n = len(r.catalog)
wall, cpu = time.perf_counter() - t, time.process_time() - c
peak = tracemalloc.get_traced_memory()[1] if trace else None
print(json.dumps({"what": what, "wall_s": wall, "cpu_s": cpu, "sources": n, "bands": len(bands), "npix": ny * nx,
                  "peak_bytes": peak, "maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
'''


def one(data: Path, regions: Path | None, what: str, threads: int, trace: bool, work: Path) -> dict:
    env = os.environ | {"APERPY": str(APERPY), "ONECAT_THREADS": str(threads), "OMP_NUM_THREADS": str(threads),
                        "MKL_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads)}
    env.pop("ONECAT_BAND_THREADS", None)
    out = subprocess.run([sys.executable, "-c", RUN, str(data), str(regions or "-"), what, "1" if trace else "0",
                          str(work / f"{what}_t{threads}")], env=env, capture_output=True, text=True, check=False)
    if out.returncode:
        raise SystemExit(out.stderr[-2000:])
    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--regions", type=Path)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 8], help="onecat's threads (aperpy: one)")
    ap.add_argument("--scale-mpx", type=float, default=200.0, help="megapixels per band of the image to scale to")
    ap.add_argument("--out", type=Path, default=Path("cost.json"))
    args = ap.parse_args()
    work = args.out.parent / "cost_work"
    rows = []
    for what, threads in [("aperpy", 1)] + [("onecat", t) for t in args.threads]:
        r = one(args.data, args.regions, what, threads, False, work)
        r["peak_bytes"] = one(args.data, args.regions, what, threads, True, work)["peak_bytes"]
        r["threads"] = threads
        rows.append(r)
    scale = args.scale_mpx * 1e6 / rows[0]["npix"]
    print(f"{rows[0]['bands']} bands of {rows[0]['npix'] / 1e6:.1f} Mpx; scaled to {args.scale_mpx:g} Mpx per band "
          f"(x {scale:.1f}):")
    print(f"{'':8s} {'threads':>7s} {'wall s':>8s} {'cpu s':>8s} {'B/px':>6s} {'sources':>8s} {'scaled wall':>12s} "
          f"{'scaled peak':>12s}")
    for r in rows:
        r["bytes_per_px"] = r["peak_bytes"] / r["npix"]
        r["scaled_wall_min"] = r["wall_s"] * scale / 60
        r["scaled_peak_gb"] = r["bytes_per_px"] * args.scale_mpx * 1e6 / 1e9
        print(f"{r['what']:8s} {r['threads']:7d} {r['wall_s']:8.1f} {r['cpu_s']:8.1f} {r['bytes_per_px']:6.0f} "
              f"{r['sources']:8d} {r['scaled_wall_min']:9.1f} min {r['scaled_peak_gb']:9.1f} GB")
    args.out.write_text(json.dumps({"scale_mpx": args.scale_mpx, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
