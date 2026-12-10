"""onecat end to end: detection (onecat), photometry (aperpy), total fluxes (ABC-Kron), checks and completeness.

    python run.py [INPUT_DIR] [--work WORK_DIR] [--mock]

INPUT_DIR holds a cutout in the layout of data/ (uds_<band>_sci.fits, uds_<band>_wht.fits, psfs/<band>_psf.fits);
default data/ if it holds one, else the mock (make_mock.py writes it to mock_data/ on the first run). Steps:

    0. matching kernels to F444W from the PSFs (photutils Wiener kernel, Laplacian penalty, as aperpy make_psfs.py)
    1. aperpy convolve_images.py      PSF-matched bands
    2. aperpy build_detection.py      onecat: G, threshold from the negated data, SEP once, segmentation and bit maps,
                                      one-aperture catalog; plus the native noise-equal stack ABC-Kron detects on
    3. aperpy source_extract.py       photometry on onecat's segmentation (det_* columns carried over)
    4. aperpy combine_catalogs_kronlike.py, 5. make_supercatalog.py   catalogs; ABC-Kron total-flux correction
    6. onecat.qa                      catalog statistics, stamps of the faintest sources
    7. onecat.inject.completeness     max-matched and a NIRCam-opt stack on the same injections, per stack and per
                                      SED bit, for a flat f_nu and an F410M line SED
    8. truth check (mock only)        false fraction in the faintest x2 against the injected sources
Writes WORK_DIR/summary.json and prints it.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

HERE = Path(__file__).resolve().parent
APERPY = Path(os.environ.get("APERPY", Path.home() / "code/aperpy-onecat"))
THREADS = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}
log = logging.getLogger("e2e")


def has_cutout(d: Path) -> bool:
    return any(d.glob("uds_*_sci.fits")) and (d / "psfs").is_dir()


def kernels(data: Path, work: Path, bands: list[str], target: str = "f444w") -> None:
    """<band>_kernel.fits: the Wiener kernel (regularization 1e-4, Laplacian penalty) from the band's PSF to the target's."""
    from photutils.psf_matching import make_wiener_kernel

    (work / "kernels").mkdir(parents=True, exist_ok=True)
    ref = fits.getdata(data / "psfs" / f"{target}_psf.fits").astype(np.float64)
    for b in bands:
        psf = fits.getdata(data / "psfs" / f"{b}_psf.fits").astype(np.float64)
        if b == target:
            k = np.zeros_like(psf)
            k[psf.shape[0] // 2, psf.shape[1] // 2] = 1.0
        else:
            k = make_wiener_kernel(psf / psf.sum(), ref / ref.sum(), regularization=1e-4, penalty="laplacian")
        fits.PrimaryHDU((k / k.sum()).astype(np.float32)).writeto(work / "kernels" / f"{b}_kernel.fits", overwrite=True)


def aperpy(script: str, *args: str, env: dict[str, str], logfile: Path) -> None:
    t = time.time()
    with open(logfile, "w") as f:
        r = subprocess.run([sys.executable, str(APERPY / "src" / script), str(HERE / "config"), *args], env=env,
                           stdout=f, stderr=subprocess.STDOUT, check=False)
    if r.returncode:
        raise SystemExit(f"aperpy {script} failed (exit {r.returncode}): see {logfile}")
    log.info("aperpy %s: %.0f s", script, time.time() - t)


def completeness_run(work: Path, data: Path, n_pos: int = 25, seed: int = 7) -> dict:
    """Completeness of max-matched and a NIRCam-opt stack (flat f_nu > 1 micron, its own purity threshold) for a flat f_nu
    and an F410M-line SED, on the same injections; for max-matched also per SED bit (the sample cut on that SED)."""
    import onecat as oc
    from onecat.adapters.aperpy import group_inputs, load_config

    acfg = load_config(HERE / "config")
    bands, files, gpath = group_inputs(acfg, "ALL", "f444w")
    b = oc.Bands.from_fits(files)
    det = oc.read_detection(gpath)
    opt_bank = [oc.Template("nircam_opt", oc.nircam_1_5um_weights(bands))]
    scan, t_g, _ = oc.purity_threshold(b, opt_bank, replace(oc.DetectConfig(), kernel_fwhm=det.kernel_fwhm))
    opt = oc.DetectionImage.build(b, opt_bank, like=replace(scan, thresh_sigma=t_g))
    segmap = fits.getdata(str(gpath).replace(".fits", "_segmap.fits"))
    covered = np.all([w > 0 for w in b.read_rows(0, b.shape[0])[1]], axis=0)
    cfg = oc.InjectConfig(re_pix=1.75, window=160, zeropoint=28.9)
    pos = oc.empty_positions(np.random.default_rng(seed), segmap, covered, n_pos, margin=cfg.window // 2)
    psf = fits.getdata(data / "psfs" / "f444w_psf.fits").astype(np.float64)
    mags = np.arange(26.0, 33.01, 0.5)
    line = dict.fromkeys(bands, 0.05) | {"f410m": 0.05 + 0.95 / 0.43, "f444w": 1.0}   # a line in F410M (and F444W)
    out = {"stacks": {"max_matched": f"G, {len(det.bank)} templates, threshold {det.thresh_sigma:.2f} sigma",
                      "nircam_opt": f"flat f_nu > 1 micron, threshold {t_g:.2f} sigma (own purity)"}}
    for name, sed in (("flat_fnu", dict.fromkeys(bands, 1.0)), ("line_f410m", line)):
        t0 = time.time()
        tab = oc.completeness(b, {"max_matched": det, "nircam_opt": opt}, psf, [sed[x] for x in bands], mags, pos, cfg)
        res = {}
        for st in ("max_matched", "nircam_opt"):
            s = tab[tab["stack"] == st]
            res[st] = _m50(s["mag"], s["detected"])
        bit = det.names.index("flat" if name == "flat_fnu" else "line_f410m")
        s = tab[tab["stack"] == "max_matched"]
        res[f"max_matched, bit {det.names[bit]}"] = _m50(s["mag"], s["detected"] & (((s["det_flag"] >> bit) & 1) > 0))
        out[name] = res
        tab.write(work / f"completeness_{name}.ecsv", overwrite=True)
        log.info("completeness %s: %s (%.0f s)", name, res, time.time() - t0)
    return out


def _m50(mags, detected) -> float | None:
    import onecat as oc
    try:
        return round(oc.logistic_fit(np.asarray(mags), np.asarray(detected))[0], 2)
    except (RuntimeError, ValueError):
        return None


def truth_check(work: Path, data: Path) -> dict:
    """Mock only: catalog entries farther than max(3 px, 3 r_e) from every injected source (noise peaks, also those on
    the outskirts of galaxies, which the negated data cannot show), overall and in the faintest factor of two."""
    cat = Table.read(work / "catalogs/ALL_onecat/ALL_onecat_cat.fits")
    truth = Table.read(data / "truth.fits")
    d = np.hypot(cat["x"][:, None] - truth["x"][None, :], cat["y"][:, None] - truth["y"][None, :])
    near = (d < np.maximum(3.0, 3 * np.asarray(truth["re_arcsec"]) / 0.04)[None, :]).any(axis=1)
    t = float(cat.meta["SNRTHR"])
    faint = (cat["det_snr"] >= t) & (cat["det_snr"] < 2 * t)
    return {"injected": len(truth), "entries": len(cat), "faint_x2_entries": int(faint.sum()),
            "faint_x2_unmatched_pct": round(100 * float((~near[faint]).mean()), 1),
            "all_unmatched_pct": round(100 * float((~near).mean()), 1),
            "negated_estimate_faint_x2_pct": round(100 * float(Table.read(
                work / "catalogs/ALL_onecat/ALL_onecat_purity.ecsv").meta["faint_false_fraction"]), 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", type=Path, help="cutout directory (default: data/ if present, else the mock)")
    ap.add_argument("--work", type=Path, default=HERE / "work", help="output directory (default work/)")
    ap.add_argument("--mock", action="store_true", help="use the mock (mock_data/) even if data/ exists")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    data = args.input or (HERE / "data" if has_cutout(HERE / "data") and not args.mock else HERE / "mock_data")
    data, work = data.resolve(), args.work.resolve()
    t_start = time.time()
    if not has_cutout(data):
        if not (args.mock or data == (HERE / "mock_data").resolve()):
            raise SystemExit(f"{data}: no cutout (uds_<band>_sci.fits and psfs/); --mock writes the mock there")
        subprocess.run([sys.executable, str(HERE / "make_mock.py"), str(data)], check=True)
    for d in ("output", "kernels", "catalogs"):
        (work / d).mkdir(parents=True, exist_ok=True)
    env = os.environ | THREADS | {"ONECAT_E2E_DATA": str(data), "ONECAT_E2E_WORK": str(work)}
    os.environ.update({"ONECAT_E2E_DATA": str(data), "ONECAT_E2E_WORK": str(work)} | THREADS)
    bands = sorted({p.name.split("_")[1] for p in data.glob("uds_*_sci.fits")})
    kernels(data, work, bands)
    aperpy("convolve_images.py", "f444w", env=env, logfile=work / "log_1_convolve.txt")
    aperpy("build_detection.py", "ALL", env=env, logfile=work / "log_2_detect.txt")
    aperpy("source_extract.py", "ALL", "f444w", env=env, logfile=work / "log_3_extract.txt")
    aperpy("combine_catalogs_kronlike.py", "ALL", "f444w", env=env, logfile=work / "log_4_combine.txt")
    aperpy("make_supercatalog.py", "ALL", "f444w", env=env | {"PYTHONPATH": str(APERPY / "src")},
           logfile=work / "log_5_super_abckron.txt")

    import onecat as oc
    from onecat.adapters.aperpy import group_inputs, load_config
    from onecat.qa import qa_report

    det_dir = work / "catalogs/ALL_onecat"
    cat = Table.read(det_dir / "ALL_onecat_cat.fits")
    _, files, gpath = group_inputs(load_config(HERE / "config"), "ALL", "f444w")
    b = oc.Bands.from_fits(files)
    det = oc.read_detection(gpath)
    qa = qa_report(b, det.g, fits.getdata(det_dir / "ALL_onecat_segmap.fits"), cat, work / "qa", det.noise,
                   n=min(100, len(cat)), label="onecat", min_bands=6)
    final = Table.read(next((work / "catalogs/ALL_onecat/f444w").glob("*_SUPER_CATALOG_ABCKRON.fits")))
    has_abc = np.isfinite(np.asarray(final["tot_cor_abc"], float))
    summary = {
        "input": str(data), "bands": bands,
        "onecat": {"sources": len(cat), "threshold_sigma_G": cat.meta["THRESH"], "threshold_det_snr": cat.meta["SNRTHR"],
                   "k_eff": cat.meta["KEFF"], "templates": cat.meta["TEMPLS"].split(",")},
        "aperpy": {"rows": len(final), "use_phot": int(np.sum(final["use_phot"] == 1)),
                   "det_columns": [c for c in final.colnames if c.startswith("det_") or c == "use_det"]},
        "abckron": {"rows_with_tot_cor_abc": int(has_abc.sum()), "checks": final.meta.get("ABCKCHK"),
                    "applied": final.meta.get("ABCKAPP"),
                    "median_tot_cor_abc_over_tot_cor": round(float(np.nanmedian(
                        np.asarray(final["tot_cor_abc"], float)[has_abc] / np.asarray(final["tot_cor"], float)[has_abc])), 3)},
        "qa_all_pct": qa["all"], "qa_faintest_pct": qa["faintest"], "qa_stamp_pages": qa["stamp_pages"],
    }
    summary["completeness_m50_ab"] = completeness_run(work, data)
    if (data / "truth.fits").exists():
        summary["truth"] = truth_check(work, data)
    summary["runtime_s"] = round(time.time() - t_start)
    (work / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
