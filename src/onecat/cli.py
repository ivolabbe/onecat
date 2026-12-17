"""Command line: onecat run <config.toml>: onecat's own catalog run (onecat.run);
onecat aperpy <config dir> <nickname> [--filter exact|stack] [--combine union|weighted|bayes]
[--kernels gauss|psf] [--re-arcsec 0.07] [--kernel BAND] [--p-astro 0.8] [--aper-diam 8] [--thresh-seg G] [--ring-snr S|off [--ring-psf]] [--image-only]
[--noise-qa sample|full|off] [--strip-rows 1024] [--bank sed|jwst_flat];
onecat bench <config dir> <nickname> [--size 4096] [--nodes NAME:CORES:GB ...] [--threads N ...] [--out DIR]
[--bank sed|jwst_flat];
onecat noise-qa <config dir> <nickname> [--mode full|sample] [--out DIR] [--regions auto|PATTERN|none]: the noise QA
of a detection already written (e.g. after onecat aperpy --noise-qa off), over the whole mosaic by default;
onecat strategy <config.toml> [prepare|inject|summarize|all] [--sed CLASS];
onecat noise-maps <config.toml | aperpy config dir> [nickname] [--out DIR] [--products ...] [--regions auto|PATTERN|none]
[--region X0 Y0 W H] [--kernel-fwhm F] [--no-sky]: onecat's noise model as images for other packages (onecat.noisemaps).
Every command: -v/--verbose (screen at DEBUG), -q/--quiet (screen: warnings only) and --log FILE (default:
<run dir>/onecat.log for strategy, <config dir>/onecat_<nickname>.log for aperpy); the log file always gets DEBUG
(onecat.logs)."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from onecat.config import DetectConfig
from onecat.pipeline import CatalogConfig


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="onecat", description="onecat detection images")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-v", "--verbose", action="store_true", help="screen: details (DEBUG) too")
    common.add_argument("-q", "--quiet", action="store_true", help="screen: warnings and errors only")
    common.add_argument("--log", help="log file, always at DEBUG (default: in the run or config directory)")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("aperpy", parents=[common],
                       help="build the detection image of an aperpy detection group (method 'onecat')")
    a.add_argument("config_dir", help="directory of the aperpy config.py")
    a.add_argument("nickname", help="detection nickname, as for aperpy's build_detection.py")
    a.add_argument("--filter", choices=("exact", "stack"), default=DetectConfig.filter,
                   help="exact: native bands, each with its own kernel; stack: PSF-matched bands, one Gaussian")
    a.add_argument("--combine", choices=("union", "weighted", "bayes"), default=DetectConfig.combine,
                   help="combination over the template bank (exact filter)")
    a.add_argument("--kernels", choices=("gauss", "psf"), default="gauss",
                   help="exact filter: one Gaussian of --kernel-fwhm, or every band's PSF x an exponential source")
    a.add_argument("--re-arcsec", type=float, default=0.07, help="half-light radius of the source of --kernels psf")
    a.add_argument("--kernel", help="stack filter: band the images are PSF-matched to (default: config MATCH_BAND)")
    a.add_argument("--thresh", type=float, default=DetectConfig.thresh_sigma, help="threshold on G (sigma)")
    a.add_argument("--kernel-fwhm", type=float, default=None,
                   help="Gaussian kernel FWHM (px); overrides the aperpy config's DETECTION_PARAMS kernelfwhm "
                        f"(default: the config's value, else {DetectConfig.kernel_fwhm:g})")
    a.add_argument("--p-astro", type=float, default=None,
                   help="threshold: probability that the faintest entries are real, from the negated data (default: the "
                        "group's 'onecat_p_astro' in the config, else 0.8)")
    a.add_argument("--max-false", type=float, default=None,
                   help="use the older rule instead: largest negated/data fraction in the faintest x2 of det_snr")
    a.add_argument("--aper-diam", type=float, default=CatalogConfig.aper_diam_pix, help="aperture diameter (px)")
    a.add_argument("--thresh-seg", type=float, default=None,
                   help="grow the segmentation map down to this G (sigma), below the catalog threshold, in place of "
                        "the rings; detection, shapes and the det_* columns stay at the threshold (default: the "
                        "group's 'onecat_thresh_seg' in the config, else none)")
    a.add_argument("--ring-snr", default=None,
                   help="grow the segmentation map ring by ring while each ring of G is significant at this level "
                        "(sigma; the source's support), or 'off' for the detection segments; default: the group's "
                        "'onecat_ring_snr', else 3 (off with --thresh-seg). Positions and shapes stay those of the "
                        "detection segments")
    a.add_argument("--ring-psf", action="store_true", default=None,
                   help="with --ring-snr: each segment first takes the support its peak implies for a point source "
                        "(the match band's PSF convolved with the detection kernel)")
    a.add_argument("--image-only", action="store_true", help="write G only, at --thresh (no purity threshold, no catalog)")
    a.add_argument("--debug-products", action="store_true",
                   help="also write the intermediate images into <G>_debug/: G of the negated data, G's blank-sky mask, "
                        "per band the matched-filter S/N, the noise factor and the sky (onecat.debug)")
    a.add_argument("--noise-qa", choices=("sample", "full", "off"), default=CatalogConfig.noise_qa,
                   help="noise QA next to G: none (default: onecat noise-qa runs it afterwards on its own), two 4096 px "
                        "windows with the most overlap regions, or the whole image (a check; nothing downstream reads it)")
    a.add_argument("--regions", help="overlap region maps (exact filter): auto (from each mosaic's <root>_wcs.csv, needs "
                                     "regionmap; default), a GeoJSON pattern with {band}, or none (one region per band)")
    a.add_argument("--strip-rows", type=int, default=DetectConfig.strip_rows,
                   help="rows per strip of the build (memory and speed; not the result): see onecat bench")
    a.add_argument("--bank", choices=("sed", "jwst_flat"), default=None,
                   help="templates: sed, every band of the group with the SED bank; jwst_flat, the JWST bands (config "
                        "WEBB_FILTERS) with one flat f_nu template (a linear stack). Default: the group's "
                        "'onecat_bank' in the config, else sed")
    a.add_argument("--total-image", action="store_true",
                   help="also write the flux stack F and its error next to G (<G>_total.fits, <G>_total_err.fits)")
    a.add_argument("--kron-image", action="store_true", default=None,
                   help="also write aperpy's combined Kron image (KRON_COMBINED_BANDS PSF-matched to --kernel or "
                        "MATCH_BAND, noise per overlap region), where source_extract.py uses an existing one; default: the "
                        "group's 'onecat_kron_image' in the config")
    a.add_argument("--region", nargs=4, type=int, metavar=("X0", "Y0", "W", "H"),
                   help="a section of the mosaics (exact filter), into <catalog dir>/<nickname>_onecat_x<X0>_y<Y0>_<W>x<H>/")
    bn = sub.add_parser("bench", parents=[common],
                        help="time an aperpy detection group's onecat run on one window and recommend ONECAT_THREADS and "
                             "--strip-rows for the whole mosaic on each node (onecat.bench)")
    bn.add_argument("config_dir", help="directory of the aperpy config.py")
    bn.add_argument("nickname", help="detection nickname, as for onecat aperpy")
    bn.add_argument("--size", type=int, default=4096, help="side of the window (px)")
    bn.add_argument("--nodes", nargs="+", metavar="NAME:CORES:GB",
                    help="nodes to advise for, e.g. milan:64:256 milan-c:64:514 largemem1t:64:1030 (default: this "
                         "machine, or the job's SLURM_CPUS_PER_TASK and SLURM_MEM_PER_NODE)")
    bn.add_argument("--threads", nargs="+", type=int, help="threads to time (default 1, 2, 4, ... up to the CPUs)")
    bn.add_argument("--out", help="output directory (default <catalog dir>/bench)")
    bn.add_argument("--bank", choices=("sed", "jwst_flat"), default=None,
                    help="templates, as onecat aperpy --bank (default: the group's 'onecat_bank', else sed)")
    qa = sub.add_parser("noise-qa", parents=[common],
                        help="noise QA of an aperpy detection group's onecat detection, on its own after the run")
    qa.add_argument("config_dir", help="directory of the aperpy config.py")
    qa.add_argument("nickname", help="detection nickname, as for onecat aperpy")
    qa.add_argument("--mode", choices=("full", "sample"), default="full",
                    help="full: the whole mosaic (default); sample: two 4096 px windows, as the pipeline's default")
    qa.add_argument("--out", help="output directory (default <G>_noise_qa next to G)")
    qa.add_argument("--regions", help="overlap region maps: auto (default), a GeoJSON pattern with {band}, or none")
    rn = sub.add_parser("run", parents=[common],
                        help="onecat's own catalog run from a TOML config: G, purity threshold, segmentation map and "
                             "catalog from native images and weights (onecat.run)")
    rn.add_argument("config", help="TOML file (examples/uds_lw_1k/onecat.toml)")
    st = sub.add_parser("strategy", parents=[common],
                        help="detection-strategy test of a section, from a TOML file (onecat.strategy)")
    st.add_argument("config", help="TOML file (examples/detection_strategies/configs)")
    st.add_argument("step", choices=("prepare", "inject", "summarize", "all"), nargs="?", default="all")
    st.add_argument("--sed", help="inject: one SED class (default: every class of the config)")
    nc = sub.add_parser("noise-check", parents=[common],
                        help="noise width and background offset per overlap region for the noise models, per band "
                             "and in the detection image (onecat.noisecheck)")
    nc.add_argument("config", help="TOML file (examples/noise_check/configs)")
    nm = sub.add_parser("noise-maps", parents=[common],
                        help="onecat's noise model as images for other packages: per band the sky-subtracted science, "
                             "the calibrated weights or rms at the pixel and kernel scale, and the region table "
                             "(onecat.noisemaps)")
    nm.add_argument("config", help="onecat TOML config, or the directory of an aperpy config.py")
    nm.add_argument("nickname", nargs="?", help="aperpy detection nickname (with an aperpy config)")
    nm.add_argument("--out", help="output directory (aperpy default: DIR_CATALOGS/<nickname>_onecat/noise_maps; onecat "
                                  "config: its out)")
    nm.add_argument("--products", nargs="+",
                    choices=("sci", "wht_pixel", "wht_kernel", "rms_pixel", "rms_kernel", "phot"),
                    help="images to write (default: sci wht_pixel wht_kernel; the config's [maps] products); phot: "
                         "the photometry image of all bands (their flux stack) and its weight, no detection image")
    nm.add_argument("--regions", help="aperpy: region maps: auto (from each mosaic's <root>_wcs.csv, needs regionmap; "
                                      "default), a GeoJSON pattern with {band}, or none (one region per band)")
    nm.add_argument("--region", nargs=4, type=int, metavar=("X0", "Y0", "W", "H"),
                    help="aperpy: a section of the mosaics (default: the whole mosaics)")
    nm.add_argument("--kernel-fwhm", type=float, help="detection kernel FWHM (px); aperpy default: DETECTION_PARAMS")
    nm.add_argument("--no-sky", action="store_true", help="do not subtract the sky per exposure region from sci")
    ap = sub.add_parser("aperpy-sync", parents=[common],
                        help="does an aperpy checkout still match the code onecat's noise 'aperpy' reimplements? "
                             "(onecat.aperpy_sync)")
    ap.add_argument("build_detection", help="aperpy's src/build_detection.py (a checkout of its main branch)")
    rm = sub.add_parser("region-map", parents=[common],
                        help="exposure region map (regionmap GeoJSON) of a mosaic from its exposures' WCS (needs regionmap)")
    rm.add_argument("wcs_csv", help="grizli <root>_wcs.csv next to <root>_drc_sci.fits")
    rm.add_argument("out", help="GeoJSON to write")
    rm.add_argument("--area-min", type=float, default=100.0,
                    help="regions below this (arcsec^2) merge into a neighbor (default 100 = 62,500 px at 40 mas)")
    rm.add_argument("--section", nargs=5, metavar=("MOSAIC", "X0", "Y0", "W", "H"),
                    help="only the exposures that touch this section of the mosaic")
    rm.add_argument("--name", default="band", help="label stored in the map")
    args = p.parse_args(argv)
    from onecat.logs import setup_logging

    if args.cmd == "aperpy":
        setup_logging(args.log or Path(args.config_dir) / f"onecat_{args.nickname}.log", args.verbose, args.quiet)
        from onecat.adapters.aperpy import build

        cfg = DetectConfig(thresh_sigma=args.thresh, filter=args.filter, strip_rows=args.strip_rows,
                           combine=args.combine, null="mc" if args.filter == "exact" else "keff")
        build(args.config_dir, args.nickname, args.kernel, cfg,
              None if args.image_only else (
                  CatalogConfig(aper_diam_pix=args.aper_diam, noise_qa=args.noise_qa, debug_products=args.debug_products)
                  if args.max_false is None
                  else CatalogConfig(rule="faint_fraction", max_false=args.max_false, aper_diam_pix=args.aper_diam,
                                     noise_qa=args.noise_qa, debug_products=args.debug_products)),
              kernels=args.kernels, re_arcsec=args.re_arcsec, kernel_fwhm=args.kernel_fwhm,
              regions={"none": None, None: "auto"}.get(args.regions, args.regions), bank=args.bank,
              region=tuple(args.region) if args.region else None, total_image=args.total_image,
              kron_image=args.kron_image, p_astro=args.p_astro, thresh_seg=args.thresh_seg,
              ring_snr=args.ring_snr, ring_psf=args.ring_psf)
    if args.cmd == "bench":
        setup_logging(args.log or Path(args.config_dir) / f"onecat_bench_{args.nickname}.log", args.verbose, args.quiet)
        from onecat.adapters.aperpy import bench

        nodes = None
        if args.nodes:
            nodes = [(n.split(":")[0], int(n.split(":")[1]), float(n.split(":")[2])) for n in args.nodes]
        bench(args.config_dir, args.nickname, args.out, args.size, nodes, args.threads, bank=args.bank)
    if args.cmd == "noise-qa":
        setup_logging(args.log or Path(args.config_dir) / f"onecat_noise_qa_{args.nickname}.log", args.verbose, args.quiet)
        from onecat.adapters.aperpy import noise_qa

        noise_qa(args.config_dir, args.nickname, args.mode, {"none": None, None: "auto"}.get(args.regions, args.regions),
                 args.out)
    if args.cmd == "run":
        from onecat.run import RunConfig
        from onecat.run import run as run_catalog

        cfg = RunConfig.load(args.config)
        setup_logging(args.log or Path(cfg.out) / f"onecat_{cfg.name}.log", args.verbose, args.quiet)
        run_catalog(cfg)
    if args.cmd == "strategy":
        from onecat.strategy import StrategyConfig, run

        cfg = StrategyConfig.load(args.config)
        setup_logging(args.log or Path(cfg.out) / "onecat.log", args.verbose, args.quiet)
        run(cfg, args.step, args.sed)
    if args.cmd == "noise-check":
        from onecat import noisecheck

        cfg = noisecheck.NoiseCheckConfig.load(args.config)
        setup_logging(args.log or Path(cfg.out) / "onecat.log", args.verbose, args.quiet)
        noisecheck.run(cfg)
    if args.cmd == "noise-maps":
        from dataclasses import replace

        from onecat import noisemaps

        if Path(args.config).suffix == ".toml":
            cfg = noisemaps.NoiseMapsConfig.load(args.config)
            cfg = replace(cfg, out=Path(args.out) if args.out else cfg.out,
                          products=args.products or cfg.products,
                          detect=replace(cfg.detect, subtract_sky=cfg.detect.subtract_sky and not args.no_sky,
                                         kernel_fwhm=args.kernel_fwhm or cfg.detect.kernel_fwhm))
            setup_logging(args.log or Path(cfg.out) / "onecat.log", args.verbose, args.quiet)
            noisemaps.run(cfg)
        else:
            if args.nickname is None:
                p.error("noise-maps with an aperpy config needs the detection nickname")
            setup_logging(args.log or Path(args.config) / f"onecat_{args.nickname}_noise_maps.log", args.verbose,
                          args.quiet)
            regions = {"none": None, None: "auto"}.get(args.regions, args.regions)
            noisemaps.run_aperpy(args.config, args.nickname, args.out, regions,
                                 args.products or noisemaps.DEFAULT_PRODUCTS,
                                 DetectConfig(subtract_sky=not args.no_sky), args.kernel_fwhm,
                                 tuple(args.region) if args.region else None)
    if args.cmd == "aperpy-sync":
        setup_logging(args.log or Path("onecat_aperpy_sync.log"), args.verbose, args.quiet)
        from onecat import aperpy_sync

        have = aperpy_sync.source_hashes(args.build_detection)
        same = aperpy_sync.check_sync(args.build_detection)
        for name, ok in same.items():
            logging.getLogger("onecat.cli").info("%s: %s (recorded %s, found %s; onecat follows aperpy %s)", name,
                                                 "matches" if ok else "CHANGED", aperpy_sync.APERPY_SOURCE[name],
                                                 have[name], aperpy_sync.APERPY_COMMIT[:7])
        return 0 if all(same.values()) else 1
    if args.cmd == "region-map":
        setup_logging(args.log or Path(args.out).with_suffix(".log"), args.verbose, args.quiet)
        from onecat.background import build_region_map

        sec = None if args.section is None else (args.section[0], *(int(v) for v in args.section[1:]))
        build_region_map(args.wcs_csv, args.out, args.area_min, sec, args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
