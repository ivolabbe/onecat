"""Command line: onecat aperpy <config dir> <nickname> [--filter exact|stack] [--combine union|weighted|bayes]
[--kernels gauss|psf] [--re-arcsec 0.07] [--kernel BAND] [--p-astro 0.8] [--aper-diam 8] [--image-only];
onecat strategy <config.toml> [prepare|inject|summarize|all] [--sed CLASS].
Every command: -v/--verbose (screen at DEBUG), -q/--quiet (screen: warnings only) and --log FILE (default:
<run dir>/onecat.log for strategy, <config dir>/onecat_<nickname>.log for aperpy); the log file always gets DEBUG
(onecat.logs)."""
from __future__ import annotations

import argparse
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
    a.add_argument("--p-astro", type=float, default=CatalogConfig.p_astro,
                   help="threshold: probability that the faintest entries are real, from the negated data (default 0.8)")
    a.add_argument("--max-false", type=float, default=None,
                   help="use the older rule instead: largest negated/data fraction in the faintest x2 of det_snr")
    a.add_argument("--aper-diam", type=float, default=CatalogConfig.aper_diam_pix, help="aperture diameter (px)")
    a.add_argument("--image-only", action="store_true", help="write G only, at --thresh (no purity threshold, no catalog)")
    st = sub.add_parser("strategy", parents=[common],
                        help="detection-strategy test of a section, from a TOML file (onecat.strategy)")
    st.add_argument("config", help="TOML file (examples/detection_strategies/configs)")
    st.add_argument("step", choices=("prepare", "inject", "summarize", "all"), nargs="?", default="all")
    st.add_argument("--sed", help="inject: one SED class (default: every class of the config)")
    nc = sub.add_parser("noise-check", parents=[common],
                        help="noise width and background offset per exposure region for four noise models, per band "
                             "and in the detection image (onecat.noisecheck)")
    nc.add_argument("config", help="TOML file (examples/noise_check/configs)")
    rm = sub.add_parser("region-map", parents=[common],
                        help="mophongo PSF region map (GeoJSON) of a mosaic from its exposures' WCS (needs mophongo)")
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

        cfg = DetectConfig(thresh_sigma=args.thresh, filter=args.filter,
                           combine=args.combine, null="mc" if args.filter == "exact" else "keff")
        build(args.config_dir, args.nickname, args.kernel, cfg,
              None if args.image_only else (
                  CatalogConfig(p_astro=args.p_astro, aper_diam_pix=args.aper_diam) if args.max_false is None
                  else CatalogConfig(rule="faint_fraction", max_false=args.max_false, aper_diam_pix=args.aper_diam)),
              kernels=args.kernels, re_arcsec=args.re_arcsec, kernel_fwhm=args.kernel_fwhm)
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
    if args.cmd == "region-map":
        setup_logging(args.log or Path(args.out).with_suffix(".log"), args.verbose, args.quiet)
        from onecat.background import build_region_map

        sec = None if args.section is None else (args.section[0], *(int(v) for v in args.section[1:]))
        build_region_map(args.wcs_csv, args.out, args.area_min, sec, args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
