"""Command line: onecat aperpy <config dir> <nickname> [--kernel BAND] [--max-false 0.1] [--aper-diam 8] [--image-only]."""
from __future__ import annotations

import argparse
import logging

from onecat.config import DetectConfig
from onecat.pipeline import CatalogConfig


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="onecat", description="onecat detection images")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("aperpy", help="build the detection image of an aperpy detection group (method 'onecat')")
    a.add_argument("config_dir", help="directory of the aperpy config.py")
    a.add_argument("nickname", help="detection nickname, as for aperpy's build_detection.py")
    a.add_argument("--kernel", help="band the images are PSF-matched to (default: config MATCH_BAND)")
    a.add_argument("--thresh", type=float, default=DetectConfig.thresh_sigma, help="threshold on G (sigma)")
    a.add_argument("--kernel-fwhm", type=float, default=DetectConfig.kernel_fwhm, help="smoothing FWHM (px)")
    a.add_argument("--p-astro", type=float, default=CatalogConfig.p_astro,
                   help="threshold: probability that the faintest entries are real, from the negated data (default 0.8)")
    a.add_argument("--max-false", type=float, default=None,
                   help="use the older rule instead: largest negated/data fraction in the faintest x2 of det_snr")
    a.add_argument("--aper-diam", type=float, default=CatalogConfig.aper_diam_pix, help="aperture diameter (px)")
    a.add_argument("--image-only", action="store_true", help="write G only, at --thresh (no purity threshold, no catalog)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.cmd == "aperpy":
        from onecat.adapters.aperpy import build

        build(args.config_dir, args.nickname, args.kernel,
              DetectConfig(thresh_sigma=args.thresh, kernel_fwhm=args.kernel_fwhm),
              None if args.image_only else (
                  CatalogConfig(p_astro=args.p_astro, aper_diam_pix=args.aper_diam) if args.max_false is None
                  else CatalogConfig(rule="faint_fraction", max_false=args.max_false, aper_diam_pix=args.aper_diam)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
