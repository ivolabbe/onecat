"""aperpy drop-in: build the onecat detection image of an aperpy detection group, at the path aperpy reads.

    onecat aperpy <aperpy config dir> <detection nickname> [--kernel f444w]

reads the aperpy config (read-only): the group's bands, their PSF-matched science and weight images (as
convolve_images.py names them: <sci>_<KERNEL>-matched.fits, <wht>_<KERNEL>-matched.fits) and the output directory,
and writes G with its template map, flag map and meta to

    DIR_CATALOGS/<nickname>_onecat/<nickname>_onecat.fits[.gz]

the detection image aperpy's source_extract.py reads for DETECTION_GROUPS[group]['method'] = 'onecat'. There, SEP
runs on it without a filter at the header threshold DETTHR, and onecat.detection_columns adds det_* to the catalog.
"""
from __future__ import annotations

import importlib.util
import logging
from dataclasses import replace
from pathlib import Path
from types import ModuleType

from astropy.io import fits
from astropy.wcs import WCS

from onecat.bands import Bands
from onecat.config import DetectConfig, SegmentConfig
from onecat.detimage import DetectionImage
from onecat.io import write_detection
from onecat.pipeline import CatalogConfig, make_catalog
from onecat.templates import covered_bank, default_bank

log = logging.getLogger(__name__)
METHOD = "onecat"


def load_config(config_dir: str | Path) -> ModuleType:
    """aperpy's config.py of config_dir, imported as a module (aperpy configs are Python modules)."""
    path = Path(config_dir) / "config.py"
    spec = importlib.util.spec_from_file_location("aperpy_config", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def group_inputs(cfg: ModuleType, nickname: str, kernel: str) -> tuple[list[str], dict[str, tuple[str, str]], Path]:
    """(bands, {band: (matched science, matched weight)}, output path of G) for an aperpy detection group."""
    group = cfg.DETECTION_GROUPS[nickname.split("_")[0]]
    bands = [b.lower() for b in group["filters"]]
    skyext = getattr(cfg, "SKYEXT", "")
    files = {}
    for b in bands:
        sci = cfg.DETECTION_IMAGES[b]
        msci = sci.replace(f"{skyext}.fits", f"{skyext}_{kernel}-matched.fits")
        mwht = sci.replace(f"_sci{skyext}.fits", f"_wht_{kernel}-matched.fits")
        if msci == sci or mwht == sci:
            raise ValueError(f"{sci}: not an aperpy science name (<...>_sci{skyext}.fits)")
        if skyext == "":
            msci = msci.replace(cfg.DIR_IMAGES, cfg.DIR_OUTPUT)
            mwht = mwht.replace(cfg.DIR_IMAGES, cfg.DIR_OUTPUT)
        files[b] = (msci, mwht)
    name = f"{nickname}_{METHOD}"
    out = Path(cfg.DIR_CATALOGS) / name / (name + (".fits.gz" if getattr(cfg, "IS_COMPRESSED", False) else ".fits"))
    return bands, files, out


def detection_params(acfg: ModuleType, cfg: DetectConfig, seg_cfg: SegmentConfig) -> tuple[DetectConfig, SegmentConfig]:
    """The config's DETECTION_PARAMS (kernel FWHM, minarea, deblending, cleaning) in place of onecat's defaults, so the
    two cannot drift; the threshold stays onecat's (purity from the negated data)."""
    dp = getattr(acfg, "DETECTION_PARAMS", None)
    if not dp:
        return cfg, seg_cfg
    if dp.get("kerneltype", "gauss") != "gauss":
        raise ValueError("onecat smooths with a Gaussian: DETECTION_PARAMS kerneltype must be 'gauss'")
    cfg = replace(cfg, kernel_fwhm=float(dp.get("kernelfwhm", cfg.kernel_fwhm)))
    seg_cfg = SegmentConfig(**{k: dp.get(k, getattr(seg_cfg, k)) for k in ("minarea", "deblend_nthresh", "deblend_cont",
                                                                          "clean", "clean_param")})
    return cfg, seg_cfg


def build(config_dir: str | Path, nickname: str, kernel: str | None = None, cfg: DetectConfig = DetectConfig(),
          cat_cfg: CatalogConfig | None = CatalogConfig(), seg_cfg: SegmentConfig = SegmentConfig()) -> Path:
    """Build and write the detection products of an aperpy detection group; returns the path of G.

    cat_cfg: the full run (onecat.pipeline.make_catalog): threshold from the negated data (at most max_false false
    detections in the faintest factor of two), SEP once, segmentation map and simple catalog next to G. None: G only, at
    cfg.thresh_sigma.
    """
    acfg = load_config(config_dir)
    cfg, seg_cfg = detection_params(acfg, cfg, seg_cfg)
    kernel = kernel or getattr(acfg, "MATCH_BAND", None)
    if kernel is None:
        raise ValueError("pass kernel= (the band the images are PSF-matched to): the aperpy config has no MATCH_BAND")
    bands, files, out = group_inputs(acfg, nickname, kernel.lower())
    missing = [f for pair in files.values() for f in pair if not Path(f).exists()]
    if missing:
        raise FileNotFoundError(f"PSF-matched images not found (run aperpy's convolve_images.py first): {missing}")
    b = Bands.from_fits(files)
    bank = covered_bank(default_bank(bands), b.coverage(), cfg.min_coverage)
    header = WCS(fits.getheader(files[bands[0]][0])).to_header()
    out.parent.mkdir(parents=True, exist_ok=True)
    if cat_cfg is None:
        det = DetectionImage.build(b, bank, cfg)
        write_detection(det, out, header=header)
    else:
        b.wcs = WCS(header)
        det = make_catalog(b, bank, cfg, seg_cfg, cat_cfg, path=out, header=header).det
    log.info("wrote %s (threshold %.3f sigma, K_eff %.2f)", out, det.thresh_sigma, det.k_eff)
    return out
