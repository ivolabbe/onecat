"""aperpy drop-in: build the onecat detection image of an aperpy detection group, at the path aperpy reads.

    onecat aperpy <aperpy config dir> <detection nickname> [--filter exact|stack] [--kernels gauss|psf]

reads the aperpy config (read-only): the group's bands, their science and weight images and the output directory,
and writes G with its template map, flag map and meta to

    DIR_CATALOGS/<nickname>_onecat/<nickname>_onecat.fits[.gz]

the detection image aperpy's source_extract.py reads for DETECTION_GROUPS[group]['method'] = 'onecat'. There, SEP
runs on it without a filter at the header threshold DETTHR, and onecat.detection_columns adds det_* to the catalog.

Exact filter (default): the native science images (DETECTION_IMAGES) and their weights (WHT_REPLACE, as in
convolve_images.py), every band with its own kernel: one Gaussian (DETECTION_PARAMS kernelfwhm, or --kernel-fwhm,
which overrides it; without either, onecat's default of 4 px), or, with kernels =
"psf", the band's PSF (DIR_PSFS/<band>_psf.fits) convolved with an exponential source of half-light radius
re_arcsec. Stack filter: the PSF-matched images (<sci>_<KERNEL>-matched.fits, <wht>_<KERNEL>-matched.fits).

The noise QA can also run on its own after the detection, on the products already written (`noise_qa`):

    onecat noise-qa <aperpy config dir> <detection nickname> [--mode full|sample]

The bank (`bank`, --bank, else the group's DETECTION_GROUPS[...]['onecat_bank'] in the config): "sed" (default),
every band of the group with onecat's SED bank (templates.default_bank); "jwst_flat", only the group's JWST bands (the
config's WEBB_FILTERS) with one template, flat f_nu: G is then the linear inverse-variance stack of the JWST bands'
matched-filter S/N. `total_image` (--total-image) also writes the flux stack F and its error (onecat.totals) next to
G as <G>_total.fits and <G>_total_err.fits: flat f_nu over the bands of a one-template bank, else NIRCam 1-5 micron.
`kron_image` (--kron-image) writes aperpy's combined Kron image (kron_image) at the path where source_extract.py
takes an existing one as it is. `region` (--region X0 Y0 W H) runs on a section of the mosaics, into <catalog dir>/<nickname>_onecat_x<X0>_y<Y0>_<W>x<H>/.
"""
from __future__ import annotations

import importlib.util
import logging
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from onecat.bands import Bands
from onecat.config import DetectConfig, SegmentConfig
from onecat.detimage import DetectionImage
from onecat.io import write_detection
from onecat.matched import effective_fwhm, source_kernels
from onecat.pipeline import CatalogConfig, make_catalog
from onecat.templates import Template, covered_bank, default_bank

log = logging.getLogger(__name__)
METHOD = "onecat"
BANKS = ("sed", "jwst_flat")


def group_bank(acfg: ModuleType, bands: list[str], bank: str) -> tuple[list[str], list[Template]]:
    """(bands of the detection, templates): "sed", every band and the default SED bank; "jwst_flat", the bands in
    the config's WEBB_FILTERS and one flat f_nu template."""
    if bank == "sed":
        return bands, default_bank(bands)
    if bank != "jwst_flat":
        raise ValueError(f"bank must be one of {BANKS}, not {bank!r}")
    webb = {b.lower() for b in getattr(acfg, "WEBB_FILTERS", ())}
    jwst = [b for b in bands if b in webb]
    if not jwst:
        raise ValueError("bank 'jwst_flat': no band of the group is in the config's WEBB_FILTERS")
    log.info("bank jwst_flat: one flat f_nu template on the %d JWST bands of the group (%d other bands left out: %s)",
             len(jwst), len(bands) - len(jwst), ", ".join(b for b in bands if b not in webb) or "none")
    return jwst, [Template("jwst_flat", np.ones(len(jwst)))]


def load_config(config_dir: str | Path) -> ModuleType:
    """aperpy's config.py of config_dir, imported as a module (aperpy configs are Python modules)."""
    path = Path(config_dir) / "config.py"
    spec = importlib.util.spec_from_file_location("aperpy_config", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def group_inputs(cfg: ModuleType, nickname: str, kernel: str | None) -> tuple[list[str], dict[str, tuple[str, str]], Path]:
    """(bands, {band: (science, weight)}, output path of G) for an aperpy detection group: the images PSF-matched to
    the band `kernel`, or the native ones (kernel None; the weight as convolve_images.py finds it)."""
    group = cfg.DETECTION_GROUPS[nickname.split("_")[0]]
    bands = [b.lower() for b in group["filters"]]
    skyext = getattr(cfg, "SKYEXT", "")
    files = {}
    for b in bands:
        sci = cfg.DETECTION_IMAGES[b]
        if kernel is None:
            old, new = getattr(cfg, "WHT_REPLACE", (f"sci{skyext}", "wht"))
            wht = sci.replace(cfg.DIR_OUTPUT, cfg.DIR_IMAGES).replace(old, new)
            if wht == sci:
                raise ValueError(f"{sci}: no weight name from WHT_REPLACE {(old, new)}")
            files[b] = (sci, wht)
            continue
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
    two cannot drift; the threshold stays onecat's (purity from the negated data). build's kernel_fwhm argument
    (the command line's --kernel-fwhm) overrides the config's kernel FWHM."""
    dp = getattr(acfg, "DETECTION_PARAMS", None)
    if not dp:
        return cfg, seg_cfg
    if dp.get("kerneltype", "gauss") != "gauss":
        raise ValueError("onecat smooths with a Gaussian: DETECTION_PARAMS kerneltype must be 'gauss'")
    cfg = replace(cfg, kernel_fwhm=float(dp.get("kernelfwhm", cfg.kernel_fwhm)))
    seg_cfg = SegmentConfig(**{k: dp.get(k, getattr(seg_cfg, k)) for k in ("minarea", "deblend_nthresh", "deblend_cont",
                                                                          "clean", "clean_param")})
    return cfg, seg_cfg


def band_kernels(acfg: ModuleType, bands: list[str], re_arcsec: float) -> list:
    """One kernel per band: its PSF (DIR_PSFS/<band>_psf.fits) convolved with an exponential source of half-light
    radius re_arcsec (0: the PSF)."""
    psfs = []
    for b in bands:
        path = Path(acfg.DIR_PSFS) / f"{b}_psf.fits"
        if not path.exists():
            raise FileNotFoundError(f"{path}: kernels='psf' needs the PSF of every band (aperpy's make_psfs.py)")
        psf = fits.getdata(path).astype(float)
        psfs.append(psf[: psf.shape[0] - 1 + psf.shape[0] % 2, : psf.shape[1] - 1 + psf.shape[1] % 2])   # odd size
    kern = source_kernels(psfs, re_arcsec / float(acfg.PIXEL_SCALE))
    for b, k in zip(bands, kern, strict=True):
        log.info("%s kernel: closest Gaussian FWHM %.2f px (overlap %.3f)", b, *effective_fwhm(k))
    return kern


def support_profile(acfg: ModuleType, band: str, kernel_fwhm: float) -> np.ndarray:
    """The PSF of `band` (DIR_PSFS/<band>_psf.fits, odd-sized) convolved with the detection kernel, peak 1: the trace of
    a point source on G, for the PSF support of segment.grow_rings."""
    from scipy.signal import fftconvolve

    from onecat.significance import gaussian_kernel

    path = Path(acfg.DIR_PSFS) / f"{band}_psf.fits"
    if not path.exists():
        raise FileNotFoundError(f"{path}: the PSF support needs the PSF of the match band (aperpy's make_psfs.py)")
    psf = fits.getdata(path).astype(float)
    psf = psf[: psf.shape[0] - 1 + psf.shape[0] % 2, : psf.shape[1] - 1 + psf.shape[1] % 2]
    prof = fftconvolve(psf / psf.sum(), gaussian_kernel(kernel_fwhm), mode="same")
    return prof / prof.max()


def build(config_dir: str | Path, nickname: str, kernel: str | None = None, cfg: DetectConfig = DetectConfig(),
          cat_cfg: CatalogConfig | None = CatalogConfig(), seg_cfg: SegmentConfig = SegmentConfig(),
          kernels: str = "gauss", re_arcsec: float = 0.07, kernel_fwhm: float | None = None,
          regions: str | None = "auto", bank: str | None = None, region: tuple[int, int, int, int] | None = None,
          total_image: bool = False, kron_image: bool | None = None, p_astro: float | None = None,
          thresh_seg: float | None = None, ring_snr: float | str | None = None, ring_psf: bool | None = None) -> Path:
    """Build and write the detection products of an aperpy detection group; returns the path of G.

    Args:
        bank: "sed" (every band, the SED bank) or "jwst_flat" (the JWST bands, one flat f_nu template): group_bank.
            None: the group's 'onecat_bank' in the config, else "sed".
        region: (x0, y0, width, height) in mosaic pixels: a section (exact filter), written into its own directory.
        total_image: also write the flux stack F and its error next to G (onecat.totals.write_total_image).
        p_astro: the catalog threshold's probability that the faintest detections are real (cat_cfg.p_astro). None:
            the group's 'onecat_p_astro' in the config, else cat_cfg's (0.8). The group's 'onecat_debug_products' =
            True sets cat_cfg.debug_products (onecat.debug).
        thresh_seg: grow the segmentation map down to this G (sigma; SegmentConfig.thresh_seg) in place of the
            rings. None: the group's 'onecat_thresh_seg' in the config, else seg_cfg's (default None).
        ring_snr: grow the segmentation map ring by ring while each ring of G is significant at this level
            (SegmentConfig.ring_snr; the source's support); "off": the detection segments. None: the group's
            'onecat_ring_snr', else seg_cfg's (default 3.0, or off when thresh_seg is set).
        ring_psf: with ring_snr, each segment first takes the support its peak implies for a point source: the PSF of
            the match band (DIR_PSFS/<band>_psf.fits) convolved with the detection kernel (support_profile). None:
            the group's 'onecat_ring_psf', else False.
        kron_image: also write aperpy's combined Kron image (write_kron_image), PSF-matched to `kernel` (default the
            config's MATCH_BAND); whole mosaics only. None: the group's 'onecat_kron_image' in the config, else False
            (so that an aperpy run, which calls build with the config alone, writes it too).
        kernel: stack filter: the band the images are PSF-matched to (default the config's MATCH_BAND).
        cfg: cfg.filter "exact" (default) reads the native images, "stack" the PSF-matched ones.
        cat_cfg: the full run (onecat.pipeline.make_catalog): threshold from the negated data (p_astro), SEP once,
            segmentation map and simple catalog next to G. None: G only, at cfg.thresh_sigma.
        kernels: exact filter: "gauss" (one Gaussian of cfg.kernel_fwhm for every band) or "psf" (band_kernels).
        re_arcsec: half-light radius of the exponential source of the "psf" kernels.
        kernel_fwhm: FWHM (px) of the Gaussian kernel, in place of the config's DETECTION_PARAMS kernelfwhm (the
            command line's --kernel-fwhm). None: the config's value, or cfg.kernel_fwhm if the config has none.
        regions: exact filter, noise overlap_regions: the overlap region map of every band. "auto" (default): built
            once from each mosaic's exposure table (<root>_wcs.csv next to the mosaic; needs regionmap) into
            <catalog dir>/regions/; a GeoJSON pattern with {band}; None: every band one region.
    """
    acfg = load_config(config_dir)
    cfg, seg_cfg = detection_params(acfg, cfg, seg_cfg)
    if kernel_fwhm is not None:
        cfg = replace(cfg, kernel_fwhm=float(kernel_fwhm))
    if kernels not in ("gauss", "psf"):
        raise ValueError(f"kernels must be 'gauss' or 'psf', not {kernels!r}")
    exact = cfg.filter == "exact"
    if exact:
        bands, files, out = group_inputs(acfg, nickname, None)
        what = "native images and weights"
    else:
        kernel = kernel or getattr(acfg, "MATCH_BAND", None)
        if kernel is None:
            raise ValueError("pass kernel= (the band the images are PSF-matched to): the aperpy config has no MATCH_BAND")
        bands, files, out = group_inputs(acfg, nickname, kernel.lower())
        what = "PSF-matched images (run aperpy's convolve_images.py first)"
    bands, templates = group_bank(acfg, bands, bank or group_option(acfg, nickname, "onecat_bank", "sed"))
    files = {b: files[b] for b in bands}
    missing = [f for pair in files.values() for f in pair if not Path(f).exists()]
    if missing:
        raise FileNotFoundError(f"{what} not found: {missing}")
    if region is not None and not exact:
        raise ValueError("region: exact filter only")
    kern = band_kernels(acfg, bands, re_arcsec) if exact and kernels == "psf" else None
    header = WCS(fits.getheader(files[bands[0]][0])).to_header()
    if exact:                                                       # with region maps; bad native pixels removed
        from onecat.noisemaps import load_bands

        regions_dir = out.parent                                    # region maps of the whole mosaics, shared
        if region is not None:
            x0, y0, w, h = region
            out = out.parent.parent / f"{out.parent.name}_x{x0}_y{y0}_{w}x{h}" / out.name
        b, head = load_bands(files, {k: k for k in files}, regions, regions_dir, region=region,
                             cache=out.parent / "section")
        if region is not None:
            header = head
    else:
        b = Bands.from_fits(files).remove_bad_pixels()              # every build leaves out the same pixels
    templates = covered_bank(templates, b.coverage(), cfg.min_coverage)
    p_astro = p_astro if p_astro is not None else group_option(acfg, nickname, "onecat_p_astro", None)
    if cat_cfg is not None and p_astro is not None:
        cat_cfg = replace(cat_cfg, p_astro=float(p_astro))
    if cat_cfg is not None and group_option(acfg, nickname, "onecat_debug_products", False):
        cat_cfg = replace(cat_cfg, debug_products=True)
    thresh_seg = thresh_seg if thresh_seg is not None else group_option(acfg, nickname, "onecat_thresh_seg", None)
    ring_snr = ring_snr if ring_snr is not None else group_option(acfg, nickname, "onecat_ring_snr", None)
    if thresh_seg is not None:
        seg_cfg = replace(seg_cfg, thresh_seg=float(thresh_seg), ring_snr=None)   # a fixed level replaces the rings
    if ring_snr is not None:
        seg_cfg = replace(seg_cfg, ring_snr=None if str(ring_snr).lower() == "off" else float(ring_snr))
    ring_psf = ring_psf if ring_psf is not None else bool(group_option(acfg, nickname, "onecat_ring_psf", False))
    profile = None
    if seg_cfg.ring_snr is not None and ring_psf:
        band = (kernel or getattr(acfg, "MATCH_BAND", None) or "f444w").lower()
        profile = support_profile(acfg, band, cfg.kernel_fwhm)
    out.parent.mkdir(parents=True, exist_ok=True)
    if cat_cfg is None:
        det = DetectionImage.build(b, templates, cfg, kernels=kern)
        write_detection(det, out, header=header)
        from onecat.io import sibling
        from onecat.noiseqa import detection_qa

        detection_qa(b, det, sibling(out, "_noise_qa"))
    else:
        b.wcs = WCS(header)
        det = make_catalog(b, templates, cfg, seg_cfg, cat_cfg, path=out, header=header, kernels=kern,
                           support_profile=profile).det
    log.info("wrote %s (%s filter, threshold %.3f sigma)", out, det.filter, det.thresh_sigma)
    if total_image:
        from onecat.io import sibling
        from onecat.totals import write_total_image

        weights = templates[0].weights if len(templates) == 1 else None    # one template: its own bands and weights
        paths = write_total_image(b, det, sibling(out, "_total.fits"), weights, header=header)
        log.info("wrote the flux stack %s and its error %s", *paths)
    if kron_image is None:
        kron_image = region is None and bool(group_option(acfg, nickname, "onecat_kron_image", False))
    if kron_image:
        if region is not None:
            raise ValueError("kron_image: whole mosaics only (aperpy reads it at one path)")
        write_kron_image(acfg, nickname, det, (kernel or acfg.MATCH_BAND).lower(), regions, regions_dir)
    return out


def write_kron_image(acfg: ModuleType, nickname: str, det: DetectionImage, kernel: str, regions: str | None,
                     regions_dir: Path) -> list[Path]:
    """aperpy's combined Kron image, made by onecat: the flat f_nu inverse-variance stack of the bands
    KRON_COMBINED_BANDS PSF-matched to `kernel` (aperpy's noise_equalized: sum(sci wht) / sum(wht)), with every band's
    rms 1/sqrt(wht) rescaled by its noise factors of G (per overlap region). Written as
    DIR_CATALOGS/<group>_onecat/<kernel>/<group>_KRON_K<kernel>_{optavg,opterr,noise-equal}.fits[.gz], where
    source_extract.py takes an existing Kron image as it is. Every Kron band must be a band of G."""
    from onecat.noisemaps import load_bands
    from onecat.totals import total_image

    group = nickname.split("_")[0]
    kron = [b.lower() for b in acfg.KRON_COMBINED_BANDS[group]]
    missing = [b for b in kron if b not in det.bands]
    if missing:
        raise ValueError(f"Kron bands {missing} are not bands of G: onecat has no noise factors for them")
    _, mfiles, _ = group_inputs(acfg, nickname, kernel)
    files = {b: mfiles[b] for b in kron}
    absent = [f for pair in files.values() for f in pair if not Path(f).exists()]
    if absent:
        raise FileNotFoundError(f"PSF-matched images not found (aperpy's convolve_images.py): {absent}")
    mb, header = load_bands(files, {b: b for b in kron}, regions, regions_dir)
    sub = replace(det, bands=kron, noise=[det.noise[det.bands.index(b)] for b in kron])
    flux, err = total_image(mb, sub, np.ones(len(kron)))
    header["KRONBND"] = (",".join(kron), "onecat Kron stack: bands")
    header["KRONPSF"] = (kernel, "onecat Kron stack: PSF-matched to")
    base = Path(acfg.DIR_CATALOGS) / f"{group}_{METHOD}" / kernel / f"{group}_KRON_K{kernel}"
    base.parent.mkdir(parents=True, exist_ok=True)
    gz = ".gz" if getattr(acfg, "IS_COMPRESSED", False) else ""
    paths = []
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = flux / err
    for suffix, data in (("_optavg", flux), ("_opterr", err), ("_noise-equal", snr)):
        path = Path(f"{base}{suffix}.fits{gz}")
        fits.PrimaryHDU(data.astype(np.float32), header).writeto(path, overwrite=True)
        paths.append(path)
    log.info("wrote the Kron image of %d bands PSF-matched to %s: %s", len(kron), kernel, paths[0])
    return paths


def group_option(acfg: ModuleType, nickname: str, key: str, default: object) -> object:
    """DETECTION_GROUPS[group][key] of the aperpy config, else default."""
    return acfg.DETECTION_GROUPS[nickname.split("_")[0]].get(key, default)


def noise_qa(config_dir: str | Path, nickname: str, mode: str = "full", regions: str | None = "auto",
             out: str | Path | None = None) -> list[Path]:
    """The noise QA of a detection already written by `build` (exact filter), on its own: G and its meta (noise
    factors, kernels) from DIR_CATALOGS/<nickname>_onecat/, the bands of G from the config, with their region maps
    and bad pixels removed as in `build`. mode: "full" (default: the whole mosaic) or "sample" (noiseqa.qa_windows).
    out: default <G>_noise_qa next to G, as the pipeline writes it. Returns the paths written."""
    from onecat.io import read_detection, sibling
    from onecat.noisemaps import load_bands
    from onecat.noiseqa import detection_qa

    acfg = load_config(config_dir)
    _, files, g_path = group_inputs(acfg, nickname, None)
    if not g_path.exists():
        raise FileNotFoundError(f"{g_path}: no detection image; run onecat aperpy first")
    det = read_detection(g_path)
    if det.filter != "exact":
        raise ValueError(f"{g_path}: the noise QA needs the exact filter, not {det.filter!r}")
    missing = [b for b in det.bands if b not in files]
    if missing:
        raise ValueError(f"{g_path}: bands {missing} of G are not in the group {nickname} of the config")
    b, _ = load_bands({k: files[k] for k in det.bands}, {k: k for k in det.bands}, regions, g_path.parent)
    return detection_qa(b, det, out if out is not None else sibling(g_path, "_noise_qa"), mode=mode)


def bench(config_dir: str | Path, nickname: str, out: str | Path | None = None, size: int = 4096,
          nodes: list[tuple[str, int, float]] | None = None, threads: list[int] | None = None,
          regions: str | None = "auto", bank: str | None = None) -> Path:
    """onecat.bench on one window of an aperpy detection group (exact filter, as `build`, with its `bank`): the
    threads and strip_rows for the whole mosaic on each node. Default output: <catalog dir>/bench/; returns the path
    of bench.json."""
    from onecat.bench import run_bench, write_bench
    from onecat.noisemaps import load_bands

    acfg = load_config(config_dir)
    cfg, seg_cfg = detection_params(acfg, DetectConfig(), SegmentConfig())
    bands, files, g_path = group_inputs(acfg, nickname, None)
    bands, templates = group_bank(acfg, bands, bank or group_option(acfg, nickname, "onecat_bank", "sed"))
    files = {b: files[b] for b in bands}
    missing = [f for pair in files.values() for f in pair if not Path(f).exists()]
    if missing:
        raise FileNotFoundError(f"native images and weights not found: {missing}")
    b, _ = load_bands(files, {k: k for k in files}, regions, g_path.parent)
    res = run_bench(b, templates, cfg, seg_cfg, size=size, nodes=nodes, threads=threads)
    paths = write_bench(res, Path(out) if out is not None else g_path.parent / "bench")
    log.info("wrote %s", ", ".join(str(p) for p in paths))
    return paths[0]

