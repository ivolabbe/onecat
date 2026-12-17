"""Noise maps for other packages: onecat's noise model, written out as images.

    onecat noise-maps <config.toml>                       # onecat config ([data], [detect], [maps])
    onecat noise-maps <aperpy config dir> <nickname>      # the bands, images and weights of an aperpy detection group

For every band, from the same measurement as detection's noise "overlap_regions" (detimage.measure_region_noise: bad native
pixels removed, blank sky of the band and of a first union G, one factor and one sky per exposure region, small
regions from their nearest measured region):

    <band>_sci_skysub.fits   science minus the sky of each exposure region (RegionNoise.sky)
    <band>_wht_pixel.fits    1 / rms_pixel^2: weights whose 1/sqrt is the noise of single pixels in each region
    <band>_wht_kernel.fits   1 / rms_kernel^2: weights whose 1/sqrt, put through the detection kernel's matched filter,
                             gives the measured noise at that scale (the pixel correlations included)
    <band>_rms_pixel.fits, <band>_rms_kernel.fits   the same as rms (products "rms_pixel", "rms_kernel")
    <band>_noise_regions.ecsv   per exposure region: blank pixels, measured or borrowed from which region, factor at
                             the kernel and the pixel scale, their ratio kappa, sky
    phot_sci.fits            product "phot", one image for all bands: the photometry image, their inverse-variance flux
                             stack sum_b t_b sci_b / rms_b^2 / sum_b t_b^2 / rms_b^2 (rms at the kernel scale, band
                             weights t_b from [maps] phot_weights, default 1: flat f_nu), e.g. the high-resolution
                             template image of a template-fitting code; no detection image is built or written
    phot_wht.fits            its weight sum_b t_b^2 / rms_kernel_b^2 (1/sqrt: its noise at the kernel scale)
    noise_maps.json          the run: code version, config, kernel, per band the summary
    noise_qa/                the noise QA of every band and their stack (onecat.noiseqa: maps, width and offset
                             against the weight)

Pixels without data: sci 0, weight 0, rms inf; bad native pixels count as without data. The images keep the WCS of
the input. A package that thresholds the S/N of single pixels takes wht_pixel; one that smooths with the detection
kernel (FWHM DetectConfig.kernel_fwhm) and thresholds the matched-filter S/N takes wht_kernel.
"""
from __future__ import annotations

import json
import logging
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from onecat.bands import Bands
from onecat.config import DetectConfig
from onecat.logs import check
from onecat.noise import NoiseFactors, background_corrected, rescaled_rms

log = logging.getLogger(__name__)

PRODUCTS = ("sci", "wht_pixel", "wht_kernel", "rms_pixel", "rms_kernel")
STACK_PRODUCTS = ("phot",)   # one image of all bands (phot_image)
DEFAULT_PRODUCTS = ("sci", "wht_pixel", "wht_kernel")
FILE_NAMES = {"sci": "sci_skysub"}


@dataclass
class BandNoiseMaps:
    """The noise maps of one band (noise_maps).

    Attributes:
        name: Band name.
        sci: Science minus the sky of each exposure region (float32; 0 without data).
        rms_pixel: Noise of single pixels: 1 / sqrt(wht) times the region's pixel-scale factor (inf without data).
        rms_kernel: 1 / sqrt(wht) times the region's kernel-scale factor (inf without data).
        table: One row per exposure region present (columns in the module docstring).
        noise: The band's NoiseFactors (for the noise QA, onecat.noiseqa).
    """

    name: str
    sci: np.ndarray
    rms_pixel: np.ndarray
    rms_kernel: np.ndarray
    table: Table
    noise: NoiseFactors | None = None

    def product(self, kind: str) -> np.ndarray:
        """One of PRODUCTS as an image (float32)."""
        if kind == "sci":
            return self.sci
        rms = {"pixel": self.rms_pixel, "kernel": self.rms_kernel}[kind.split("_")[1]]
        if kind.startswith("rms"):
            return rms
        return np.where(np.isfinite(rms), 1.0 / np.where(np.isfinite(rms), rms, 1.0) ** 2, 0.0).astype(np.float32)

    def summary(self) -> dict:
        t = self.table
        m = t["measured"]
        fk, fp = np.asarray(t["factor_kernel"][m]), np.asarray(t["factor_pixel"][m])
        return {"regions": len(t), "measured": int(m.sum()),
                "factor_kernel_median": round(float(np.median(fk)), 4) if len(fk) else None,
                "factor_pixel_median": round(float(np.median(fp)), 4) if len(fp) else None,
                "kappa_median": round(float(np.median(fk / fp)), 4) if len(fk) else None,
                "sky_rms": float(np.std(t["sky"])) if len(t) else None}


def noise_maps(bands: Bands, cfg: DetectConfig = DetectConfig(), bank: Sequence | None = None,
               kernels: Sequence[np.ndarray] | None = None) -> list[BandNoiseMaps]:
    """The noise maps of every band (see the module docstring).

    Args:
        bands: The bands, bad native pixels removed (Bands.remove_bad_pixels), with exposure region maps (a band
            without one is one region, with a warning).
        cfg: Detection settings: kernel_fwhm, region_min_pixels, subtract_sky (False: sci as it is).
        bank: Templates of the first union G that masks the sources (default: default_bank of the bands, the templates
            the bands cover).
        kernels: One detection kernel per band (default: the Gaussian of cfg.kernel_fwhm).
    """
    from onecat.detimage import measure_region_noise
    from onecat.matched import gaussian_kernels
    from onecat.templates import covered_bank, default_bank

    if bands.bad is None:
        log.warning("no bad pixels removed from the bands (Bands.remove_bad_pixels): single bad pixels widen the "
                    "noise and bias the sky")
    kern = (gaussian_kernels(len(bands.names), cfg.kernel_fwhm) if kernels is None
            else [np.asarray(k, float) / np.sum(k) for k in kernels])
    bank = covered_bank(default_bank(bands.names), bands.coverage(), cfg.min_coverage) if bank is None else bank
    measured = measure_region_noise(bands, bank, kern, replace(cfg, noise="overlap_regions", noise_scale="kernel"),
                                    pixel=True)
    out = []
    for i, (name, r) in enumerate(zip(bands.names, measured, strict=True)):
        sci, wht = bands.read_band(i)
        reg = bands.region_window(i)
        sci = background_corrected(sci, r.noise, reg, wht)
        rms_kernel = rescaled_rms(wht, r.noise, reg)
        if r.pixel is None:
            check(log, False, "%s: no pixel-scale noise measured (too few blank pixels); rms_pixel is the kernel-scale "
                  "rms", name)
            rms_pixel = rms_kernel
            table = Table(names=("region", "n_blank", "measured", "neighbor", "factor_kernel", "factor_pixel",
                                 "kappa", "sky"), dtype=(int, int, bool, int, float, float, float, float))
        else:
            pix = NoiseFactors(np.array([]), np.array([r.pixel.fallback]),
                               region_factors=None if reg is None else r.pixel.factors)
            rms_pixel = rescaled_rms(wht, pix, reg)
            table = region_table(r.kernel, r.pixel, r.labels, r.noise.region_sky)
        out.append(BandNoiseMaps(name=name, sci=np.where(wht > 0, sci, 0.0).astype(np.float32),
                                 rms_pixel=rms_pixel, rms_kernel=rms_kernel, table=table, noise=r.noise))
        s = out[-1].summary()
        log.info("%s: %d exposure regions (%d measured): factor %s at the kernel scale, %s at the pixel scale "
                 "(kappa %s); sky rms over the regions %.3g", name, s["regions"], s["measured"],
                 s["factor_kernel_median"], s["factor_pixel_median"], s["kappa_median"], s["sky_rms"] or 0.0)
        if s["kappa_median"] is not None:
            from onecat.logs import check_range

            check_range(log, f"{name}: kernel-to-pixel noise ratio kappa", s["kappa_median"], 0.9, 2.5,
                        why="1 for white noise; drizzled mosaics correlate their pixels (UDS LW at 40 mas: 1.8)")
    return out


def region_table(kernel, pixel, labels: np.ndarray, sky: np.ndarray | None) -> Table:
    """Per exposure region present in `labels`: blank pixels, measured or not, the region whose values it took,
    factors at the kernel and pixel scale, kappa, and the sky (0 without sky subtraction)."""
    ids = np.unique(labels[labels >= 0])
    fk, fp = kernel.factors[ids], pixel.factors[ids]
    return Table({"region": ids, "n_blank": kernel.n_blank[ids], "measured": kernel.measured[ids],
                  "neighbor": kernel.neighbor[ids], "factor_kernel": fk, "factor_pixel": fp, "kappa": fk / fp,
                  "sky": np.zeros(len(ids)) if sky is None else np.asarray(sky)[ids]})


def phot_image(maps: Sequence[BandNoiseMaps], weights: Mapping[str, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The photometry image of the bands and its weight (float32; 0 without data): the inverse-variance flux stack
    (onecat.stack) of their science with the kernel-scale rms, sum_b t_b sci_b / rms_b^2 / sum_b t_b^2 / rms_b^2, and
    sum_b t_b^2 / rms_b^2. Band weights t_b from `weights` (a band not named there gets 0); default 1 for every band,
    flat f_nu in the bands' flux unit. The bands must share one PSF (PSF-matched)."""
    from onecat.stack import weighted_sums

    t = np.ones(len(maps)) if weights is None else np.array([float(weights.get(m.name, 0.0)) for m in maps])
    if not np.any(t > 0):
        raise ValueError(f"phot_weights give no band a positive weight: {dict(weights or {})}")
    num, den = weighted_sums([m.sci for m in maps], [m.rms_kernel for m in maps], t)
    good = den > 0
    sci = np.where(good, num / np.where(good, den, 1.0), 0.0).astype(np.float32)
    return sci, den.astype(np.float32)


def write_noise_maps(maps: Sequence[BandNoiseMaps], out: str | Path, header: fits.Header | None = None,
                     products: Sequence[str] = DEFAULT_PRODUCTS, meta: Mapping | None = None,
                     phot_weights: Mapping[str, float] | None = None) -> list[Path]:
    """Write the products of every band (FITS with the input's WCS header), its region table and noise_maps.json;
    with "phot" in products also the photometry image of all bands (phot_image, band weights phot_weights)."""
    from onecat.strategy import code_version

    unknown = set(products) - set(PRODUCTS) - set(STACK_PRODUCTS)
    if unknown:
        raise ValueError(f"unknown products {sorted(unknown)}; known {list(PRODUCTS) + list(STACK_PRODUCTS)}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    version = code_version()
    written = []
    for m in maps:
        for kind in (k for k in products if k in PRODUCTS):
            hdr = fits.Header() if header is None else header.copy()
            hdr["ONC_BAND"] = (m.name, "band")
            hdr["ONC_PROD"] = (kind, "onecat noise-maps product")
            hdr["ONC_VER"] = (str(version)[:60], "onecat code version")
            path = out / f"{m.name}_{FILE_NAMES.get(kind, kind)}.fits"
            fits.PrimaryHDU(m.product(kind), header=hdr).writeto(path, overwrite=True)
            written.append(path)
        path = out / f"{m.name}_noise_regions.ecsv"
        m.table.write(path, overwrite=True)
        written.append(path)
    if "phot" in products:
        weights = {m.name: 1.0 for m in maps} if phot_weights is None else dict(phot_weights)
        images = dict(zip(("sci", "wht"), phot_image(maps, weights)))
        for kind, image in images.items():
            hdr = fits.Header() if header is None else header.copy()
            hdr["ONC_PROD"] = (f"phot_{kind}", "onecat noise-maps product")
            hdr["ONC_BNDS"] = (",".join(b for b, w in weights.items() if w > 0), "bands in the photometry image")
            hdr["ONC_WTS"] = (",".join(f"{w:g}" for w in weights.values() if w > 0), "their weights t_b")
            hdr["ONC_VER"] = (str(version)[:60], "onecat code version")
            path = out / f"phot_{kind}.fits"
            fits.PrimaryHDU(image, header=hdr).writeto(path, overwrite=True)
            written.append(path)
        meta = {**(meta or {}), "phot_weights": weights}
    doc = {"code_version": version, "products": list(products), **(meta or {}),
           "bands": {m.name: m.summary() for m in maps}}
    (out / "noise_maps.json").write_text(json.dumps(doc, indent=1, default=str))
    written.append(out / "noise_maps.json")
    log.info("wrote %s: %s per band, region tables, noise_maps.json", out, ", ".join(products))
    return written


@dataclass
class NoiseMapsConfig:
    """An onecat noise-maps config (NoiseMapsConfig.load reads the TOML file; paths relative to it).

    Attributes:
        name, out: run name and output directory.
        sci, wht: file patterns with {key} and {band} ([data], as in the strategy and noise-check configs).
        bands: {band: file-name key}.
        regions: pattern of the region maps (regionmap GeoJSON) with {key} and {band}; "auto": built from the grizli
            exposure table next to each science mosaic (<root>_wcs.csv, needs regionmap); None: one region per band.
        region: (x0, y0, width, height) of a section in mosaic pixels; None: the whole mosaics.
        cache: section cache (onecat.section.cut_section; default <out>/section).
        products: the images to write (PRODUCTS, and "phot" for the photometry image of all bands).
        phot_weights: {band: t_b} of the photometry image; None: 1 for every band.
        detect: DetectConfig (kernel_fwhm, region_min_pixels, subtract_sky).
    """

    name: str
    out: Path
    sci: str
    wht: str
    bands: dict[str, str]
    regions: str | None = None
    region: tuple[int, int, int, int] | None = None
    cache: Path | None = None
    products: list[str] = field(default_factory=lambda: list(DEFAULT_PRODUCTS))
    phot_weights: dict[str, float] | None = None
    detect: DetectConfig = field(default_factory=DetectConfig)
    source: Path | None = None

    @classmethod
    def load(cls, path: str | Path) -> NoiseMapsConfig:
        path = Path(path).resolve()
        d = tomllib.loads(path.read_text())
        rel = lambda p: (path.parent / p).resolve() if not Path(p).is_absolute() else Path(p)
        data, maps = d["data"], d.get("maps", {})
        unknown = set(maps) - {"products", "phot_weights"}
        if unknown:
            raise ValueError(f"[maps]: unknown keys {sorted(unknown)}")
        regions = data.get("regions")
        return cls(name=d["name"], out=rel(d["out"]), sci=str(rel(data["sci"])), wht=str(rel(data["wht"])),
                   bands={b.lower(): k for b, k in data["bands"].items()},
                   regions=None if regions is None else regions if regions == "auto" else str(rel(regions)),
                   region=tuple(int(v) for v in data["region"]) if "region" in data else None,
                   cache=rel(d["cache"]) if "cache" in d else None, products=list(maps.get("products",
                                                                                           DEFAULT_PRODUCTS)),
                   phot_weights=({b.lower(): float(w) for b, w in maps["phot_weights"].items()}
                                 if "phot_weights" in maps else None),
                   detect=DetectConfig(**d.get("detect", {})), source=path)


def wcs_table(sci: str | Path) -> Path:
    """The grizli exposure table of a science mosaic: <root>_wcs.csv for <root>_drc_sci[...].fits[.gz]."""
    path = Path(sci).resolve()                       # a run directory links the mosaics under other names
    name = path.name
    root = name.split("_drc_sci")[0] if "_drc_sci" in name else name.split("_drz_sci")[0]
    return path.with_name(f"{root}_wcs.csv")


def region_geojson(band: str, sci: str | Path, regions: str | None, key: str, out: Path) -> Path | None:
    """The GeoJSON region map of a band: from the pattern, or with regions "auto" built once from the mosaic's
    exposure table into <out>/regions/<band>_regions.geojson (None: no map)."""
    from onecat.background import build_region_map

    if regions is None:
        return None
    if regions != "auto":
        return Path(regions.format(key=key, band=band))
    geo = out / "regions" / f"{band}_regions.geojson"
    if geo.exists():
        return geo
    table = wcs_table(sci)
    if not table.exists():
        check(log, False, "%s: regions 'auto' but no exposure table %s; the band is one region", band, table)
        return None
    geo.parent.mkdir(parents=True, exist_ok=True)
    return build_region_map(table, geo, name=band.upper())


def load_bands(files: Mapping[str, tuple[str, str]], keys: Mapping[str, str], regions: str | None, out: Path,
               region: tuple[int, int, int, int] | None = None, cache: Path | None = None) -> tuple[Bands, fits.Header]:
    """The bands (bad native pixels removed) with their region maps, and the WCS header of the maps: a section
    (cut_section, cached) or the whole mosaics."""
    from onecat.background import rasterize_regions
    from onecat.parallel import n_band_threads, thread_map
    from onecat.section import cut_section

    names = list(files)
    geos = dict(zip(names, thread_map(lambda b: region_geojson(b, files[b][0], regions, keys[b], out), names,
                                      n_band_threads()), strict=True))
    geos = {b: g for b, g in geos.items() if g is not None}
    wcs = WCS(fits.getheader(next(iter(files.values()))[0]))
    if region is not None:
        x0, y0, w, h = region
        bands = cut_section(files, region, cache or out / "section", geos or None)
        header = wcs[y0:y0 + h, x0:x0 + w].to_header()
    else:
        ny, nx = fits.getdata(next(iter(files.values()))[0], memmap=True).shape

        def raster(b: str) -> np.ndarray:             # whole mosaics: rasterized once to disk, memory-mapped
            npy = out / "regions" / f"{b}_regions_{ny}x{nx}.npy"
            if not npy.exists() or npy.stat().st_mtime < geos[b].stat().st_mtime:
                npy.parent.mkdir(parents=True, exist_ok=True)
                np.save(npy, rasterize_regions(geos[b], WCS(fits.getheader(files[b][0])), 0, 0, nx, ny).regions)
                log.info("%s: region map rasterized onto %d x %d px: %s", b, nx, ny, npy)
            return np.load(npy, mmap_mode="r")

        maps = dict(zip(geos, thread_map(raster, list(geos), n_band_threads(ny * nx)), strict=True))
        bands = Bands.from_fits(files, regions=maps or None)
        header = wcs.to_header()
    return bands.remove_bad_pixels(), header


def run(cfg: NoiseMapsConfig) -> list[Path]:
    """The noise maps of an onecat config."""
    files = {b: (cfg.sci.format(key=k, band=b), cfg.wht.format(key=k, band=b)) for b, k in cfg.bands.items()}
    bands, header = load_bands(files, cfg.bands, cfg.regions, Path(cfg.out), cfg.region, cfg.cache)
    maps = noise_maps(bands, cfg.detect)
    paths = write_noise_maps(maps, cfg.out, header, cfg.products,
                             meta={"name": cfg.name, "config": str(cfg.source), "region": cfg.region,
                                   "kernel_fwhm": cfg.detect.kernel_fwhm, "subtract_sky": cfg.detect.subtract_sky,
                                   "regions": cfg.regions},
                             phot_weights=cfg.phot_weights)
    return paths + maps_qa(bands, maps, cfg.detect, cfg.out)


def run_aperpy(config_dir: str | Path, nickname: str, out: str | Path | None = None, regions: str | None = "auto",
               products: Sequence[str] = DEFAULT_PRODUCTS, cfg: DetectConfig = DetectConfig(),
               kernel_fwhm: float | None = None, region: tuple[int, int, int, int] | None = None) -> list[Path]:
    """The noise maps of an aperpy detection group: its bands, native science images and weights (as for
    `onecat aperpy`), the kernel FWHM of the config's DETECTION_PARAMS (or kernel_fwhm). Default output:
    DIR_CATALOGS/<nickname>_onecat/noise_maps."""
    from onecat.adapters.aperpy import detection_params, group_inputs, load_config
    from onecat.config import SegmentConfig

    acfg = load_config(config_dir)
    cfg, _ = detection_params(acfg, cfg, SegmentConfig())
    if kernel_fwhm is not None:
        cfg = replace(cfg, kernel_fwhm=float(kernel_fwhm))
    names, files, g_path = group_inputs(acfg, nickname, None)
    missing = [f for pair in files.values() for f in pair if not Path(f).exists()]
    if missing:
        raise FileNotFoundError(f"native images and weights not found: {missing}")
    out = Path(out) if out is not None else g_path.parent / "noise_maps"
    bands, header = load_bands(files, {b: b for b in names}, regions, out, region)
    maps = noise_maps(bands, cfg)
    paths = write_noise_maps(maps, out, header, products,
                             meta={"aperpy_config": str(Path(config_dir).resolve()), "nickname": nickname,
                                   "region": region, "kernel_fwhm": cfg.kernel_fwhm,
                                   "subtract_sky": cfg.subtract_sky, "regions": regions})
    return paths + maps_qa(bands, maps, cfg, out)


def maps_qa(bands: Bands, maps: Sequence[BandNoiseMaps], cfg: DetectConfig, out: str | Path) -> list[Path]:
    """The noise QA of the maps (onecat.noiseqa: every band and the stack of the bands; no G) in <out>/noise_qa."""
    from onecat.matched import gaussian_kernels
    from onecat.noiseqa import noise_qa, write_noise_qa

    qa = noise_qa(bands, [m.noise for m in maps], gaussian_kernels(len(bands.names), cfg.kernel_fwhm))
    return write_noise_qa(qa, Path(out) / "noise_qa", f"Noise QA of the noise maps: bands "
                          f"{', '.join(b.upper() for b in bands.names)}; Gaussian kernel FWHM {cfg.kernel_fwhm:g} px")
