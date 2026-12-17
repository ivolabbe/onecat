"""onecat's own catalog run, from a TOML config (onecat run <config.toml>): detection image G, purity threshold, SEP
once, segmentation map grown by rings, and the simple catalog, from native images and weights.

The config names the images and maps every setting onto onecat's dataclasses, one section each:

    name = "uds_lw_1k"                  # products <out>/<name>.fits (G), _segmap, _objects, _cat, _purity.ecsv, ...
    out = "work/onecat"                 # paths relative to the config file
    bank = "sed"                        # "sed": the SED template bank over the bands; "flat": one flat f_nu template

    [data]
    sci = "data/uds_{band}_sci.fits"    # {band}, and {key} from [data.bands] if given as a table
    wht = "data/uds_{band}_wht.fits"
    bands = ["f277w", "f356w", "f444w"] # or a table {band = "key"}
    regions = "data/regions/{band}_regions.geojson"   # exposure region maps; "auto"; omit: one region per band
    region = [x0, y0, width, height]    # optional: a section of the mosaics

    [detect]                            # onecat.DetectConfig
    [segment]                           # onecat.SegmentConfig; "off" for None (ring_snr = "off")
    [catalog]                           # onecat.pipeline.CatalogConfig

The aperpy route (onecat aperpy, aperpy's detection method 'onecat') takes the same steps from an aperpy config.
"""
from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
from astropy.wcs import WCS

from onecat.config import DetectConfig, SegmentConfig
from onecat.pipeline import CatalogConfig, make_catalog
from onecat.templates import Template, covered_bank, default_bank

log = logging.getLogger(__name__)

BANKS = ("sed", "flat")
TOP = {"name", "out", "bank", "cache", "data", "detect", "segment", "catalog"}
DATA = {"sci", "wht", "bands", "regions", "region"}


def _section(cls: type, d: dict[str, Any], name: str) -> Any:
    """A dataclass from a config section: unknown keys raise, "off" stands for None (TOML has no null)."""
    known = {f.name for f in fields(cls)}
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"[{name}]: unknown keys {sorted(unknown)} (known: {sorted(known)})")
    return cls(**{k: None if isinstance(v, str) and v.lower() == "off" else v for k, v in d.items()})


@dataclass
class RunConfig:
    """An onecat run config (RunConfig.load reads the TOML file; paths relative to it).

    Attributes:
        name, out: run name and output directory (G is <out>/<name>.fits, the other products next to it).
        sci, wht: file patterns with {band} and {key}.
        bands: {band: file-name key}.
        regions: pattern of the exposure region maps (regionmap GeoJSON) with {band} and {key}; "auto": built from the
            grizli exposure table next to each science mosaic (<root>_wcs.csv, needs regionmap) into <out>/regions/;
            None: one region per band.
        region: (x0, y0, width, height) of a section in mosaic pixels; None: the whole images.
        cache: section cache (onecat.section.cut_section; default <out>/section).
        bank: "sed" (the SED template bank over the bands, onecat.templates.default_bank) or "flat" (one flat f_nu
            template: an inverse-variance stack of the bands).
        detect, segment, catalog: onecat's settings (DetectConfig, SegmentConfig, CatalogConfig).
    """

    name: str
    out: Path
    sci: str
    wht: str
    bands: dict[str, str]
    regions: str | None = None
    region: tuple[int, int, int, int] | None = None
    cache: Path | None = None
    bank: str = "sed"
    detect: DetectConfig = field(default_factory=DetectConfig)
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    catalog: CatalogConfig = field(default_factory=CatalogConfig)
    source: Path | None = None

    def __post_init__(self) -> None:
        if self.bank not in BANKS:
            raise ValueError(f"bank must be one of {BANKS}, not {self.bank!r}")

    @classmethod
    def load(cls, path: str | Path) -> RunConfig:
        path = Path(path).resolve()
        d = tomllib.loads(path.read_text())
        unknown = set(d) - TOP
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)} (known: {sorted(TOP)})")
        data = d["data"]
        unknown = set(data) - DATA
        if unknown:
            raise ValueError(f"[data]: unknown keys {sorted(unknown)} (known: {sorted(DATA)})")
        rel = lambda p: (path.parent / p).resolve() if not Path(p).is_absolute() else Path(p)
        bands = data["bands"]
        bands = {b.lower(): b.lower() for b in bands} if isinstance(bands, list) else {b.lower(): k for b, k in
                                                                                         bands.items()}
        regions = data.get("regions")
        return cls(name=d["name"], out=rel(d["out"]), sci=str(rel(data["sci"])), wht=str(rel(data["wht"])),
                   bands=bands, regions=None if regions is None else regions if regions == "auto" else str(rel(regions)),
                   region=tuple(int(v) for v in data["region"]) if "region" in data else None,
                   cache=rel(d["cache"]) if "cache" in d else None, bank=d.get("bank", "sed"),
                   detect=_section(DetectConfig, d.get("detect", {}), "detect"),
                   segment=_section(SegmentConfig, d.get("segment", {}), "segment"),
                   catalog=_section(CatalogConfig, d.get("catalog", {}), "catalog"), source=path)

    def files(self) -> dict[str, tuple[str, str]]:
        """{band: (science, weight)} from the patterns."""
        return {b: (self.sci.format(key=k, band=b), self.wht.format(key=k, band=b)) for b, k in self.bands.items()}

    def templates(self) -> list[Template]:
        names = list(self.bands)
        return default_bank(names) if self.bank == "sed" else [Template("flat", np.ones(len(names)))]


def run(cfg: RunConfig) -> Path:
    """The catalog run of a config: the bands with their region maps (bad native pixels removed), the bank cut to the
    templates the bands cover, then onecat.pipeline.make_catalog, written to <out>/<name>.fits and its siblings.
    Returns the path of G."""
    from onecat.noisemaps import load_bands

    files = cfg.files()
    missing = [f for pair in files.values() for f in pair if not Path(f).exists()]
    if missing:
        raise FileNotFoundError(f"images not found: {missing}")
    out = Path(cfg.out) / f"{cfg.name}.fits"
    out.parent.mkdir(parents=True, exist_ok=True)
    log.info("onecat run %s: %d bands (%s), bank %s, %s", cfg.name, len(files), ", ".join(files), cfg.bank,
             "whole images" if cfg.region is None else f"section {cfg.region}")
    bands, header = load_bands(files, cfg.bands, cfg.regions, out.parent, region=cfg.region,
                               cache=cfg.cache or out.parent / "section")
    templates = covered_bank(cfg.templates(), bands.coverage(), cfg.detect.min_coverage)
    bands.wcs = WCS(header)
    det = make_catalog(bands, templates, cfg.detect, cfg.segment, cfg.catalog, path=out, header=header).det
    log.info("wrote %s (%s filter, threshold %.3f sigma)", out, det.filter, det.thresh_sigma)
    return out
