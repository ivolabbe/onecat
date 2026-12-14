"""A section: the same pixel region cut from the mosaics of every band, cached as arrays.

Cutting reads every mosaic whole (about a minute per band for compressed 40 mas mosaics), so the cuts are saved
as <cache>/<band>_{sci,wht}.npy with a manifest (section.json: the region and, per band, path, size and modification
time of the two mosaics). A cut is reused while its mosaics are unchanged. A cache directory holds one region: a
cached cut of another region is an error, never overwritten.
"""
from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from astropy.io import fits

from onecat.bands import Bands

log = logging.getLogger(__name__)


def _stat(sci: Path, wht: Path) -> dict[str, list]:
    return {k: [str(f), f.stat().st_size, int(f.stat().st_mtime)] for k, f in (("sci", sci), ("wht", wht))}


def cut_section(files: Mapping[str, tuple[str | Path, str | Path]], region: tuple[int, int, int, int],
                cache: str | Path, regions: Mapping[str, str | Path] | None = None,
                layout: str | Path | None = None) -> Bands:
    """The bands of a region, from the cache where it is current, else cut from the mosaics and cached.

    Args:
        files: {band: (science mosaic, weight mosaic)} (FITS, primary HDU; .gz allowed).
        region: (x0, y0, width, height) in mosaic pixels, zero-based.
        cache: directory of the cuts of this region.
        regions: {band: exposure region map (regionmap GeoJSON)}: rasterized onto the region with the science mosaic's
            WCS (background.rasterize_regions) and cached as <band>_regions.npy; the bands carry them
            (Bands.regions) for the detection noise "overlap_regions".
        layout: instead of `regions`, a field of exposure tables (onecat.layout.field_dir, e.g. "uds_n3.0"): every
            band's overlap region map and exposure-time map from its exposure table on the field's mosaic grid
            (layout.exposure_layout), cached as <band>_regions.npy and <band>_texp.npy (Bands.regions, Bands.texp).

    Returns:
        Bands in memory (float32; non-finite science set to 0 with weight 0).
    """
    x0, y0, w, h = (int(v) for v in region)
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    man_file = cache / "section.json"
    man = json.loads(man_file.read_text()) if man_file.exists() else {"region": [x0, y0, w, h], "bands": {}}
    if man["region"] != [x0, y0, w, h]:
        raise ValueError(f"{cache} holds the cuts of region {man['region']}; this run asks for {[x0, y0, w, h]}. "
                         "Give every region its own cache directory")
    before = json.dumps(man, sort_keys=True)
    scis, whts = {}, {}
    for band, (fs, fw) in files.items():
        fs, fw = Path(fs), Path(fw)
        cs, cw = cache / f"{band}_sci.npy", cache / f"{band}_wht.npy"
        have = cs.exists() and cw.exists()
        src = _stat(fs, fw) if fs.exists() and fw.exists() else None
        if have and (src is None or man["bands"].get(band) == src):
            sci, wht = np.load(cs), np.load(cw)
        else:
            if src is None:
                raise FileNotFoundError(f"{band}: no cached cut in {cache} and no mosaics {fs}, {fw}")
            log.info("%s: cutting %s", band, "again (its mosaic changed)" if have else f"x {x0} y {y0}, {w} x {h} px")
            sci = np.asarray(fits.getdata(fs)[y0:y0 + h, x0:x0 + w], np.float32)
            wht = np.asarray(fits.getdata(fw)[y0:y0 + h, x0:x0 + w], np.float32)
            if sci.shape != (h, w):
                raise ValueError(f"{band}: region {region} reaches outside the mosaic {fs}")
            np.save(cs, sci)
            np.save(cw, wht)
            man["bands"][band] = src
        if sci.shape != (h, w):
            raise ValueError(f"{cs}: shape {sci.shape}, not {(h, w)}")
        bad = ~np.isfinite(sci) | ~np.isfinite(wht)
        scis[band] = np.where(bad, 0.0, sci).astype(np.float32)
        whts[band] = np.where(bad, 0.0, wht).astype(np.float32)
    if regions and layout is not None:
        raise ValueError("give region maps (regions) or a layout field (layout), not both")
    region_maps, texp_maps = {}, {}
    if layout is not None:
        region_maps, texp_maps = _layout_maps(list(files), layout, (x0, y0, w, h), cache, man)
    for band, geo in (regions or {}).items():
        geo = Path(geo)
        cr = cache / f"{band}_regions.npy"
        key = f"regions:{band}"
        src = {"geojson": [str(geo), geo.stat().st_size, int(geo.stat().st_mtime)]} if geo.exists() else None
        if cr.exists() and (src is None or man["bands"].get(key) == src):
            region_maps[band] = np.load(cr)
            continue
        if src is None:
            raise FileNotFoundError(f"{band}: no cached region map in {cache} and no region map {geo}")
        from astropy.wcs import WCS

        from onecat.background import rasterize_regions

        rr = rasterize_regions(geo, WCS(fits.getheader(files[band][0])), x0, y0, w, h)
        log.info("%s: %d exposure regions from %s, %.1f%% of the section", band, len(rr.frames), geo.name,
                 100 * float((rr.regions >= 0).mean()))
        np.save(cr, rr.regions)
        man["bands"][key] = src
        region_maps[band] = rr.regions
    if json.dumps(man, sort_keys=True) != before or not man_file.exists():
        tmp = cache / f"section.json.{os.getpid()}"                  # atomic: jobs that share a cache start together
        tmp.write_text(json.dumps(man, indent=1))
        os.replace(tmp, man_file)
    return Bands.from_arrays(scis, whts=whts, regions=region_maps or None, texp=texp_maps or None)


def _layout_maps(bands: list[str], field: str | Path, region: tuple[int, int, int, int], cache: Path,
                 man: dict) -> tuple[dict, dict]:
    """The overlap region and exposure-time maps of every band from the field's exposure tables, cached."""
    from onecat import layout as lo

    x0, y0, w, h = region
    fd = lo.field_dir(field)
    regions, texp = {}, {}
    for band in bands:
        cr, ct = cache / f"{band}_regions.npy", cache / f"{band}_texp.npy"
        key = f"layout:{band}"
        table = next(iter(sorted((fd / "wcs").glob(f"{band}_wcs.csv*"))), None)
        if table is None:
            raise FileNotFoundError(f"{band}: no exposure table in {fd / 'wcs'}")
        src = {"table": [str(table), table.stat().st_size, int(table.stat().st_mtime)]}
        if cr.exists() and ct.exists() and man["bands"].get(key) == src:
            regions[band], texp[band] = np.load(cr), np.load(ct)
            continue
        lay = lo.exposure_layout(table, lo.section_wcs(field, (x0, y0, w, h)), (h, w), band)
        np.save(cr, lay.regions)
        np.save(ct, lay.texp)
        man["bands"][key] = src
        regions[band], texp[band] = lay.regions, lay.texp
    return regions, texp
