"""Exposure region maps: rasterizing a mophongo PSF region map onto a section, caching it with the section cut."""
import json

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from onecat.background import rasterize_regions
from onecat.section import cut_section


def tan_wcs(n: int = 200) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [34.4, -5.2]
    w.wcs.crpix = [n / 2 + 0.5, n / 2 + 0.5]
    w.wcs.cd = [[-0.04 / 3600, 0], [0, 0.04 / 3600]]
    return w


def feature(w: WCS, x0: float, y0: float, x1: float, y1: float, frames: tuple[str, ...]) -> dict:
    """A rectangular region given in pixel corners (zero-based), as a GeoJSON feature on the sky."""
    ra, dec = w.all_pix2world([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], 0)
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [np.column_stack([ra, dec]).tolist()]},
            "properties": {"frame_list": str(tuple((f, 1) for f in frames)), "psf_key": len(frames)}}


def region_map(w: WCS) -> dict:
    return {"type": "FeatureCollection", "features": [
        feature(w, -0.5, -0.5, 99.5, 199.5, ("jw07814001001_02201_00001_nrcalong_rate.fits",)),
        feature(w, 99.5, -0.5, 199.5, 199.5, ("jw07814001001_02201_00001_nrcalong_rate.fits",
                                               "jw06368031001_03201_00001_nrcalong_rate.fits")),
        feature(w, 500, 500, 600, 600, ("outside.fits",))]}


def test_rasterize_regions_puts_each_feature_on_its_pixels():
    w = tan_wcs()
    rr = rasterize_regions(region_map(w), w, 50, 0, 100, 200)         # section x 50-149: half of each region
    assert len(rr.frames) == 2                                          # the third feature lies outside
    assert np.all(rr.regions[:, :49] == 0) and np.all(rr.regions[:, 51:] == 1)
    assert rr.frames[1] == ["jw07814001001_02201_00001_nrcalong_rate.fits", "jw06368031001_03201_00001_nrcalong_rate.fits"]


def test_cut_section_caches_the_region_maps(tmp_path):
    w = tan_wcs()
    head = w.to_header()
    sci, wht = tmp_path / "f444w_sci.fits", tmp_path / "f444w_wht.fits"
    fits.writeto(sci, np.random.default_rng(1).normal(size=(200, 200)).astype(np.float32), head)
    fits.writeto(wht, np.ones((200, 200), np.float32), head)
    geo = tmp_path / "f444w_regions.geojson"
    geo.write_text(json.dumps(region_map(w)))
    bands = cut_section({"f444w": (sci, wht)}, (50, 0, 100, 200), tmp_path / "cache", {"f444w": geo})
    assert (tmp_path / "cache" / "f444w_regions.npy").exists()
    reg = bands.region_window(0)
    assert reg.shape == (200, 100) and set(np.unique(reg)) == {0, 1}
    geo.unlink()                                                        # the cache alone is enough now
    again = cut_section({"f444w": (sci, wht)}, (50, 0, 100, 200), tmp_path / "cache", {"f444w": geo})
    assert np.array_equal(again.region_window(0), reg)
