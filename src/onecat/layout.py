"""Mock noise from the exposure layout: realistic noise, sky offsets and bad pixels with almost no data on disk.

Topology. A grizli exposure table (<root>_wcs.csv: one row per exposure and detector, its WCS and exposure time) gives
every footprint (regionmap.read_wcs_csv). exposure_layout rasterizes them onto a section: the exposure-time map, the
number of exposures, and the exposure region map (regionmap, slivers below area_min merged), each region keyed by
its set of exposures (frames_key), so that the same region gets the same key in any section.

Correlation. Drizzle with a square kernel spreads every input pixel, shrunk by pixfrac, over the output pixels it
overlaps. With many dithers the input pixels fall at all sub-pixel phases, and the noise autocorrelation of the output
pixels at lag (dx, dy) is A(dx) A(dy), A = box_d * box_d * box_1 * box_1 (d = pixfrac x input / output scale, in
output pixels; drizzle_acf). The mosaics record the kernel, pixfrac and the scale ratio (DRIZKERN, DRIZPIXF,
PSCALER). The data correlate more than that at the scale of the PSF (UDS LW at 40 mas: kappa 1.78-1.84 at the 4 px
kernel against 1.59 from drizzle): per region a fraction `extra` of the variance is a Gaussian-correlated field of
the PSF's width.

Per region (BandParams, one small table per band, learned on data by learn_band_params): the noise factor that turns
the layout's rms 1 / sqrt(wht_per_s x texp) into the measured pixel noise, the extra correlation, and the sky. With
the layout and these tables, layout_band_model gives the recipe of a mock band (onecat.noisemock.BandNoiseModel) for
survey_mock; regions without a learned row draw from the band's distribution.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.table import Table
from astropy.wcs import WCS

from onecat.logs import check, check_range

log = logging.getLogger(__name__)

PIXFRAC = 0.75                 # MINERVA n3.0 mosaics (DRIZPIXF; square kernel)
MAXLAG = 8                     # px: drizzle autocorrelation kept to this lag (zero beyond about 2 px)
TELESCOPE_D = {"jwst": 6.5, "hst": 2.4}   # m


def frames_key(frames) -> str:
    """Stable key of a set of exposures: the first 12 hex digits of the SHA-1 of their sorted file names."""
    return hashlib.sha1(";".join(sorted(str(f) for f in frames)).encode()).hexdigest()[:12]


def pixel_scale(wcs: WCS) -> float:
    """Pixel scale of a WCS in arcsec (square pixels)."""
    return float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600)


def psf_fwhm_px(band: str, out_scale: float) -> float:
    """Diffraction FWHM 1.03 lambda / D of a band at its mean wavelength (BAND_EDGES), in output pixels: the width of
    the extra correlated noise (JWST for NIRCam bands, HST for ACS)."""
    from onecat.bands import BAND_EDGES

    lam = np.mean(BAND_EDGES[band]) * 1e-6
    d = TELESCOPE_D["hst" if band in ("f435w", "f475w", "f555w", "f606w", "f625w", "f775w", "f814w", "f850lp")
                    else "jwst"]
    return float(1.03 * lam / d * 206265 / out_scale)


@dataclass
class Layout:
    """The exposure layout of a section (exposure_layout).

    Attributes:
        band: Band name.
        texp: Summed exposure time per pixel (s; 0 without data).
        nexp: Exposures per pixel.
        regions: Exposure region map (0 .. R - 1, -1 outside every region).
        keys: (R,) frames_key of every region.
        frames: Per region, the exposures that cover it.
        scale_ratio: Input over output pixel scale (median over the exposures in the section).
        out_scale: Output pixel scale (arcsec).
    """

    band: str
    texp: np.ndarray
    nexp: np.ndarray
    regions: np.ndarray
    keys: list[str]
    frames: list[list[str]]
    scale_ratio: float
    out_scale: float


def exposure_layout(wcs_csv: str | Path, wcs: WCS, shape: tuple[int, int], band: str, area_min: float = 100.0,
                    margin: float = 5.0, work: str | Path | None = None) -> Layout:
    """The exposure layout of a section from the exposures' WCS table.

    Args:
        wcs_csv: grizli exposure table (<root>_wcs.csv, also .csv.gz).
        wcs: WCS of the section (the mosaic's WCS sliced to it).
        shape: (ny, nx) of the section.
        band: Band name.
        area_min: Regions below this (arcsec^2) merge into a neighbor (regionmap; 100 as for detection's maps).
        margin: Exposures within this (arcsec) of the section count.
        work: Directory for the region map GeoJSON (default: a temporary one).
    """
    import tempfile

    from regionmap import RegionMap, read_wcs_csv
    from shapely.geometry import Polygon
    from skimage.draw import polygon

    from onecat.background import rasterize_regions

    ny, nx = shape
    exp = read_wcs_csv(_plain_csv(wcs_csv))
    corners = wcs.all_pix2world([-0.5, nx - 0.5, nx - 0.5, -0.5], [-0.5, -0.5, ny - 0.5, ny - 0.5], 0)
    box = Polygon(np.column_stack(corners)).buffer(margin / 3600)
    keep = {k: f for k, f in exp.footprints.items() if f.intersects(box)}
    if not keep:
        raise ValueError(f"{wcs_csv}: no exposure touches the section")
    texp = np.zeros(shape, np.float32)
    nexp = np.zeros(shape, np.int16)
    out_scale = pixel_scale(wcs)
    ratios = []
    for k, fp in keep.items():
        ra, dec = np.asarray(fp.exterior.coords).T
        x, y = wcs.all_world2pix(ra, dec, 0)
        rr, cc = polygon(y, x, shape)
        texp[rr, cc] += float(exp.headers[k]["EXPTIME"])
        nexp[rr, cc] += 1
        ratios.append(pixel_scale(exp.wcs[k]) / out_scale)
    rmap = RegionMap.from_footprints(keep, area_factor=area_min, name=band)
    with tempfile.TemporaryDirectory() as tmp:
        geo = Path(work or tmp) / f"{band}_layout_regions.geojson"
        geo.parent.mkdir(parents=True, exist_ok=True)
        rmap.to_file(str(geo))
        rr = rasterize_regions(geo, wcs, 0, 0, nx, ny)
    keys = [frames_key(f) for f in rr.frames]
    lay = Layout(band=band, texp=texp, nexp=nexp, regions=rr.regions, keys=keys, frames=rr.frames,
                 scale_ratio=float(np.median(ratios)), out_scale=out_scale)
    log.info("%s layout: %d exposures touch the section, %d regions; exposure time %.0f-%.0f s (median %.0f) on "
             "%.0f%% of the section; scale ratio %.3f", band, len(keep), len(keys), texp[texp > 0].min(),
             texp[texp > 0].max(), np.median(texp[texp > 0]), 100 * np.mean(texp > 0), lay.scale_ratio)
    return lay


def _plain_csv(path: str | Path) -> str:
    """A .csv.gz table unpacked next to the system's temporary files (regionmap reads plain CSV)."""
    path = Path(path)
    if path.suffix != ".gz":
        return str(path)
    import gzip
    import tempfile

    out = Path(tempfile.gettempdir()) / f"onecat_{hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:8]}_" \
                                        f"{path.stem}"
    if not out.exists() or out.stat().st_mtime < path.stat().st_mtime:
        out.write_bytes(gzip.decompress(path.read_bytes()))
    return str(out)


# ---------------------------------------------------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------------------------------------------------
def _box_chain(widths: list[float], lags: np.ndarray, step: float = 0.005, span: float = 12.0) -> np.ndarray:
    """(box_w1 * box_w2 * ...)(lag), boxes of unit height, on a fine grid."""
    from scipy.signal import fftconvolve

    x = np.arange(-span, span + step / 2, step)
    f = None
    for w in widths:
        b = (np.abs(x) <= w / 2).astype(float)
        f = b if f is None else fftconvolve(f, b, mode="same") * step
    return np.interp(lags, x, f)


def drizzle_acf(scale_ratio: float, pixfrac: float = PIXFRAC, maxlag: int = MAXLAG) -> np.ndarray:
    """Normalized noise autocorrelation of drizzled pixels, square kernel, many dithers: A(dx) A(dy) / A(0)^2 with
    A = box_d * box_d * box_1 * box_1, d = pixfrac x scale_ratio; (2 maxlag + 1)^2 lags."""
    lags = np.arange(-maxlag, maxlag + 1, dtype=float)
    d = pixfrac * scale_ratio
    a = _box_chain([d, d, 1.0, 1.0], lags)
    acf = np.outer(a, a)
    return acf / acf[maxlag, maxlag]


def gaussian_acf(sigma: float, maxlag: int | None = None) -> np.ndarray:
    """Autocorrelation of white noise smoothed by a Gaussian of sigma px: a Gaussian of sigma sqrt(2)."""
    m = maxlag if maxlag is not None else int(np.ceil(5 * sigma)) + 1
    lags = np.arange(-m, m + 1)
    g = np.exp(-lags**2 / (4 * sigma**2))
    return np.outer(g, g)


def acf_filter(acf: np.ndarray) -> np.ndarray:
    """A filter h whose autocorrelation is acf (h * h~ = acf, unit-sum norm of acf at lag 0 kept): the square root of
    the power spectrum, real and symmetric."""
    n = acf.shape[0]
    size = 4 * n
    pad = np.zeros((size, size))
    m = n // 2
    pad[:n, :n] = acf
    pad = np.roll(pad, (-m, -m), axis=(0, 1))
    power = np.clip(np.real(np.fft.fft2(pad)), 0, None)
    h = np.real(np.fft.ifft2(np.sqrt(power)))
    h = np.fft.fftshift(h)
    c = size // 2
    return h[c - m:c + m + 1, c - m:c + m + 1]


def kappa_of_acf(acf: np.ndarray, kernel: np.ndarray) -> float:
    """Kernel-scale noise over the white-noise prediction from the pixel noise, for noise of this autocorrelation."""
    from scipy.signal import fftconvolve

    k = np.asarray(kernel, float)
    kk = fftconvolve(k, k[::-1, ::-1], mode="full")
    c, m = kk.shape[0] // 2, acf.shape[0] // 2
    if m > c:
        acf = acf[m - c:m + c + 1, m - c:m + c + 1]
        m = c
    sub = kk[c - m:c + m + 1, c - m:c + m + 1]
    return float(np.sqrt(np.sum(acf * sub) / np.sum(k**2)))


def correlated_field(rng: np.random.Generator, shape: tuple[int, int], h: np.ndarray) -> np.ndarray:
    """White noise filtered by h, scaled to unit variance (float32)."""
    from scipy.signal import fftconvolve

    z = fftconvolve(rng.normal(size=shape), h, mode="same")
    return (z / np.sqrt(np.sum(h**2))).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# Per-region parameters
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class BandParams:
    """The noise of one band per exposure region, relative to its layout (learn_band_params; to_table/from_table).

    Attributes:
        band: Band name.
        wht_per_s: Weight per second of exposure: the layout's weight is wht_per_s x texp.
        pixfrac, scale_ratio: Drizzle pixfrac and input over output pixel scale.
        psf_fwhm: Width (FWHM, px) of the extra correlated noise.
        bad_fraction: Fraction of the pixels with data that are bad.
        kernel_fwhm: FWHM (px) of the Gaussian kernel of the kernel-scale values.
        table: Per region: key, n_exp, texp, n_blank, measured, factor (measured pixel noise over 1 / sqrt(wht_per_s
            texp)), kappa (measured), extra (fraction of the variance at the PSF scale), sky (science units), offset
            (sky in units of the kernel-scale noise).
        source: Where the values were learned.
    """

    band: str
    wht_per_s: float
    pixfrac: float
    scale_ratio: float
    psf_fwhm: float
    bad_fraction: float
    kernel_fwhm: float
    table: Table
    source: str = ""
    meta: dict = field(default_factory=dict)

    def to_table(self) -> Table:
        t = self.table.copy()
        t.meta.update({"band": self.band, "wht_per_s": self.wht_per_s, "pixfrac": self.pixfrac,
                       "scale_ratio": self.scale_ratio, "psf_fwhm": self.psf_fwhm, "bad_fraction": self.bad_fraction,
                       "kernel_fwhm": self.kernel_fwhm, "source": self.source, **self.meta})
        return t

    @classmethod
    def from_table(cls, t: Table) -> BandParams:
        m = dict(t.meta)
        keys = ("band", "wht_per_s", "pixfrac", "scale_ratio", "psf_fwhm", "bad_fraction", "kernel_fwhm", "source")
        return cls(**{k: m.pop(k) for k in keys}, table=Table(t, meta={}), meta=m)

    def write(self, path: str | Path) -> None:
        self.to_table().write(path, overwrite=True)

    @classmethod
    def read(cls, path: str | Path) -> BandParams:
        return cls.from_table(Table.read(path))


def two_scale_extra(kappa: float, kappa_drizzle: float, kappa_psf: float) -> float:
    """The fraction of the variance at the PSF scale that turns the drizzle kappa into the measured one:
    kappa^2 = (1 - e) kappa_drizzle^2 + e kappa_psf^2, clipped to 0..1."""
    return float(np.clip((kappa**2 - kappa_drizzle**2) / (kappa_psf**2 - kappa_drizzle**2), 0.0, 1.0))


def learn_band_params(sci: np.ndarray, wht: np.ndarray, layout: Layout, kernel: np.ndarray, kernel_fwhm: float,
                      pixfrac: float = PIXFRAC, min_pixels: int = 40000, edge: int = 20,
                      source: str = "", psf_fwhm: float | None = None) -> BandParams:
    """The per-region noise of a band of real data relative to its layout: the weight per second, then on the blank
    sky of the band (noise.blank_sky of its matched-filter S/N) per region of the layout the pixel-scale factor, the
    kernel-scale factor (their ratio kappa gives the extra correlation), and the sky (RegionNoise.sky).

    Args:
        sci, wht: Science and weight images of the section of the layout.
        layout: exposure_layout of the same section and band.
        kernel: Detection kernel (unit sum) of FWHM kernel_fwhm.
        pixfrac: Drizzle pixfrac of the mosaic.
        min_pixels: Blank pixels a region needs for its own values.
        edge: Border (px) of the data that is not measured.
        source: Provenance written with the values.
        psf_fwhm: Width (FWHM, px) of the extra correlated noise (default psf_fwhm_px of the band).
    """
    from onecat.noise import bad_pixel_cut, blank_sky, footprint_inner, matched_snr, region_noise_factors

    cov = (wht > 0) & np.isfinite(wht) & np.isfinite(sci) & (layout.texp > 0)
    bad = cov & (np.where(cov, sci, 0) * np.sqrt(np.where(cov, wht, 0)) < bad_pixel_cut(sci, wht))
    wht_per_s = float(np.median(wht[cov] / layout.texp[cov]))
    w = np.where(cov & ~bad, wht_per_s * layout.texp, 0).astype(np.float32)
    bs = blank_sky(matched_snr(sci, np.where(cov & ~bad, wht, 0).astype(np.float32), kernel),
                   footprint_inner(cov & ~bad, edge))
    kw = {"mask": ~bs.mask, "min_pixels": min_pixels, "edge": edge}
    pix = region_noise_factors(sci, w, layout.regions, kernel=None, **kw)
    ker = region_noise_factors(sci, w, layout.regions, kernel=kernel, **kw)
    psf = psf_fwhm_px(layout.band, layout.out_scale) if psf_fwhm is None else psf_fwhm
    k_dz = kappa_of_acf(drizzle_acf(layout.scale_ratio, pixfrac), kernel)
    k_psf = kappa_of_acf(gaussian_acf(psf / 2.3548), kernel)
    kappa = ker.factors / pix.factors
    extra = np.array([two_scale_extra(k, k_dz, k_psf) for k in kappa])
    ids = np.arange(len(layout.keys))
    texp = np.array([float(np.median(layout.texp[layout.regions == r])) if (layout.regions == r).any() else 0.0
                     for r in ids])
    nexp = np.array([len(f) for f in layout.frames])
    table = Table({"key": layout.keys, "n_exp": nexp, "texp": texp, "n_blank": ker.n_blank[ids],
                   "measured": ker.measured[ids], "factor": pix.factors[ids], "kappa": kappa[ids],
                   "extra": extra[ids], "sky": ker.sky()[ids], "offset": np.nan_to_num(ker.offsets[ids])})
    p = BandParams(band=layout.band, wht_per_s=wht_per_s, pixfrac=pixfrac, scale_ratio=layout.scale_ratio,
                   psf_fwhm=psf, bad_fraction=float(bad.sum() / max(1, cov.sum())), kernel_fwhm=kernel_fwhm,
                   table=table, source=source, meta={"kappa_drizzle": k_dz, "kappa_psf": k_psf})
    m = table["measured"]
    log.info("%s: wht per s %.4g; %d of %d regions measured: factor %.3f (scatter %.1f%%), kappa %.3f (drizzle %.3f, "
             "PSF-scale %.3f, FWHM %.2f px) -> extra %.3f, sky offset rms %.3f sigma; bad pixels %.4f%%", layout.band,
             wht_per_s, int(m.sum()), len(table), np.median(table["factor"][m]),
             100 * np.std(np.log(table["factor"][m])), np.median(table["kappa"][m]), k_dz, k_psf, psf,
             np.median(table["extra"][m]), np.std(table["offset"][m]), 100 * p.bad_fraction)
    check_range(log, f"{layout.band}: measured kappa over the drizzle kappa", float(np.median(kappa[ker.measured]) / k_dz),
                0.95, 1.6, why="drizzle sets the floor; the extra correlation at the PSF scale adds 10-30% on UDS")
    return p


def layout_band_model(layout: Layout, params: BandParams, kernel: np.ndarray, seed: int = 0):
    """The recipe of a mock band (onecat.noisemock.BandNoiseModel) from a layout and the band's per-region noise:
    weight wht_per_s x texp, per region the learned factor, extra correlation and sky where its key has a measured
    row, and otherwise values drawn from the measured regions (factor: log-normal with their scatter around their
    median; sky offset: normal with their rms, in units of the kernel-scale noise; extra: their median)."""
    from onecat.noisemock import BandNoiseModel

    t = params.table
    m = np.asarray(t["measured"], bool)
    if not m.any():
        raise ValueError(f"{params.band}: no measured region in the parameters")
    rows = {k: i for i, k in enumerate(t["key"]) if m[i]}
    rng = np.random.default_rng([seed, 7])
    lf = np.log(np.asarray(t["factor"][m], float))
    n = len(layout.keys)
    factor, extra, offset, sky = np.zeros(n), np.zeros(n), np.zeros(n), np.full(n, np.nan)
    drawn = 0
    for r, key in enumerate(layout.keys):
        if key in rows:
            i = rows[key]
            factor[r], extra[r], offset[r], sky[r] = t["factor"][i], t["extra"][i], t["offset"][i], t["sky"][i]
        else:
            factor[r] = np.exp(rng.normal(np.median(lf), np.std(lf)))
            extra[r] = np.median(t["extra"][m])
            offset[r] = rng.normal(np.mean(t["offset"][m]), np.std(t["offset"][m]))
            drawn += 1
    check(log, drawn <= 0.5 * n, "%s: %d of %d layout regions have no learned row; their noise and sky are drawn",
          params.band, drawn, n)
    wht = (params.wht_per_s * layout.texp).astype(np.float32)
    k_dz = kappa_of_acf(drizzle_acf(params.scale_ratio, params.pixfrac), kernel)
    k_psf = kappa_of_acf(gaussian_acf(params.psf_fwhm / 2.3548), kernel)
    kappa = np.sqrt((1 - extra) * k_dz**2 + extra * k_psf**2)
    kfac = factor * kappa
    knorm = float(np.sqrt(np.sum(np.asarray(kernel, float) ** 2)))
    for r in np.nonzero(np.isnan(sky))[0]:               # drawn offsets: in units of the kernel-scale flux noise
        w_r = params.wht_per_s * np.median(layout.texp[layout.regions == r]) if (layout.regions == r).any() else 0
        sky[r] = offset[r] * kfac[r] * knorm / np.sqrt(w_r) if w_r > 0 else 0.0
    return BandNoiseModel(name=params.band, wht=wht, regions=layout.regions, pixel_factors=factor,
                          kernel_factors=kfac, sky=sky, corr_sigma=0.0, bad_fraction=params.bad_fraction,
                          drizzle=(params.scale_ratio, params.pixfrac), extra=extra,
                          psf_sigma=params.psf_fwhm / 2.3548, texp=layout.texp)


# ---------------------------------------------------------------------------------------------------------------------
# Field data shipped with onecat (src/onecat/data/<field>)
# ---------------------------------------------------------------------------------------------------------------------
def field_dir(field: str | Path) -> Path:
    """The layout data of a field: a directory, or the name of one shipped with onecat (e.g. "uds_n3.0")."""
    p = Path(field)
    if p.is_dir():
        return p
    p = Path(__file__).parent / "data" / str(field)
    if not p.is_dir():
        raise FileNotFoundError(f"no layout data for field {field!r} ({p})")
    return p


def section_wcs(field: str | Path, region: tuple[int, int, int, int]) -> WCS:
    """The WCS of a section (x0, y0, width, height; mosaic pixels, zero-based) of the field's mosaic grid."""
    from astropy.io import fits

    x0, y0, w, h = region
    return WCS(fits.Header.fromtextfile(field_dir(field) / "mosaic_40mas.hdr"))[y0:y0 + h, x0:x0 + w]


def field_bands(field: str | Path) -> list[str]:
    """The bands with an exposure table in the field's data."""
    return sorted(p.name.split("_wcs")[0] for p in (field_dir(field) / "wcs").glob("*_wcs.csv*"))


def nearest_params(band: str, params: dict[str, BandParams]) -> BandParams:
    """The parameters of the band nearest in mean wavelength (BAND_EDGES)."""
    from onecat.bands import BAND_EDGES

    lam = np.mean(BAND_EDGES[band])
    return params[min(params, key=lambda b: abs(np.mean(BAND_EDGES[b]) - lam))]
