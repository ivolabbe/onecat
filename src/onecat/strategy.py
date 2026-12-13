"""Detection-strategy test: several detection images of one section of a field, each at its own purity threshold and
at a common false count, and their completeness for injected sources of several SEDs.

    onecat strategy <config.toml> prepare            # section, noise, detection images, thresholds, positions
    onecat strategy <config.toml> inject --sed NAME  # injections of one SED class (one job per class)
    onecat strategy <config.toml> summarize          # m50 per method, SED class and threshold rule
    onecat strategy <config.toml> all                # the three in sequence

Every setting comes from the TOML file (examples/detection_strategies/configs). Steps:

1. Section: the region cut from the mosaics of every band (section.cut_section, cached).
2. Reference image: the exact filter, union, one Gaussian per band. It gives the noise of every band (empty-sky
   factors, pixel autocorrelation, kappa) and the positions of the injections.
3. PSF-matched bands for the methods that need one PSF (stack filter, chi-mean): psfmatch.matched_bands.
4. One detection image per method at the scan threshold, and its false detections: the image of the negated data
   or, for an image that does not change sign (the sign-blind chi-mean), of noise with the rms and pixel
   correlations of the data.
5. Thresholds per method, on the peak of its image: "pastro" (purity.threshold_for_pastro) and "equal_false" (the
   threshold with as many false detections as the reference method has at its pastro threshold).
6. Injections (inject.completeness): every method on the same positions, magnitudes and SEDs; native bands with the
   band PSFs for the exact filter, the matched bands with the matched PSFs otherwise. One row per injection, method
   and threshold rule.
7. Summary: m50 (logistic fit) per method, SED class and rule.

Outputs in the run directory: config.toml (copy), prepare.json, images/<method>.fits (+ meta), matched/*.npy,
catalogs/<method>_{data,false}.fits, injections_<sed>.ecsv, results.json, results.md.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import time
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack

from onecat.bands import Bands
from onecat.chimean import ChiMeanImage
from onecat.config import DetectConfig, SegmentConfig
from onecat.detimage import DetectionImage
from onecat.inject.completeness import InjectConfig, completeness, logistic_fit
from onecat.inject.design import empty_positions
from onecat.io import read_detection, write_detection
from onecat.logs import check
from onecat.matched import effective_fwhm, source_kernels
from onecat.noise import NoiseFactors, colored_noise, coloring_kernel, rescaled_rms
from onecat.psfmatch import matched_bands, matching_kernels
from onecat.purity import threshold_for_count, threshold_for_pastro
from onecat.section import cut_section
from onecat.segment import segment
from onecat.templates import Template, covered_bank, default_bank, with_priors
from onecat.totals import nircam_1_5um_weights

log = logging.getLogger(__name__)
RULES = ("pastro", "equal_false")


@dataclass(frozen=True)
class Method:
    """One detection image of the test.

    Attributes:
        name: key in every output.
        kind: "exact" (per-band matched filters on the native bands), "stack" (stack filter on the PSF-matched bands)
            or "chi_mean" (smoothed chi-mean on the PSF-matched bands).
        combine: exact: union, weighted or bayes.
        kernels: exact: "gauss" (one Gaussian of detect.kernel_fwhm) or "psf" (band PSF x the injected source).
        template: "" for the bank; "flat", "nircam_opt" (flat f_nu redward of 1 micron) or the name of a bank
            template for a single-template image.
        positive: chi_mean: only positive S/N counts; False is the sign-blind chi-mean.
        scale: chi_mean: "moments" or "exact".
        false_from: "negated" (the negated data) or "noise" (noise with the data's rms and pixel correlations: for
            images that do not change sign).
    """

    name: str
    kind: str = "exact"
    combine: str = "union"
    kernels: str = "gauss"
    template: str = ""
    positive: bool = True
    scale: str = "moments"
    false_from: str = "negated"

    def __post_init__(self) -> None:
        if self.kind not in ("exact", "stack", "chi_mean"):
            raise ValueError(f"method {self.name}: kind must be exact, stack or chi_mean, not {self.kind!r}")
        if self.kernels not in ("gauss", "psf") or self.false_from not in ("negated", "noise"):
            raise ValueError(f"method {self.name}: kernels is gauss or psf, false_from is negated or noise")
        if self.kind == "chi_mean" and not self.positive and self.false_from != "noise":
            raise ValueError(f"method {self.name}: the sign-blind chi-mean needs false_from = 'noise'")


@dataclass
class StrategyConfig:
    """The settings of a run (StrategyConfig.load reads the TOML file; paths relative to it).

    Attributes:
        name, out, cache: run name, run directory, section cache directory (one region per cache).
        sci, wht, psf: file patterns with {key} (the band's file-name key) and {band}.
        regions: optional pattern of the bands' exposure region maps (mophongo PSF region map, GeoJSON) with {key}
            and {band}; the detection noise "regions" needs them. Bands without a file take the weight-region
            factors x kappa, with a warning.
        bands: {band: file-name key}, in band order. required: bands that must cover an injection position.
        region: (x0, y0, width, height) in mosaic pixels, zero-based.
        match_band: band whose PSF the matched bands get. regularization: of the matching kernels, per band
            ("default" for the rest).
        detect, segment: DetectConfig and SegmentConfig of every image.
        bank_file: JSON with names, weights (one row per template, in the order of its bands) and prior; None: the
            default bank with the measured prior. min_coverage: for covered_bank.
        methods, reference: the detection images; the reference (kind exact, gauss kernels) sets the noise, the
            positions and the common false count.
        p_astro, scan_sigma: threshold rule and the threshold of the scan catalogs.
        seds_file: JSON with seds {class: [ {band: relative f_nu}, ... ]}, norm {class: band or "brightest band"} and
            mags {class: [faint limit lo, hi]}. sed_classes: the classes to run (default all).
        mag_step, n_positions, window, re_arcsec, sersic_n, match_radius, seed: the injections.
    """

    name: str
    out: Path
    cache: Path
    sci: str
    wht: str
    psf: str
    bands: dict[str, str]
    required: list[str]
    region: tuple[int, int, int, int]
    methods: list[Method]
    reference: str
    seds_file: Path
    pixel_scale: float = 0.04
    zeropoint: float = 28.9
    match_band: str = "f444w"
    regularization: dict[str, float] = field(default_factory=lambda: {"default": 1e-4})
    detect: DetectConfig = field(default_factory=DetectConfig)
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    bank_file: Path | None = None
    min_coverage: float = 0.1
    p_astro: float = 0.8
    scan_sigma: float = 3.0
    sed_classes: list[str] = field(default_factory=list)
    mag_step: float = 0.15
    n_positions: int = 220
    window: int = 128
    re_arcsec: float = 0.07
    sersic_n: float = 1.0
    match_radius: float = 2.5
    seed: int = 1
    source: Path | None = None
    regions: str | None = None

    @classmethod
    def load(cls, path: str | Path) -> StrategyConfig:
        path = Path(path).resolve()
        d = tomllib.loads(path.read_text())
        here = path.parent
        rel = lambda p: (here / p).resolve() if not Path(p).is_absolute() else Path(p)
        data, thr, inj, bank = d["data"], d.get("threshold", {}), d["inject"], d.get("bank", {})
        known = {f.name for f in fields(Method)}
        for m in d["method"]:
            if set(m) - known:
                raise ValueError(f"method {m.get('name')}: unknown keys {sorted(set(m) - known)}")
        cfg = cls(
            name=d["name"], out=rel(d["out"]), cache=rel(d["cache"]), sci=str(rel(data["sci"])),
            wht=str(rel(data["wht"])), psf=str(rel(data["psf"])),
            regions=str(rel(data["regions"])) if "regions" in data else None,
            bands={b.lower(): k for b, k in data["bands"].items()}, required=[b.lower() for b in data["required"]],
            region=tuple(int(v) for v in data["region"]), methods=[Method(**m) for m in d["method"]],
            reference=thr["reference"], seds_file=rel(inj["seds"]),
            pixel_scale=float(data.get("pixel_scale", 0.04)), zeropoint=float(data.get("zeropoint", 28.9)),
            match_band=data.get("match_band", "f444w"),
            regularization={"default": 1e-4} | {k.lower(): float(v) for k, v in data.get("regularization", {}).items()},
            detect=DetectConfig(**d.get("detect", {})), segment=SegmentConfig(**d.get("segment", {})),
            bank_file=rel(bank["file"]) if "file" in bank else None, min_coverage=float(bank.get("min_coverage", 0.1)),
            p_astro=float(thr.get("p_astro", 0.8)), scan_sigma=float(thr.get("scan_sigma", 3.0)),
            sed_classes=list(inj.get("classes", [])), mag_step=float(inj.get("mag_step", 0.15)),
            n_positions=int(inj.get("n_positions", 220)), window=int(inj.get("window", 128)),
            re_arcsec=float(inj.get("re_arcsec", 0.07)), sersic_n=float(inj.get("sersic_n", 1.0)),
            match_radius=float(inj.get("match_radius", 2.5)), seed=int(d.get("seed", 1)), source=path)
        names = [m.name for m in cfg.methods]
        if len(set(names)) != len(names):
            raise ValueError("method names must be unique")
        ref = next((m for m in cfg.methods if m.name == cfg.reference), None)
        if ref is None or (ref.kind, ref.kernels, ref.combine, ref.template) != ("exact", "gauss", "union", ""):
            raise ValueError("threshold.reference must name a method of kind exact, union, gauss kernels, the bank")
        if not set(cfg.required) <= set(cfg.bands) or cfg.match_band not in cfg.bands:
            raise ValueError("data.required and data.match_band must be bands of data.bands")
        return cfg

    @property
    def band_names(self) -> list[str]:
        return list(self.bands)

    def method(self, name: str) -> Method:
        return next(m for m in self.methods if m.name == name)

    def inject_config(self) -> InjectConfig:
        return InjectConfig(re_pix=self.re_arcsec / self.pixel_scale, sersic_n=self.sersic_n, window=self.window,
                            match_radius=self.match_radius, zeropoint=self.zeropoint)


def code_version() -> str:
    """onecat version and the commit: from the CODE_VERSION file next to the package (a deployed copy), else from
    the git checkout (with '+' when the tree has changes)."""
    from onecat import __version__

    root = Path(__file__).resolve().parents[2]
    stamp = Path(__file__).resolve().parents[1] / "CODE_VERSION"       # a deployed copy without git (HPC run directory)
    if stamp.exists():
        return f"{__version__} ({stamp.read_text().strip()})"
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return f"{__version__} ({commit}{'+' if dirty else ''})"
    except (OSError, subprocess.CalledProcessError):
        return __version__


def load_inputs(cfg: StrategyConfig) -> tuple[Bands, list[np.ndarray], list[Template]]:
    """(native bands of the section, one odd-sized unit-sum PSF per band, the bank)."""
    files = {b: (cfg.sci.format(key=k, band=b), cfg.wht.format(key=k, band=b)) for b, k in cfg.bands.items()}
    region_maps = None
    if cfg.regions is not None:
        wanted = {b: Path(cfg.regions.format(key=k, band=b)) for b, k in cfg.bands.items()}
        have = {b: f for b, f in wanted.items() if f.exists() or (Path(cfg.cache) / f"{b}_regions.npy").exists()}
        check(log, len(have) == len(wanted), "no exposure region map for %s (pattern %s)",
              sorted(set(wanted) - set(have)), cfg.regions)
        region_maps = have
    bands = cut_section(files, cfg.region, cfg.cache, region_maps)
    psfs = []
    for b, k in cfg.bands.items():
        p = fits.getdata(cfg.psf.format(key=k, band=b)).astype(np.float64)
        p = p[: p.shape[0] - 1 + p.shape[0] % 2, : p.shape[1] - 1 + p.shape[1] % 2]
        psfs.append(p / p.sum())
    if cfg.bank_file is None:
        bank = with_priors(default_bank(cfg.band_names))
    else:
        d = json.loads(cfg.bank_file.read_text())
        if [b.lower() for b in d["bands"]] != cfg.band_names:
            raise ValueError(f"{cfg.bank_file}: its bands are not data.bands of the config")
        prior = d.get("prior") or [1.0] * len(d["names"])
        bank = [Template(n, np.array(w, float), float(p)) for n, w, p in zip(d["names"], d["weights"], prior, strict=True)]
    return bands, psfs, covered_bank(bank, bands.coverage(), cfg.min_coverage)


def method_bank(m: Method, bank: list[Template], band_names: list[str]) -> list[Template]:
    """The bank of a method: the full bank, or its one template."""
    if not m.template:
        return bank
    if m.template == "flat":
        return [Template("flat", np.ones(len(band_names)))]
    if m.template == "nircam_opt":
        return [Template("nircam_opt", nircam_1_5um_weights(band_names))]
    one = [t for t in bank if t.name == m.template]
    if not one:
        raise ValueError(f"method {m.name}: no template {m.template!r} in the bank")
    return one


def image_of(det: DetectionImage | ChiMeanImage) -> np.ndarray:
    return det.image if isinstance(det, ChiMeanImage) else det.g


def peaks(image: np.ndarray, thresh: float, seg_cfg: SegmentConfig) -> Table:
    """The detections of an image at a threshold: x, y, npix and peak (the maximum of the image in the segment)."""
    from scipy import ndimage

    seg = segment(image, thresh, seg_cfg)
    n = len(seg)
    peak = ndimage.maximum(image, seg.segmap, index=np.arange(1, n + 1)) if n else np.array([])
    return Table({"x": np.asarray(seg.objects["x"], float), "y": np.asarray(seg.objects["y"], float),
                  "npix": np.asarray(seg.objects["npix"], int), "peak": np.asarray(peak, float)})


def _write_image(det: DetectionImage | ChiMeanImage, path: Path) -> None:
    det.write(path) if isinstance(det, ChiMeanImage) else write_detection(det, path)


def _read_image(m: Method, path: Path) -> DetectionImage | ChiMeanImage:
    return ChiMeanImage.read(path, memmap=False) if m.kind == "chi_mean" else read_detection(path)


def _matched_psfs(psfs: list[np.ndarray], kernels: list[np.ndarray]) -> list[np.ndarray]:
    from scipy.signal import fftconvolve

    return [fftconvolve(p, k, mode="same") for p, k in zip(psfs, kernels, strict=True)]


def _save_bands(bands: Bands, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(bands.names):
        sci, wht = bands.read_band(i)
        np.save(directory / f"{b}_sci.npy", sci)
        np.save(directory / f"{b}_wht.npy", wht)


def _load_bands(names: list[str], directory: Path) -> Bands:
    return Bands.from_arrays({b: np.load(directory / f"{b}_sci.npy") for b in names},
                             whts={b: np.load(directory / f"{b}_wht.npy") for b in names})


def prepare(cfg: StrategyConfig) -> dict:
    """Steps 1 to 5: section, noise, detection images at the scan threshold, thresholds, positions. Writes the images,
    the matched bands, the catalogs and prepare.json; returns the content of prepare.json."""
    t_start = time.time()
    out = cfg.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "catalogs").mkdir(exist_ok=True)
    if cfg.source is not None and cfg.source != (out / "config.toml").resolve():
        shutil.copyfile(cfg.source, out / "config.toml")
    native, psfs, bank = load_inputs(cfg)
    names = cfg.band_names
    scan = replace(cfg.detect, thresh_sigma=cfg.scan_sigma)
    log.info("section %s, %d bands, %d templates; onecat %s", cfg.region, len(names), len(bank), code_version())

    # 2. the reference image: noise of every band
    ref = DetectionImage.build(native, bank, replace(scan, filter="exact", null="mc", combine="union", noise="rms_corr"))
    pixel = [NoiseFactors(nf.thresholds, nf.factors / k) for nf, k in zip(ref.noise, ref.kappa, strict=True)]
    src_kern = source_kernels(psfs, cfg.re_arcsec / cfg.pixel_scale)
    kern_fwhm = {b: round(effective_fwhm(k)[0], 3) for b, k in zip(names, src_kern, strict=True)}

    # 3. PSF-matched bands
    reg = [cfg.regularization.get(b, cfg.regularization["default"]) for b in names]
    mk = matching_kernels(psfs, names.index(cfg.match_band), reg)
    matched, mfac = matched_bands(native, mk, pixel, ref.rho, cfg.detect.kernel_fwhm)
    _save_bands(matched, out / "matched")
    np.save(out / "matched" / "kernels.npy", np.array(mk))

    # noise with the data's rms and pixel correlations, for the images that do not change sign
    noise_native = noise_matched = None
    if any(m.false_from == "noise" for m in cfg.methods):
        from scipy.signal import fftconvolve

        rng = np.random.default_rng(cfg.seed + 1000)
        rmss = [rescaled_rms(native.read_band(i)[1], pixel[i]) for i in range(len(names))]
        draws = colored_noise(rng, rmss, [None if r is None else coloring_kernel(r) for r in ref.rho])
        whts = {b: native.read_band(i)[1] for i, b in enumerate(names)}
        noise_native = Bands.from_arrays(dict(zip(names, draws, strict=True)), whts=whts, regions=native.regions or None)
        mw = {b: matched.read_band(i)[1] for i, b in enumerate(names)}
        noise_matched = Bands.from_arrays(
            {b: np.where(mw[b] > 0, fftconvolve(d, k, mode="same"), 0).astype(np.float32)
             for b, d, k in zip(names, draws, mk, strict=True)}, whts=mw)

    # 4. detection images at the scan threshold, and their false detections
    info, scores = {}, {}
    for m in cfg.methods:
        t0 = time.time()
        mb = method_bank(m, bank, names)
        if m.kind == "exact":
            bands_m, noise_m = native, noise_native
            if m.name == cfg.reference:
                det = ref
            else:
                det = DetectionImage.build(native, mb, replace(scan, filter="exact", null="mc", combine=m.combine,
                                                               noise="rms_corr"),
                                           kernels=src_kern if m.kernels == "psf" else None)
        elif m.kind == "stack":
            bands_m, noise_m = matched, noise_matched
            det = DetectionImage.build(matched, mb, replace(scan, filter="stack", null="keff", combine="union"))
        else:
            bands_m, noise_m = matched, noise_matched
            det = ChiMeanImage.build(matched, scan, positive=m.positive, scale=m.scale)
        if m.false_from == "negated":
            false = type(det).build(bands_m, mb, negate=True, like=det) if m.kind != "chi_mean" else \
                ChiMeanImage.build(bands_m, negate=True, like=det)
        else:
            false = type(det).build(noise_m, mb, like=det) if m.kind != "chi_mean" else \
                ChiMeanImage.build(noise_m, like=det)
        cat_d = peaks(image_of(det), cfg.scan_sigma, cfg.segment)
        cat_f = peaks(image_of(false), cfg.scan_sigma, cfg.segment)
        cat_d.write(out / "catalogs" / f"{m.name}_data.fits", overwrite=True)
        cat_f.write(out / "catalogs" / f"{m.name}_false.fits", overwrite=True)
        _write_image(det, out / "images" / f"{m.name}.fits")
        scores[m.name] = (np.asarray(cat_d["peak"]), np.asarray(cat_f["peak"]))
        info[m.name] = asdict(m) | {"n_templates": len(mb) if m.kind != "chi_mean" else None,
                                    "kappa": None if getattr(det, "kappa", None) is None else
                                    [round(float(k), 4) for k in det.kappa]}
        log.info("%s: %d data and %d false detections at %.1f sigma (%.0f s)", m.name, len(cat_d), len(cat_f),
                 cfg.scan_sigma, time.time() - t0)

    # 5. thresholds
    for name, (sd, sn) in scores.items():
        t = threshold_for_pastro(sd, sn, cfg.p_astro, cfg.scan_sigma)
        info[name]["pastro"] = {"threshold": round(t, 4), "n_data": int((sd >= t).sum()), "n_false": int((sn >= t).sum())}
    n_ref = info[cfg.reference]["pastro"]["n_false"]
    for name, (sd, sn) in scores.items():
        t = threshold_for_count(sn, n_ref, cfg.scan_sigma)
        info[name]["equal_false"] = {"threshold": round(t, 4), "n_data": int((sd >= t).sum()),
                                     "n_false": int((sn >= t).sum())}
        log.info("%s: pastro %s; equal false %s", name, info[name]["pastro"], info[name]["equal_false"])

    # positions: empty in the reference image, covered by the required bands
    seg = segment(ref.g, cfg.scan_sigma, cfg.segment)
    valid = np.all([native.read_band(names.index(b))[1] > 0 for b in cfg.required], axis=0)
    pos = empty_positions(np.random.default_rng(cfg.seed), seg.segmap, valid, cfg.n_positions, margin=cfg.window // 2)
    prep = {"name": cfg.name, "onecat": code_version(), "region": list(cfg.region), "bands": names,
            "coverage": {b: round(float(c), 4) for b, c in zip(names, native.coverage(), strict=True)},
            "templates": [t.name for t in bank], "prior": [round(float(t.prior), 5) for t in bank],
            "noise": {"empty_sky_factor": {b: [round(float(f), 4) for f in nf.factors] for b, nf in zip(names, pixel)},
                      "kappa_gauss": {b: round(float(k), 4) for b, k in zip(names, ref.kappa)},
                      "matched_rms_factor": {b: round(float(f), 4) for b, f in zip(names, mfac)}},
            "source_kernel_fwhm_px": kern_fwhm, "p_astro": cfg.p_astro, "scan_sigma": cfg.scan_sigma,
            "reference": cfg.reference, "common_false_count": n_ref, "methods": info,
            "positions": pos.tolist(), "seconds": round(time.time() - t_start)}
    (out / "prepare.json").write_text(json.dumps(prep, indent=1))
    return prep


def sed_library(cfg: StrategyConfig) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{class: (SEDs (n, bands), each 1 in the band its magnitudes refer to; magnitude grid)}."""
    d = json.loads(cfg.seds_file.read_text())
    names = cfg.band_names
    out = {}
    for cls in cfg.sed_classes or list(d["seds"]):
        seds = np.array([[float(s.get(b, 0.0)) for b in names] for s in d["seds"][cls]])
        norm = d["norm"][cls]
        ref = seds.max(axis=1) if norm == "brightest band" else seds[:, names.index(norm)]
        lo, hi = d["mags"][cls]
        out[cls] = (seds / ref[:, None], np.round(np.arange(lo, hi + 0.01, cfg.mag_step), 2))
    return out


def inject(cfg: StrategyConfig, sed_class: str) -> Table:
    """Step 6 for one SED class: writes and returns injections_<sed_class>.ecsv (position i takes SED i mod n)."""
    t0 = time.time()
    prep = json.loads((cfg.out / "prepare.json").read_text())
    native, psfs, _ = load_inputs(cfg)
    names = cfg.band_names
    matched = _load_bands(names, cfg.out / "matched")
    mpsfs = _matched_psfs(psfs, list(np.load(cfg.out / "matched" / "kernels.npy")))
    seds, mags = sed_library(cfg)[sed_class]
    pos = np.array(prep["positions"])
    dets = {m.name: _read_image(m, cfg.out / "images" / f"{m.name}.fits") for m in cfg.methods}
    thr = {n: {r: prep["methods"][n][r]["threshold"] for r in RULES} for n in dets}
    groups = {"native": {m.name: dets[m.name] for m in cfg.methods if m.kind == "exact"},
              "matched": {m.name: dets[m.name] for m in cfg.methods if m.kind != "exact"}}
    tabs = []
    for j, sed in enumerate(seds):
        p = pos[np.arange(len(pos)) % len(seds) == j]
        if not len(p):
            continue
        for group, (b, pf) in (("native", (native, psfs)), ("matched", (matched, mpsfs))):
            if groups[group]:
                t = completeness(b, groups[group], pf, sed, mags, p, cfg.inject_config(), cfg.segment, thresholds=thr)
                t["sed_index"] = j
                tabs.append(t)
    tab = vstack(tabs)
    tab["sed_class"] = sed_class
    tab.meta.update(name=cfg.name, onecat=code_version(), seconds=round(time.time() - t0))
    tab.write(cfg.out / f"injections_{sed_class}.ecsv", overwrite=True)
    log.info("%s: %d rows (%.0f s)", sed_class, len(tab), time.time() - t0)
    return tab


def summarize(cfg: StrategyConfig) -> dict:
    """Step 7: m50 per method, SED class and rule from the injection tables; writes results.json and results.md."""
    prep = json.loads((cfg.out / "prepare.json").read_text())
    res: dict = {"name": cfg.name, "onecat": prep["onecat"], "p_astro": cfg.p_astro, "reference": cfg.reference,
                 "common_false_count": prep["common_false_count"], "methods": prep["methods"], "m50": {}}
    classes = []
    for f in sorted(cfg.out.glob("injections_*.ecsv")):
        tab = Table.read(f)
        cls = f.stem.removeprefix("injections_")
        classes.append(cls)
        for rule in RULES:
            for m in cfg.methods:
                s = tab[(tab["stack"] == m.name) & (tab["rule"] == rule)]
                res["m50"].setdefault(rule, {}).setdefault(m.name, {})[cls] = round(logistic_fit(s["mag"], s["detected"])[0], 3)
    (cfg.out / "results.json").write_text(json.dumps(res, indent=1))
    lines = [f"# {cfg.name}: m50 (AB mag, 50% completeness)", "",
             f"onecat {prep['onecat']}; region {prep['region']}; reference {cfg.reference}.", ""]
    for rule, what in (("pastro", f"each method at p_astro = {cfg.p_astro}"),
                       ("equal_false", f"every method at {prep['common_false_count']} false detections")):
        lines += [f"## {what}", "", "| method | threshold | data | false | " + " | ".join(classes) + " |",
                  "|---|---|---|---|" + "---|" * len(classes)]
        for m in cfg.methods:
            i = prep["methods"][m.name][rule]
            m50 = res["m50"].get(rule, {}).get(m.name, {})
            lines.append(f"| {m.name} | {i['threshold']:.3f} | {i['n_data']} | {i['n_false']} | "
                         + " | ".join(f"{m50[c]:.2f}" if c in m50 else "" for c in classes) + " |")
        lines.append("")
    (cfg.out / "results.md").write_text("\n".join(lines))
    return res


def run(cfg: StrategyConfig, step: str = "all", sed: str | None = None) -> None:
    """Run one step (prepare, inject, summarize) or all of them; `sed`: one SED class for inject."""
    if step in ("prepare", "all"):
        prepare(cfg)
    if step in ("inject", "all"):
        for cls in ([sed] if sed else list(sed_library(cfg))):
            inject(cfg, cls)
    if step in ("summarize", "all"):
        summarize(cfg)
    if step not in ("prepare", "inject", "summarize", "all"):
        raise ValueError(f"unknown step {step!r}")
