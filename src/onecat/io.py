"""Write and read a detection image: G and its sibling files.

For a detection image at `<name>.fits` (or `.fits.gz`):
    <name>.fits             G (float32); header: ONECAT, KEFF, DETTHR, FLAGTHR, KERNFWHM, NTEMPL, TMPLnnn, SIGMnnn
    <name>_template.fits    index of the winning template (int16, -1 without data)
    <name>_flags.fits       flag map (bit k: S_k >= FLAGTHR)
    <name>_meta.json        bands, templates with their weights, noise factors, sigma_k, K_eff, thresholds, kernel;
                            exact filter: combine, per-band kernels, band correlations, null table, flux prior
    <name>_snr.fits         exact filter: S/N of the winning template (float32)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from onecat.detimage import DetectionImage
from onecat.matched import NullTable
from onecat.noise import NoiseFactors
from onecat.templates import Template


def sibling(path: str | Path, suffix: str) -> Path:
    """<name><suffix> for <name>.fits or <name>.fits.gz (suffix includes its extension)."""
    p = str(path)
    for ext in (".fits.gz", ".fits"):
        if p.endswith(ext):
            return Path(p[: -len(ext)] + suffix)
    raise ValueError(f"{path}: expected a .fits or .fits.gz name")


def write_detection(det: DetectionImage, path: str | Path, header: fits.Header | None = None) -> None:
    """Write G at `path` and the template map, flag map and meta next to it; `header` (e.g. the WCS) is copied in."""
    from onecat import __version__

    gz = str(path).endswith(".gz")
    head = fits.Header() if header is None else header.copy()
    head["ONECAT"] = (__version__, "onecat version")
    if np.isfinite(det.k_eff):                                   # exact filter with the "mc" null: no K_eff
        head["KEFF"] = (round(det.k_eff, 4), "effective number of independent templates")
    head["DETTHR"] = (round(det.thresh_sigma, 4), "SEP threshold on this image (sigma; no filter)")
    head["FLAGTHR"] = (round(det.thresh_flag, 4), "threshold on S_k of the flag map (the union's)")
    head["KERNFWHM"] = (det.kernel_fwhm, "Gaussian smoothing FWHM (px), every template")
    head["NTEMPL"] = (len(det.bank), "templates")
    for i, (name, s) in enumerate(zip(det.names, det.sigmas)):
        head[f"TMPL{i:03d}"] = name
        head[f"SIGM{i:03d}"] = (round(float(s), 6), f"smoothed noise of {name}")
    fits.PrimaryHDU(det.g, head).writeto(path, overwrite=True)
    fits.PrimaryHDU(det.kmax, head).writeto(sibling(path, "_template.fits" + (".gz" if gz else "")), overwrite=True)
    fits.PrimaryHDU(det.bits, head).writeto(sibling(path, "_flags.fits" + (".gz" if gz else "")), overwrite=True)
    if det.smax is not None:
        fits.PrimaryHDU(det.smax, head).writeto(sibling(path, "_snr.fits" + (".gz" if gz else "")), overwrite=True)
    meta = {
        "onecat": __version__, "bands": det.bands, "kernel_fwhm": det.kernel_fwhm,
        "k_eff": det.k_eff if np.isfinite(det.k_eff) else None,
        "thresh_sigma": det.thresh_sigma, "thresh_flag": det.thresh_flag, "sigmas": [float(s) for s in det.sigmas],
        "templates": [{"name": t.name, "weights": [float(w) for w in t.weights], "prior": t.prior} for t in det.bank],
        "noise": [{"thresholds": nf.thresholds.tolist(), "factors": nf.factors.tolist(),
                   **({} if nf.region_factors is None else {"region_factors": np.asarray(nf.region_factors).tolist()}),
                   **({} if nf.region_sky is None else {"region_sky": np.asarray(nf.region_sky).tolist()})}
                  for nf in det.noise],
        "filter": det.filter, "combine": det.combine,
    }
    if det.filter == "exact":
        meta.update(kernels=[k.tolist() for k in det.kernels], corr=None if det.corr is None else det.corr.tolist(),
                    null=None if det.null is None else {"stat": det.null.stat.tolist(), "g": det.null.g.tolist()},
                    flux_scale=None if det.flux_scale is None else det.flux_scale.tolist(),
                    null_union=None if det.null_union is None or det.null_union is det.null else
                    {"stat": det.null_union.stat.tolist(), "g": det.null_union.g.tolist()})
    sibling(path, "_meta.json").write_text(json.dumps(meta, indent=1))


def read_detection(path: str | Path, images: bool = True) -> DetectionImage:
    """The DetectionImage written by write_detection (images memory-mapped where possible).

    Args:
        images: False: the meta only (noise factors, kernels, null table, thresholds, templates), with empty images,
            for windowed rebuilds (DetectionImage.build(..., like=)) that do not need G of the field.
    """
    gz = str(path).endswith(".gz")
    empty = np.zeros((0, 0), np.float32)

    def image(suffix: str) -> np.ndarray:
        if not images:
            return empty
        return fits.getdata(path) if suffix == "" else fits.getdata(sibling(path, suffix + (".gz" if gz else "")))

    meta = json.loads(sibling(path, "_meta.json").read_text())
    exact = meta.get("filter", "stack") == "exact"
    extra = {}
    if exact:
        null = meta.get("null")
        null = None if null is None else NullTable(np.array(null["stat"]), np.array(null["g"]))
        nu = meta.get("null_union")
        extra = {"filter": "exact", "combine": meta["combine"], "kernels": [np.array(k) for k in meta["kernels"]],
                     "corr": None if meta.get("corr") is None else np.array(meta["corr"]),
                     "null": null,
                     "null_union": ((null if meta["combine"] == "union" else None) if nu is None
                                    else NullTable(np.array(nu["stat"]), np.array(nu["g"]))),
                     "flux_scale": None if meta.get("flux_scale") is None else np.array(meta["flux_scale"]),
                     "smax": image("_snr.fits")}
    return DetectionImage(
        g=image(""),
        kmax=image("_template.fits"),
        bits=image("_flags.fits"),
        bank=[Template(t["name"], np.array(t["weights"]), t.get("prior", 1.0)) for t in meta["templates"]],
        bands=meta["bands"],
        noise=[NoiseFactors(np.array(n["thresholds"]), np.array(n["factors"]),
                            np.array(n["region_factors"]) if "region_factors" in n else None,
                            np.array(n["region_sky"]) if "region_sky" in n else None) for n in meta["noise"]],
        sigmas=np.array(meta["sigmas"]), k_eff=float("nan") if meta["k_eff"] is None else meta["k_eff"], thresh_sigma=meta["thresh_sigma"],
        thresh_flag=meta["thresh_flag"], kernel_fwhm=meta["kernel_fwhm"], **extra,
    )
