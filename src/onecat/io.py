"""Write and read a detection image: G and its sibling files.

For a detection image at `<name>.fits` (or `.fits.gz`):
    <name>.fits             G (float32); header: ONECAT, KEFF, DETTHR, FLAGTHR, KERNFWHM, NTEMPL, TMPLnnn, SIGMnnn
    <name>_template.fits    index of the winning template (int16, -1 without data)
    <name>_flags.fits       flag map (bit k: S_k >= FLAGTHR)
    <name>_meta.json        bands, templates with their weights, noise factors, sigma_k, K_eff, thresholds, kernel
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from onecat.detimage import DetectionImage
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
    head["KEFF"] = (round(det.k_eff, 4), "effective number of independent templates")
    head["DETTHR"] = (round(det.thresh_sigma, 4), "SEP threshold on this image (sigma; no filter)")
    head["FLAGTHR"] = (round(det.thresh_flag, 4), "single-template threshold on S_k (flag map)")
    head["KERNFWHM"] = (det.kernel_fwhm, "Gaussian smoothing FWHM (px), every template")
    head["NTEMPL"] = (len(det.bank), "templates")
    for i, (name, s) in enumerate(zip(det.names, det.sigmas)):
        head[f"TMPL{i:03d}"] = name
        head[f"SIGM{i:03d}"] = (round(float(s), 6), f"smoothed noise of {name}")
    fits.PrimaryHDU(det.g, head).writeto(path, overwrite=True)
    fits.PrimaryHDU(det.kmax, head).writeto(sibling(path, "_template.fits" + (".gz" if gz else "")), overwrite=True)
    fits.PrimaryHDU(det.bits, head).writeto(sibling(path, "_flags.fits" + (".gz" if gz else "")), overwrite=True)
    meta = {
        "onecat": __version__, "bands": det.bands, "kernel_fwhm": det.kernel_fwhm, "k_eff": det.k_eff,
        "thresh_sigma": det.thresh_sigma, "thresh_flag": det.thresh_flag, "sigmas": [float(s) for s in det.sigmas],
        "templates": [{"name": t.name, "weights": [float(w) for w in t.weights]} for t in det.bank],
        "noise": [{"thresholds": nf.thresholds.tolist(), "factors": nf.factors.tolist()} for nf in det.noise],
    }
    sibling(path, "_meta.json").write_text(json.dumps(meta, indent=1))


def read_detection(path: str | Path) -> DetectionImage:
    """The DetectionImage written by write_detection (images memory-mapped where possible)."""
    gz = str(path).endswith(".gz")
    meta = json.loads(sibling(path, "_meta.json").read_text())
    return DetectionImage(
        g=fits.getdata(path),
        kmax=fits.getdata(sibling(path, "_template.fits" + (".gz" if gz else ""))),
        bits=fits.getdata(sibling(path, "_flags.fits" + (".gz" if gz else ""))),
        bank=[Template(t["name"], np.array(t["weights"])) for t in meta["templates"]],
        bands=meta["bands"],
        noise=[NoiseFactors(np.array(n["thresholds"]), np.array(n["factors"])) for n in meta["noise"]],
        sigmas=np.array(meta["sigmas"]), k_eff=meta["k_eff"], thresh_sigma=meta["thresh_sigma"],
        thresh_flag=meta["thresh_flag"], kernel_fwhm=meta["kernel_fwhm"],
    )
