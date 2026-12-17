"""Shared set-up of the segmentation tests (seg_thresh_kron.py, seg_uses.py): the detection map, its noise
autocorrelation, the PSF and the segmentation methods compared.

Detection map D: the F444W science of a UDS n3.0 section (the whole 4096^2 by default), smoothed with onecat's
detection kernel (Gaussian, FWHM 4 px) and divided by its local noise (prepare: from the weight map, scaled on blank
sky). Its noise autocorrelation is measured on its blank sky
(onecat.noise.pixel_autocorrelation, lags up to 12 px): the drizzle correlation of the pixels and the kernel's. The PSF
is the F444W STDPSF on the 40 mas grid (psf40.py); the PSF profile on D is PSF * kernel, peak 1.

Methods (segment of a source, from the detection segmentation at T):
    det        the detection segments
    g3 ... g1  grown to a fixed level of D (segment.grow_segmentation)
    rings      grown ring by ring while each ring has S/N >= 2 (segment.grow_rings, measured autocorrelation);
               rings<k>: at k sigma per ring (e.g. rings3)
    psf_rings  the PSF support of its peak down to 1 sigma per pixel, then rings (grow_rings with psf_profile)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from psf40 import psf40
from scipy.signal import fftconvolve

CUT = (slice(512, 1536), slice(512, 1536))
T_DET = 4.0
KERNEL_FWHM = 4.0
RING_SNR = 2.0
PSF_LEVEL = 1.0
GROWN = (3.0, 2.5, 2.0, 1.5, 1.0)
METHODS = ("det", *(f"g{g:g}" for g in GROWN), "rings", "psf_rings")


def gaussian(fwhm: float, half: int) -> np.ndarray:
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    g = np.exp(-(xx**2 + yy**2) / (2 * (fwhm / 2.3548) ** 2))
    return g / g.sum()


def prepare(section: Path, cut: tuple[slice, slice] | None = None) -> dict:
    """sci, wht, sigmap (local noise of the smoothed map), sigma_k (its median), D, its blank-sky mask, acf, psf,
    kernel and profile. The whole section unless cut. D is unit noise everywhere: the smoothed science over
    sqrt(kernel^2 * (1/wht)), scaled once by the width of the result on blank sky (so the weight map's own scale and
    the drizzle correlation drop out), because the depth varies across the section."""
    from onecat.noise import blank_sky, pixel_autocorrelation

    sl = cut if cut is not None else (slice(None), slice(None))
    sci = np.load(section / "f444w_sci.npy", mmap_mode="r")[sl].astype(np.float64)
    wht = np.load(section / "f444w_wht.npy", mmap_mode="r")[sl].astype(np.float64)
    good = wht > 0
    kernel = gaussian(KERNEL_FWHM, 12)
    sm = fftconvolve(np.where(good, sci, 0.0), kernel, mode="same")
    var = fftconvolve(np.where(good, 1.0 / np.where(good, wht, 1.0), 0.0), kernel**2, mode="same")
    rel = np.sqrt(np.clip(var, 1e-30, None))
    bs = blank_sky(sm / rel, good)
    sigmap = rel * bs.width
    d = np.where(good, sm / sigmap, 0.0)
    acf = pixel_autocorrelation(d, bs.mask, r=12, size=1024)
    psf = psf40()
    prof = fftconvolve(psf, kernel, mode="same")
    return {"sci": sci, "wht": wht, "sigmap": sigmap, "sigma_k": float(np.median(sigmap[good])), "d": d,
            "blank": bs.mask, "acf": acf, "psf": psf, "kernel": kernel, "profile": prof / prof.max()}


def segmentations(det: np.ndarray, seg, acf: np.ndarray, profile: np.ndarray, methods=METHODS) -> dict:
    """{method: Segmentation} of the detection map det from its detection segmentation seg."""
    from onecat.segment import grow_rings, grow_segmentation

    out = {}
    for m in methods:
        if m == "det":
            out[m] = seg
        elif m.startswith("g"):
            out[m] = grow_segmentation(det, seg, float(m[1:]), T_DET)
        elif m.startswith("rings"):                      # "rings" at RING_SNR, "rings3" at 3 sigma per ring
            out[m] = grow_rings(det, seg, T_DET, float(m[5:] or RING_SNR), acf)
        elif m == "psf_rings":
            out[m] = grow_rings(det, seg, T_DET, RING_SNR, acf, psf_profile=profile, psf_level=PSF_LEVEL)
        else:
            raise ValueError(f"unknown method {m!r}")
    return out
