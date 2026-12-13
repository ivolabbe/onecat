"""Injection test of the Max EL matched detection image against the chi-mean (MINERVA-UDS n3.0 mosaics, OzStar).

1. Coverage of the 24 chi-mean bands (weights, 64 px blocks); a 4096 x 4096 px section inside the F335M footprint
   with the best coverage of the other bands.
2. Section cut of every band (background-subtracted science, weight); per-band noise rescaling (aperpy
   max_matched.noise_region_factors, the procedure of scaled_chi_mean).
3. Detection images: chi-mean (aperpy formula) and the release LW stack on the native bands; max-matched (aperpy
   max_matched) and the NIRCam opt stack (the z7 stack: every NIRCam band redward of F090W, weights 1 / rms_b^2) on the
   bands PSF-matched to F444W (aperpy-style Wiener kernels), each template smoothed with the release Gaussian
   (FWHM 3.5 px) before SEP, which runs without a filter at the release threshold in units of the smoothed noise; the LW stack (F277W+F356W+F444W, weight-map
   noise as in aperpy noise_equalized); SEP with the release
   DETECTION_PARAMS of MINERVA v1.4 (thresh 1.2, minarea 3, Gaussian kernel FWHM 3.5 px, 64 levels, contrast 1e-5,
   no cleaning).
   Detection counts on the data, on the negated data (false detections from the real noise and artifacts; not for
   the sign-blind chi-mean) and on white noise of the measured pixel rms (idealized, for relative comparison; zero
   where the rms exceeds MM_NOISE_CLIP times the band median, the weight-map edge).
4. Injections at random empty positions of exponential sources of r_e = MM_RE_ARCSEC (default 0.07", the size of
   F444W ~ 30 AB galaxies; 0: point sources) convolved with the release PSFs (PSF-matched images: also with the matching
   kernels): a line in F335M (and in F356W at the
   bandwidth ratio 0.4286), a z = 9 or z = 8 continuum (flat f_nu redward of Lyman alpha), the little red dot
   A2744-QSO1 (z = 7.04) and a quiescent galaxy at z = 3 (band shapes of aperpy max_matched.SHAPE_TEMPLATES, which
   max-matched also uses as templates). Recovered: a detection within
   2.5 px of the injected position in a 128 x 128 px window. Completeness per magnitude, logistic fit, 50% points.
5. Post-hoc selection on one template X per SED (SELECTION_TEMPLATE): (a) full pipeline: detected in the max-matched
   image and bit X of the flag segmentation map set on at least minarea pixels of its segment (det_flag in the catalog);
   (b) single template: template_selection passes on that image at the injected position. (a) and (b) should agree.
Equal purity (MM_CAL): "white_noise" (default) puts every detection image at MM_FA white-noise detections per section;
"negated" puts max-matched at MM_FALSE_FRAC (0.10) negated over data detections in its faintest factor of two in
single-template significance, the NIRCam opt and LW stacks at the same number of negated detections, and keeps the
chi-mean at its release threshold (sign-blind: its false detections cannot be counted).
MM_CHI_SMOOTH=1 adds two detection images (v13): the chi-mean of the band S/N images smoothed with the release kernel
before combining (chi_smooth; the release chi-mean squares the unsmoothed pixels and SEP smooths afterwards), and its
positive-only version (chi_pos: only S/N > 0 counts, so it keeps the sign and has a negated-data test). Each is
normalized per number of bands to zero mean and unit variance and detected without a further filter. The empty
positions are still chosen on the four original images (ORIG), so they stay those of v01-v12. MM_UNION=1 adds the
union of single bands: max-matched with one template per band with data (PSF-matched, its own K_eff and sigma_k).
MM_NOISE=colored (v15): the equal-purity calibration noise carries each band's measured pixel correlations (masked
autocorrelation of sci/rms on empty sky within MM_ACF_R px, turned into a coloring kernel), so the calibration holds for
the squared (chi-mean) images too; the draws are those of the white noise, so the positions stay v11's.
MM_NOISE_CORR=1 (v18, with MM_WEIGHT_NOISE): c_b holds for white pixels; drizzled pixels are correlated, so PSF matching
lowers their noise less, by a different amount per band. Each band's rms_m = c_b / sqrt(wht) is multiplied by g_b, the
robust sigma of K * (noise_m / rms_m) over ||K|| on the calibration noise (colored with the measured correlations; no
sources), before every PSF-matched detection image is built.
Records (v18): injections_<class>.fits, one row per injection (class, SED index, magnitude, position; per detection
image the distance to the nearest detection in the window, its cpeak and the number of detections; the selection
flags), so every number in results.json can be traced to single injections. MM_SAVE_SECTION=1 also writes section/:
every detection image of the section, the max-matched segmentation map, and the catalogs of each image on the data,
the negated data and the calibration noise at the equal-purity thresholds (data: with aperture photometry of every
band on the PSF-matched bands, 8 px diameter, errors from random empty-sky apertures).
v19: MM_BANDS and MM_REQUIRED (comma lists) replace the band list and the bands that must cover an injection position;
MM_REGIONS ("x0,y0,w,h;x0,y0,w,h", mosaic pixels) replaces the automatic square section with fixed regions, placed side
by side on one canvas with MM_GAP (256) columns without data between them (each region's border is then an image
border, as the section border is); positions keep their whole window inside data. MM_NATIVE_CMP=1 (with
MM_WEIGHT_NOISE and MM_NOISE_CORR) adds two detection images for the native against PSF-matched comparison:
max-matched on the native bands (max_matched_native: the same bank, each template smoothed with the release kernel,
rms_n,b = g_n,b / sqrt(wht_b) with g_n,b the robust sigma of K * (noise_b * sqrt(wht_b)) over ||K|| on the calibration
noise, its own K_eff) and the positive-only chi-mean smoothed first on the PSF-matched bands (chi_pos_matched).
v20: the max-matched noise treatment is the option MM_NOISE_CORR (with MM_WEIGHT_NOISE=1): 1 = c_b g_b (v18, default in
gen20.sh), 0 = c_b only (v16; the model of the onecat ebdbe30 run on the v18 section), now also with MM_NATIVE_CMP
(native g_n,b = 1). Both use the DJA weight maps, which are right for NIRCam; MIRI bands must be weighted by their
RMS maps (uds-sbkgsub-v3.1-80mas-<band>_drz_rms_extrabkg.fits), not wht.
v21: MM_NOISE_CORR=acf is "rms x corr", the noise model of the sims from 2026-12-12 on: rms_m = c_b kappa_b rms_b, with
rms_b the pixel rms (weight map times the empty-sky noise factors, as a release RMS map should be) and kappa_b =
||K * k_b * n_b|| / ||K * k_b|| from the pixel autocorrelation measured on empty sky within MM_ACF_R px (6: enough for the
detection kernel and apertures up to 8 px diameter; a 12.5 px aperture needs 12). Closed form, no simulated noise; the
native max-matched rms is kappa_n,b rms_b with kappa_n,b = ||K * n_b|| / ||K|| (also right in the mock, whose noise is
drawn at rms_b). results.json: noise_model "rms_acf", g_b holds kappa_b.
v20: the default section is one 8192 px square near the middle of the UDS NIRCam footprint (DEFAULT_REGION), covered in
the 19 default bands (16 NIRCam, all but F335M/F430M/F480M, plus F435W/F606W/F814W; worst band 97.6% on the 64 px
coverage grid, the rest SW chip gaps); all 19 are required. v01-v19 used 24 bands, 19 of them required, and the
automatic MM_SIZE square: MM_REGIONS= (empty) with MM_BANDS and MM_REQUIRED restores it.
v22: MM_LANG=1 (with MM_NATIVE_CMP) adds five detection images from per-band matched-filter maps on the native bands
(onecat.matched, Lang & Hogg 2026, AJ 171, 231; lang_methods.py): union, weighted union and Bayesian mixture over the
bank with one Gaussian (FWHM 3.5 px) for every band, the union with the injected source profile as each band's kernel,
and the union with the band correlations measured on blank sky. Their rms is the native rms of MN["rms"]; G comes from
the Monte Carlo null of each statistic; they are calibrated to equal purity like every other image.
v22 (relaunched 2026-12-13): MM_CAL=negated_frac calibrates every image with a negated-data test to the same relative
purity, MM_FALSE_FRAC (0.10) negated over data detections in its faintest factor of two (bins in cpeak; single-template
significance for the maximum images); the sign-blind chi-means keep MM_FA white-noise detections; the oracle stacks
are calibrated the same way on the data and negated data. MM_CAL_FROM=<results.json of a data run> takes that run's
thresholds (mock runs: pure noise has no relative purity of its own).
v23 (2026-12-13): the default regions move to image pixel (14000, 14000): small, 2000 x 2000 px (80 arcsec; the
default, DEFAULT_REGION) and large, 8192 x 8192 px (LARGE_REGION); v20-v22 used 8192 px at (12800, 5760). A cache
directory holds one region: a cached cut of another region or shape is an error, never overwritten. The band list
holds every band that covers more than 10% of the regions (the 19 of v20 plus F335M and F480M, 21% and 39%); an
injection position must be covered by the 19 bands of at least 90% coverage (REQUIRED). The bank file may
carry prior weights ("prior", one per template), which the weighted and Bayesian exact-filter images then use.
Writes results.json, completeness.png and selection_check.png into the output directory.
"""
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import sep
from astropy.convolution import Gaussian2DKernel
from astropy.io import fits
from astropy.nddata import block_reduce
from scipy.optimize import curve_fit
from scipy.special import log_ndtr, ndtri
from scipy.stats import chi as chidist

BASE = Path(os.environ.get("MM_BASE", "/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0"))
from mm_onecat import (BAND_EDGES, SHAPE_TEMPLATES, max_matched_arrays, noise_region_factors,  # noqa: E402
                         rescaled_rms, smoothed_template, template_bank, template_noise, template_selection)
from lang_methods import LABELS as LANG_LABELS
from lang_methods import METHODS as LANG_METHODS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("inject")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "maxmatched_test/v01"
CACHE = Path(os.environ.get("MM_CACHE", str(OUT)))        # coverage.npz and section/ of an earlier run
ONLY = [x for x in os.environ.get("MM_SEDS", "").split(",") if x]   # e.g. continuum_z9; empty: all
CONT_RANGE = tuple(float(x) for x in os.environ.get("MM_CONT_RANGE", "26.6,30.0").split(","))
LRD_RANGE = tuple(float(x) for x in os.environ.get("MM_LRD_RANGE", "25.8,30.6").split(","))
BANDS = ["f435w", "f606w", "f814w", "f090w", "f115w", "f140m", "f150w", "f162m", "f182m", "f200w", "f210m", "f250m",
         "f277w", "f300m", "f335m", "f356w", "f360m", "f410m", "f444w", "f460m", "f480m"]   # v23: every band covering
REQUIRED = [b for b in BANDS if b not in ("f335m", "f480m")]   # more than 10% of the default regions; required: >= 90%
DEFAULT_REGION = "13000,13000,2000,2000"                      # v23: x0, y0, w, h of the default (small) region (mosaic
LARGE_REGION = "9904,9904,8192,8192"                          # pixels, zero-based); the large region, same center
if os.environ.get("MM_BANDS"):                                # v19: the band list of the section
    BANDS = os.environ["MM_BANDS"].split(",")
if os.environ.get("MM_REQUIRED"):                             # v19: bands that must cover an injection position
    REQUIRED = os.environ["MM_REQUIRED"].split(",")
REGIONS = [tuple(int(v) for v in r.split(",")) for r in os.environ.get("MM_REGIONS", DEFAULT_REGION).split(";") if r]   # v19: (x0, y0, w, h)
GAP = int(os.environ.get("MM_GAP", "256"))                    # v19: columns without data between the regions
ACS = {"f435w", "f606w", "f775w", "f814w", "f850lp"}
SIZE, BLOCK, WIN, NPOS = (int(os.environ.get(k, v)) for k, v in (("MM_SIZE", 4096), ("MM_BLOCK", 64), ("MM_WIN", 128), ("MM_NPOS", 220)))
ZP = 28.9                                                    # 10 nJy units
# MINERVA pipeline v1.4 DETECTION_PARAMS (aperpy b1ee9dd, S. Cutler, 2026-12-04; filter: Gaussian FWHM 3.5 px);
# v01-v10 used deblend_nthresh 32, deblend_cont 1e-4
DET = dict(thresh=1.2, minarea=3, deblend_nthresh=64, deblend_cont=1e-5, clean=False, clean_param=1.0)
KERNEL = np.array(Gaussian2DKernel(x_stddev=3.5 / 2.35, factor=1))
sep.set_extract_pixstack(10_000_000)
sep.set_sub_object_limit(10_000)


def key(b):
    return b if b in ACS else ("f150w2-f162m" if b == "f162m" else f"{b}-clear")


def fname(b, kind):
    return BASE / "mosaics" / f"uds-grizli-v8.0-minerva-v3.0-40mas-{key(b)}_drc_{kind}.fits.gz"


SELECTION_TEMPLATE = {"line_f335m": "line_f335m", "line_f410m": "line_f410m", "continuum_z9": "z7", "continuum_z8": "z7", "lrd_qso1": "lrd_qso1",
                      "quiescent_z3": "quiescent_z3"}
TITLES = {"line_f335m": "Line in F335M (+F356W)", "line_f410m": "Line in F410M (+F444W)", "continuum_z9": "Continuum, z = 9", "continuum_z8": "Continuum, z = 8",
          "lrd_qso1": "LRD, A2744-QSO1 SED (z = 7.04)", "quiescent_z3": "Quiescent, z = 3"}


def flat_above_lyman(z, bands):
    """Flat f_nu redward of Lyman alpha at redshift z: the fraction of each band above the break."""
    lb = 0.1216 * (1 + z)
    return {b: float(np.clip((BAND_EDGES[b][1] - lb) / (BAND_EDGES[b][1] - BAND_EDGES[b][0]), 0, 1)) for b in bands}


def sed_library(bands):
    """Injected SEDs per class (a list of relative f_nu per band; position i takes SED i mod len), their normalization
    band and magnitude grid: from MM_SED_FILE (v14) or the built-in five (one SED per class; v20: the line in F410M)."""
    grid = lambda lo, hi: np.round(np.arange(lo, hi + 0.01, 0.15), 2)
    if SED_FILE:
        d = json.load(open(SED_FILE))
        return d["seds"], d["norm"], {k: grid(*v) for k, v in d["mags"].items()}
    seds = {"line_f410m": {"f410m": 1.0, "f444w": (BAND_EDGES["f410m"][1] - BAND_EDGES["f410m"][0]) / (BAND_EDGES["f444w"][1] - BAND_EDGES["f444w"][0])},
            "continuum_z9": flat_above_lyman(9.0, bands), "continuum_z8": flat_above_lyman(8.0, bands),
            "lrd_qso1": {b: SHAPE_TEMPLATES["lrd_qso1"][b] for b in bands},
            "quiescent_z3": {b: SHAPE_TEMPLATES["quiescent_z3"][b] for b in bands}}
    norm = {"line_f410m": "f410m", "continuum_z9": "f444w", "continuum_z8": "f444w", "lrd_qso1": "f444w", "quiescent_z3": "f444w"}
    mags = {"line_f410m": grid(24.2, 29.4), "continuum_z9": grid(*CONT_RANGE), "continuum_z8": grid(*CONT_RANGE), "lrd_qso1": grid(*LRD_RANGE),
            "quiescent_z3": grid(*CONT_RANGE)}
    return {k: [v] for k, v in seds.items()}, norm, mags


MM = {}   # max-matched settings of the section: k_eff, sigmas, thresh_detect, thresh_flag (set in main)
MATCH_BAND = "f444w"
PRESMOOTHED = ("max_matched", "nircam_opt", "chi_smooth", "chi_pos", "union", "max_matched_native", "chi_pos_matched",
               *LANG_METHODS)
ORIG = ("chi_mean", "max_matched", "nircam_opt", "lw_stack")   # the images that choose the empty positions (v01-v12)
CHI_SMOOTH = os.environ.get("MM_CHI_SMOOTH", "0") == "1"      # add the chi-means smoothed before combining (v13)
CHI_POS_REL = os.environ.get("MM_CHI_POS_REL", "0") == "1"   # v17: aperpy main's positive-only chi-mean (unsmoothed)
CHISIG = []                                                   # smoothed S/N noise per band, measured on the data (main)
UNION = os.environ.get("MM_UNION", "0") == "1"                # add the union of single bands (v13)
UN = {}                                                       # its template rows, K_eff and sigma_k (main)
SED_FILE = os.environ.get("MM_SED_FILE", "")                  # v14: test SEDs (lists per class, cycled over positions)
BANK_FILE = os.environ.get("MM_BANK_FILE", "")                # v14: max-matched bank (names, weights per band)
ORACLE = os.environ.get("MM_ORACLE", "0") == "1"              # v14: the stack built for each injected SED
MOCK = os.environ.get("MM_MOCK", "0") == "1"                  # v14: white noise at the section's depths as the data
COLORED = os.environ.get("MM_NOISE", "white") == "colored"    # v15: calibration noise with the data's pixel correlations
WEIGHT_NOISE = os.environ.get("MM_WEIGHT_NOISE", "0") == "1"  # v16: noise of the PSF-matched bands from the weight maps,
#   rms_b = c_b / sqrt(wht_b) with c_b = ||K * k_b|| / ||K|| (k_b: the band's matching kernel), so sigma_k = ||K|| for every
#   template and K_eff follows from the template correlations; no noise measured on the data (user decision 2026-12-11)
POSITIONS_FROM = os.environ.get("MM_POSITIONS", "")          # v16: injection positions of an earlier run (positions.npy)
NOISE_ACF = os.environ.get("MM_NOISE_CORR", "0") == "acf"     # v21: rms x corr, closed form from the measured autocorrelation
NOISE_CORR = os.environ.get("MM_NOISE_CORR", "0") == "1" or NOISE_ACF   # v18: the pixel correlations in the PSF-matched noise (1: g_b)
GB = {}   # v18: g_b per band
SAVE_SECTION = os.environ.get("MM_SAVE_SECTION", "0") == "1"  # v18: section images and catalogs (one job per mode)
NATIVE_CMP = os.environ.get("MM_NATIVE_CMP", "0") == "1"      # v19: max-matched native, positive chi-mean PSF-matched
MN = {}            # v19: native max-matched: rms_n, k_eff, sigmas, g_n per band (main)
CHISIG_M = []      # v19: smoothed S/N noise per PSF-matched band, measured on the data (main)
LANG = os.environ.get("MM_LANG", "0") == "1"                  # v22: exact-filter detection maps (lang_methods.py)
LG = {}            # v22: their kernels, priors, band correlations and null tables (main)
ACF_R = int(os.environ.get("MM_ACF_R", "6"))                  # v15: half size (px) of the measured noise autocorrelation   # detection images smoothed before SEP (no filter, MM["thresh_detect"])


def matching_kernels(psf, target=MATCH_BAND):
    """PSF-matching kernels to the target band as aperpy make_psfs.py builds them (photutils Wiener kernel, Laplacian
    penalty; regularization 3e-5 for ACS and F430M, F460M, F480M, 1e-4 otherwise; config_example.py), unit sum."""
    from photutils.psf_matching import make_wiener_kernel
    out = {}
    for b, p in psf.items():
        if b == target:
            k = np.zeros_like(p, dtype=np.float64)
            k[p.shape[0] // 2, p.shape[1] // 2] = 1.0
        else:
            reg = 3e-5 if (b in ACS or b in ("f430m", "f460m", "f480m")) else 1e-4
            k = make_wiener_kernel(p.astype(np.float64), psf[target].astype(np.float64), regularization=reg, penalty="laplacian")
        out[b] = (k / k.sum()).astype(np.float32)
    return out


def gaussian_fwhm(p):
    """FWHM (px) of a 2D Gaussian fitted to the core (25 x 25 px) of a PSF."""
    from astropy.modeling import fitting, models
    n = p.shape[0]
    yy, xx = np.mgrid[:n, :n]
    s = slice(n // 2 - 12, n // 2 + 13)
    g = fitting.LevMarLSQFitter()(models.Gaussian2D(p.max(), n // 2, n // 2, 1.5, 1.5), xx[s, s], yy[s, s], p[s, s])
    return float(2.355 * np.sqrt(abs(g.x_stddev.value * g.y_stddev.value)))


def psf_match(scis, whts, kern, base=None):
    """PSF-matched bands (FFT convolution with each band's kernel) and their rms, rescaled per weight region as the
    native bands (the convolution changes the pixel noise)."""
    from scipy.signal import fftconvolve
    sm_, rm_ = [], []
    kn = float(np.sqrt((KERNEL.astype(float) ** 2).sum()))
    for b, s, w in zip(BANDS, scis, whts):
        m_ = fftconvolve(s, kern[b], mode="same").astype(np.float32)
        if WEIGHT_NOISE and (w > 0).mean() > 0.05:                 # weight map, scaled by the matching kernel's noise drop
            c_b = float(np.sqrt((fftconvolve(KERNEL.astype(float), kern[b].astype(float)) ** 2).sum())) / kn
            CB[b] = round(c_b, 4)
            r0_ = base[BANDS.index(b)] if base is not None else np.where(w > 0, 1 / np.sqrt(np.where(w > 0, w, 1)), np.inf)
            r_ = np.where(w > 0, c_b * r0_, np.inf).astype(np.float32)
        elif (w > 0).mean() > 0.05:
            th, fa = noise_region_factors(m_, w, 3)
            r_ = rescaled_rms(w, th, fa).astype(np.float32)
        else:
            r_ = np.full(w.shape, np.inf, np.float32)
        sm_.append(np.where(w > 0, m_, 0).astype(np.float32)); rm_.append(r_)
    return sm_, rm_


CB = {}   # v16: c_b per band (weight-map noise)
CAL = {}  # equal-purity thresholds per detection image (set in main; empty: release thresholds)
FA_TARGET = int(os.environ.get("MM_FA", "10"))   # false detections per section in white noise, every detection image
CAL_ON = os.environ.get("MM_CAL", "white_noise")   # equal purity from white noise, "negated" (equal negated count) or
                                                    # "negated_frac" (v22: every image at FALSE_FRAC, relative)
CAL_FROM = os.environ.get("MM_CAL_FROM", "")      # v22: thresholds from the results.json of a data run (mock runs)
SIGN_BLIND = ("chi_mean", "chi_smooth")           # no negated-data test (the image does not change sign)
PASTRO = float(os.environ.get("MM_PASTRO", "0.8"))   # v22 "pastro": p_astro of the faintest catalog entries
PASTRO_NMIN = int(os.environ.get("MM_PASTRO_NMIN", "50"))   # negated detections in the slice that measures p_astro
PASTRO_REF = os.environ.get("MM_PASTRO_REF", "max_matched")   # its false count at PASTRO is the common false count
PASTRO_WIDTH = 0.4                                # mag, widest slice; the scan reaches 0.7 x the release threshold
THR = {"pastro": {}, "equal_false": {}, "negated_at_pastro": {}, "pastro_at_equal_false": {}}   # v22 (main)
FALSE_FRAC = float(os.environ.get("MM_FALSE_FRAC", "0.10"))   # negated: max-matched false fraction in its faintest x2
NOISE_CLIP = float(os.environ.get("MM_NOISE_CLIP", "5"))   # white noise: zero where rms > NOISE_CLIP x band median


def white_noise(rng, rmss):
    """White noise of the per-pixel rms of each band, zero without data and where the rms exceeds NOISE_CLIP times the
    band median: weight-map edge pixels (rms up to 1e5 x median) whose draws PSF matching would spread into their
    neighbors as spikes the data do not have. One full-size draw per band, so the rng state stays that of v01-v09."""
    out = []
    for r in rmss:
        z = rng.normal(0, 1, r.shape).astype(np.float32)
        f = np.isfinite(r)
        lim = NOISE_CLIP * float(np.median(r[f])) if f.any() else 0.0
        out.append(np.where(f & (r <= lim), z * np.where(f, r, 0), 0).astype(np.float32))
    return out


def noise_kernel(z, mask, r=ACF_R, size=2048):
    """Coloring kernel of one band: the masked autocorrelation of its normalized noise z = sci / rms (empty sky: mask
    True) within +-r px, turned into a kernel whose convolution of unit white noise has that autocorrelation (the
    square root of the non-negative part of its power spectrum), unit sum of squares (unit pixel variance)."""
    ny, nx = z.shape
    sl = (slice((ny - min(ny, size)) // 2, (ny + min(ny, size)) // 2), slice((nx - min(nx, size)) // 2, (nx + min(nx, size)) // 2))
    zm, m = np.where(mask[sl], z[sl], 0).astype(np.float64), mask[sl].astype(np.float64)
    zm -= m * (zm.sum() / max(m.sum(), 1))
    f = lambda a: np.fft.irfft2(np.abs(np.fft.rfft2(a)) ** 2, s=a.shape)
    acf = f(zm) / np.maximum(f(m), 1)
    acf = np.fft.fftshift(acf)
    cy, cx = acf.shape[0] // 2, acf.shape[1] // 2
    rho = acf[cy - r:cy + r + 1, cx - r:cx + r + 1] / acf[cy, cx]
    n = 64
    pad = np.zeros((n, n)); pad[n // 2 - r:n // 2 + r + 1, n // 2 - r:n // 2 + r + 1] = rho
    psd = np.clip(np.fft.fft2(np.fft.ifftshift(pad)).real, 0, None)
    k = np.fft.fftshift(np.fft.ifft2(np.sqrt(psd)).real)[n // 2 - r:n // 2 + r + 1, n // 2 - r:n // 2 + r + 1]
    return (k / np.sqrt((k ** 2).sum())).astype(np.float32), float(rho[r, r + 1]), float(rho[r + 1, r])


def acf_noise_factor(filt, nk):
    """Noise of an image filtered with filt over its white-noise value, for pixel noise with the coloring kernel nk
    (noise_kernel): ||filt * nk|| / ||filt||. Closed form: no simulated noise."""
    from scipy.signal import fftconvolve
    filt = np.asarray(filt, float)
    return float(np.sqrt((fftconvolve(filt, np.asarray(nk, float)) ** 2).sum() / (filt ** 2).sum()))


def colored_noise(rng, rmss, kernels):
    """As white_noise (the same draws, so the rng state is unchanged), each band's unit noise convolved with its
    coloring kernel before scaling by the rms: noise with the data's pixel correlations."""
    from scipy.signal import fftconvolve
    out = []
    for r, k in zip(rmss, kernels):
        z = rng.normal(0, 1, r.shape).astype(np.float32)
        if k is not None:
            z = fftconvolve(z, k, mode="same").astype(np.float32)
        f = np.isfinite(r)
        lim = NOISE_CLIP * float(np.median(r[f])) if f.any() else 0.0
        out.append(np.where(f & (r <= lim), z * np.where(f, r, 0), 0).astype(np.float32))
    return out


def threshold(meth):
    """Threshold of a detection image: calibrated (CAL) or the release one (pre-smoothed images: in sigma of their
    smoothed noise; the others: SEP's thresh on the filtered image)."""
    if meth in CAL:
        return CAL[meth]
    if meth in PRESMOOTHED:
        return MM["thresh_opt" if meth == "nircam_opt" else "thresh_detect"]
    return DET["thresh"]


RE_ARCSEC = float(os.environ.get("MM_RE_ARCSEC", "0.07"))   # injected source: exponential of this r_e (0: point source)


def source_profiles(psf, kern, r_e_arcsec=RE_ARCSEC, pix=0.04):
    """Injected source per band (unit sum): an exponential of half-light radius r_e_arcsec (0: a point source) convolved
    with the band's PSF (native images) and, for the PSF-matched images, also with its matching kernel."""
    from astropy.modeling.models import Sersic2D
    from scipy.signal import fftconvolve
    n = next(iter(psf.values())).shape[0]
    if r_e_arcsec > 0:
        yy, xx = np.mgrid[:n, :n]
        src = Sersic2D(amplitude=1, r_eff=r_e_arcsec / pix, n=1, x_0=n // 2, y_0=n // 2)(xx, yy)
        src /= src.sum()
    else:
        src = None
    nat, mat = {}, {}
    for b, p in psf.items():
        q = p if src is None else fftconvolve(src, p, mode="same")
        nat[b] = (q / q.sum()).astype(np.float32)
        qm = fftconvolve(q, kern[b], mode="same")
        mat[b] = (qm / qm.sum()).astype(np.float32)
    return nat, mat


def detect(img, meth=None, thresh=None, segmentation_map=False):
    """SEP with the release DETECTION_PARAMS at threshold(meth) (or thresh); the pre-smoothed images (max-matched,
    NIRCam opt stack from PSF-matched bands) without a filter."""
    t = threshold(meth) if thresh is None else thresh
    kw = dict(filter_kernel=None) if meth in PRESMOOTHED else dict(filter_kernel=KERNEL, filter_type="matched")
    return sep.extract(np.ascontiguousarray(img, np.float32), err=None, segmentation_map=segmentation_map,
                       **kw, **dict(DET, thresh=t))


def band_photometry(scis_m, rmss_m, x, y, sky, rng, r=4.0, n_sky=5000):
    """Columns f_<band>, e_<band> at (x, y) on the PSF-matched bands: the flux in a circle of radius r px; its error
    the robust scatter of sum(sci / rms) in n_sky random empty-sky circles (pixel correlations included) times the
    local rms. NaN where the circle is not fully covered."""
    cols = {}
    iy = np.clip(np.round(y).astype(int), 0, sky.shape[0] - 1)
    ix = np.clip(np.round(x).astype(int), 0, sky.shape[1] - 1)
    for band, s, rm in zip(BANDS, scis_m, rmss_m):
        ok = np.isfinite(rm)
        if ok.mean() < 0.05:
            continue
        z = np.where(ok, s / np.where(ok, rm, 1.0), 0.0).astype(np.float64)
        cand = np.flatnonzero(sky & ok)
        pick = rng.choice(cand, size=min(n_sky, cand.size), replace=False)
        zs = sep.sum_circle(z, (pick % z.shape[1]).astype(float), (pick // z.shape[1]).astype(float), r)[0]
        sig = 1.4826 * float(np.median(np.abs(zs - np.median(zs))))
        f = sep.sum_circle(np.ascontiguousarray(s, np.float64), x, y, r)[0]
        cov = sep.sum_circle(ok.astype(np.float64), x, y, r)[0] / (np.pi * r ** 2)
        e = sig * rm[iy, ix]
        good = (cov > 0.99) & np.isfinite(e)
        cols["f_" + band] = np.where(good, f, np.nan)
        cols["e_" + band] = np.where(good, e, np.nan)
    return cols


def save_section(out_dir, full, neg_imgs, noise_imgs, scis_m, rmss_m, noise_m, templates):
    """v18 (MM_SAVE_SECTION): in out_dir/section/, every detection image, the max-matched segmentation map, and the
    catalogs of each image on the data, the negated data and the calibration noise at the equal-purity thresholds, with
    the columns to tell why a detection is there: band photometry on the bands it was found in (f_, e_; PSF-matched,
    8 px diameter), for the maximum images the template with the largest S_k at its peak (template), the nearest data
    detection of the same image (near_dist px, near_cpeak) and whether it lies in a data segment (in_data_segment), the
    distance to the coverage edge of the required bands (edge_dist px) and the local depth (depth_ratio: median over
    bands of the rms there over the band's median rms; > 1 shallower). templates: {image: (weights, names, k_eff,
    sigmas[, bands per tag, rms])} of the maximum images (default bands: the PSF-matched ones)."""
    from astropy.table import Table
    from scipy import ndimage
    from scipy.spatial import cKDTree
    d = out_dir / "section"
    d.mkdir(exist_ok=True)
    seg_mm = detect(full["max_matched"], "max_matched", segmentation_map=True)[1]
    seg_chi = detect(full["chi_mean"], "chi_mean", segmentation_map=True)[1]
    sky = ~ndimage.binary_dilation((seg_mm > 0) | (seg_chi > 0), iterations=6)
    fits.writeto(d / "segmap_max_matched.fits", seg_mm.astype(np.int32), overwrite=True)
    req = np.all([np.isfinite(rmss_m[BANDS.index(b)]) for b in REQUIRED], axis=0)
    edge = ndimage.distance_transform_edt(req)
    med = [float(np.median(r[np.isfinite(r)])) if np.isfinite(r).any() else np.nan for r in rmss_m]
    bands_m = {"data": scis_m, "negated": [-x for x in scis_m], "noise": noise_m}
    keep = ("x", "y", "cpeak", "peak", "flux", "npix", "a", "b", "theta", "flag")
    for k, img in full.items():
        fits.writeto(d / f"det_{k}.fits", np.asarray(img, np.float32), overwrite=True)
        o_data, seg_data = detect(img, k, segmentation_map=True)
        tree = cKDTree(np.c_[o_data["x"], o_data["y"]])
        for tag, im in (("data", img), ("negated", neg_imgs[k]), ("noise", noise_imgs[k])):
            o = o_data if tag == "data" else detect(im, k)
            t = Table({c: np.asarray(o[c]) for c in keep})
            t.meta["THRESH"] = float(threshold(k))
            x, y = np.asarray(o["x"], float), np.asarray(o["y"], float)
            iy = np.clip(np.round(y).astype(int), 0, img.shape[0] - 1)
            ix = np.clip(np.round(x).astype(int), 0, img.shape[1] - 1)
            if len(t) and len(o_data):
                dist, j = tree.query(np.c_[x, y], k=2 if tag == "data" else 1)
                if tag == "data":
                    dist, j = dist[:, 1], j[:, 1]                    # the nearest other detection
                ok = np.isfinite(dist)
                t["near_dist"] = np.where(ok, dist, np.nan)
                t["near_cpeak"] = np.where(ok, np.asarray(o_data["cpeak"], float)[np.minimum(j, len(o_data) - 1)], np.nan)
            elif len(t):                                         # no data detections (a mock at the data thresholds)
                t["near_dist"] = np.full(len(t), np.nan)
                t["near_cpeak"] = np.full(len(t), np.nan)
            t["in_data_segment"] = seg_data[iy, ix] > 0
            t["edge_dist"] = edge[iy, ix]
            t["depth_ratio"] = np.nanmedian([r[iy, ix] / m for r, m in zip(rmss_m, med) if np.isfinite(m)], axis=0)
            if k in templates:
                w, nm, keff, sig, *alt = templates[k]                # alt (v19): its own bands per tag and rms
                bands_k, rms_k = alt if alt else (bands_m, rmss_m)
                kmax = max_matched_arrays(bands_k[tag], rms_k, w, KERNEL, DET["thresh"], keff, sig, MM["sigma_ref"])[1]
                t["template"] = np.array([nm[i] if i >= 0 else "" for i in kmax[iy, ix]])
            for c, v in band_photometry(bands_m[tag], rmss_m, x, y, sky, np.random.default_rng(7)).items():
                t[c] = v
            t.write(d / f"cat_{k}_{tag}.fits", overwrite=True)
        log.info("section products of %s written", k)


def calibrate(img, meth, target, n_iter=16):
    """Threshold with `target` detections in img (bisection between 0.1 and 20 times the release threshold)."""
    lo, hi = 0.1 * threshold(meth), 20.0 * threshold(meth)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if len(detect(img, meth, mid)) > target:
            lo = mid
        else:
            hi = mid
    return hi


def record(row, meth, o, dd):
    """Per-injection record of one detection image: distance (px) to the nearest detection in the window, its cpeak
    (the peak SEP thresholds) and the number of detections in the window."""
    j = int(np.argmin(dd))
    row[f"{meth}_dist"] = float(dd[j])
    row[f"{meth}_cpeak"] = float(o["cpeak"][j]) if len(o) else float("nan")
    row[f"{meth}_n"] = len(o)


def single_snr(peak, k_eff: float):
    """Single-template significance of a max-matched peak: the inverse of the maximum over k_eff templates."""
    return ndtri(np.exp(log_ndtr(np.asarray(peak, float)) / k_eff))


def faint_false_fraction(img, neg, meth, t: float, k_eff: float = 1.0) -> float:
    """Negated over data detections at threshold t with single-template significance between t' and 2 t' (t' that of t)."""
    ts = float(single_snr(t, k_eff))
    n = [int(np.sum((s >= ts) & (s < 2 * ts))) for s in (single_snr(detect(x, meth, t)["cpeak"], k_eff) for x in (img, neg))]
    return n[1] / max(n[0], 1)


def to_image(s, k_eff: float = 1.0):
    """The inverse of single_snr: the image value (G) of single-template significance s."""
    return float(ndtri(np.exp(log_ndtr(float(s)) * k_eff)))


def pastro_thresholds(img, neg, meth, k_eff: float, n_ref: int | None = None) -> dict:
    """v22: one scan at 0.7 x the release threshold of the data and the negated data; the threshold (image units) at
    which p_astro of the faintest entries reaches PASTRO (dynamic slice of PASTRO_NMIN negated detections), the negated
    count there, and with n_ref the threshold of n_ref negated detections and p_astro there."""
    from onecat.purity import pastro_at, threshold_for_count, threshold_for_pastro
    scan = 0.7 * threshold(meth)
    sd, sn = (single_snr(detect(x, meth, scan)["cpeak"], k_eff) for x in (img, neg))
    t0 = float(single_snr(scan, k_eff)) * 10 ** (0.2 * PASTRO_WIDTH)
    tp = threshold_for_pastro(sd, sn, PASTRO, t0, PASTRO_NMIN, PASTRO_WIDTH)
    out = {"pastro": to_image(tp, k_eff), "negated_at_pastro": int((sn >= tp).sum())}
    if n_ref is not None:
        tn = max(threshold_for_count(sn, n_ref, t0), t0)
        out.update(equal_false=to_image(tn, k_eff), pastro_at_equal_false=round(pastro_at(sd, sn, tn, PASTRO_NMIN, PASTRO_WIDTH)[0], 4))
    return out


def calibrate_false_fraction(img, neg, meth, target: float, k_eff: float, lo: float, hi: float, n_iter: int = 16) -> float:
    """Lowest threshold with faint_false_fraction at most target (bisection between lo and hi)."""
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if faint_false_fraction(img, neg, meth, mid, k_eff) > target:
            lo = mid
        else:
            hi = mid
    return hi


def chi_mean(scis, rmss, positive=False):
    """The release chi-mean (aperpy scaled_chi_mean): each band's unsmoothed S/N squared, summed, sqrt, standardized
    with the noise moments for the number of covered bands; SEP smooths afterwards. positive: each band's S/N clipped
    at 0 before squaring (aperpy main ff13c26, positive_only=True; binomial chi moments)."""
    chi2 = np.zeros(scis[0].shape, np.float32)
    n = np.zeros(scis[0].shape, np.int16)
    for s, r in zip(scis, rmss):
        ok = np.isfinite(r)
        z = np.where(ok, s / np.where(ok, r, 1), 0)
        if positive:
            z = np.maximum(z, 0)
        chi2 += (z * z).astype(np.float32)
        n += ok
    mu, sd = np.zeros_like(chi2), np.ones_like(chi2)
    for k in np.unique(n[n > 0]):
        if positive:
            m1, m2 = chi_moments(int(k), True)
            mu[n == k], sd[n == k] = m1, np.sqrt(m2 - m1 ** 2)
        else:
            m1 = chidist.stats(df=int(k), moments="m")
            mu[n == k], sd[n == k] = m1, np.sqrt(k - m1 ** 2)
    out = np.where(n > 0, (np.sqrt(chi2) - mu) / sd, 0)
    return out.astype(np.float32)


def smoothed_snr(scis, rmss, sig):
    """Each band's S/N image smoothed with the release kernel and divided by sig (its smoothed noise, measured on the
    data); NaN without data."""
    from scipy.signal import fftconvolve
    out = []
    for s, r, sb in zip(scis, rmss, sig):
        ok = np.isfinite(r)
        z = fftconvolve(np.where(ok, s / np.where(ok, r, 1), 0), KERNEL, mode="same") / sb
        out.append(np.where(ok, z, np.nan).astype(np.float32))
    return out


def chi_moments(n: int, positive: bool) -> tuple[float, float]:
    """E[chi], E[chi^2] of chi = sqrt(sum of n squared N(0,1)); positive: of sum of max(z, 0)^2 (a binomial mixture)."""
    if not positive:
        return float(chidist.stats(df=n, moments="m")), float(n)
    from scipy.stats import binom
    w = binom.pmf(np.arange(n + 1), n, 0.5)
    return float(sum(w[j] * float(chidist.stats(df=j, moments="m")) for j in range(1, n + 1))), n / 2.0


def chi_mean_smoothed(snr, positive=False):
    """Chi-mean of the smoothed S/N images (smoothing before combining), rescaled per number of bands to zero mean and
    unit variance; positive: only S/N > 0 counts, so the image keeps the sign (negated sources give nothing)."""
    chi2 = np.zeros(snr[0].shape, np.float32)
    n = np.zeros(snr[0].shape, np.int16)
    for z in snr:
        ok = np.isfinite(z)
        v = np.where(ok, np.maximum(z, 0) if positive else z, 0)
        chi2 += (v * v).astype(np.float32)
        n += ok
    mu, sd = np.zeros_like(chi2), np.ones_like(chi2)
    for k in np.unique(n[n > 0]):
        m1, m2 = chi_moments(int(k), positive)
        mu[n == k], sd[n == k] = m1, np.sqrt(m2 - m1 ** 2)
    return np.where(n > 0, (np.sqrt(chi2) - mu) / sd, 0).astype(np.float32)


def m50_of(mags, comp):
    """Magnitude of 50% completeness on the faint side: logistic fit from the peak of the curve to fainter
    magnitudes, if the curve crosses 0.5 there; else None."""
    m, c = np.asarray(mags, float), np.asarray(comp, float)
    k = int(np.argmax(c))
    m, c = m[k:], c[k:]
    if c.max() < 0.5 or c.min() > 0.5:
        return {"m50": None, "width": None}
    j = int(np.flatnonzero(c >= 0.5)[-1])                         # last magnitude at or above 50%
    guess = float(np.interp(0.5, [c[j + 1], c[j]], [m[j + 1], m[j]])) if j + 1 < len(c) else float(m[j])
    try:
        p, _ = curve_fit(lambda mm, m50, w: 1 / (1 + np.exp((mm - m50) / w)), m, c, p0=[guess, 0.2], maxfev=20000)
        if not (m.min() - 0.3 < p[0] < m.max() + 0.3):
            raise RuntimeError
        return {"m50": round(float(p[0]), 3), "width": round(float(abs(p[1])), 3)}
    except (RuntimeError, ValueError):
        return {"m50": round(guess, 3), "width": None}


def linear_stack(scis, rmss, weights):
    """S/N image of a linear stack with band weights: sum w sci / rms^2 / sqrt(sum w^2 / rms^2); 0 without data."""
    num = np.zeros(scis[0].shape, np.float32)
    den = np.zeros(scis[0].shape, np.float32)
    for s, r, w in zip(scis, rmss, weights):
        if w == 0:
            continue
        ok = np.isfinite(r)
        iv = np.where(ok, 1 / np.where(ok, r, 1) ** 2, 0).astype(np.float32)
        num += w * s * iv
        den += w * w * iv
    return np.where(den > 0, num / np.sqrt(np.where(den > 0, den, 1)), 0).astype(np.float32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # 1. coverage and section
    if NATIVE_CMP and not WEIGHT_NOISE:
        raise ValueError("MM_NATIVE_CMP needs MM_WEIGHT_NOISE=1")
    if LANG and not NATIVE_CMP:
        raise ValueError("MM_LANG needs MM_NATIVE_CMP=1 (the native rms)")
    if REGIONS:                                                  # v19: fixed regions, side by side on one canvas
        NY, NX = max(r[3] for r in REGIONS), sum(r[2] for r in REGIONS) + GAP * (len(REGIONS) - 1)
        x0 = y0 = sl = None
        log.info("regions (x0, y0, w, h) %s on a %d x %d px canvas, %d px gaps", REGIONS, NY, NX, GAP)
    else:
        cov_file = CACHE / "coverage.npz"
        if cov_file.exists():
            cov = dict(np.load(cov_file))
        else:
            cov = {}
            for b in BANDS:
                w = fits.getdata(fname(b, "wht"))
                cov[b] = block_reduce((w > 0).astype(np.float32), BLOCK, np.mean)
                log.info("coverage %s: %.3f (%.0f s)", b, cov[b].mean(), time.time() - t0)
                del w
            np.savez(cov_file, **cov)
        nb = SIZE // BLOCK
        def window_mean(c):
            cs = np.pad(c, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
            return (cs[nb:, nb:] - cs[:-nb, nb:] - cs[nb:, :-nb] + cs[:-nb, :-nb]) / nb ** 2
        req = np.min([window_mean(cov[b]) for b in REQUIRED], axis=0)
        rest = np.mean([window_mean(cov[b]) for b in BANDS if b not in REQUIRED], axis=0)
        score = req + 0.01 * rest
        by, bx = np.unravel_index(np.argmax(score), score.shape)
        x0, y0 = int(bx * BLOCK), int(by * BLOCK)
        log.info("section x0 %d y0 %d (%d px): min coverage of required bands %.3f", x0, y0, SIZE, req[by, bx])
        NY = NX = SIZE
        sl = (slice(y0, y0 + SIZE), slice(x0, x0 + SIZE))
    # 2. cut and noise
    def cut(a):
        """The section of a mosaic: the square slice, or the regions side by side (zeros in the gaps)."""
        if not REGIONS:
            return np.asarray(a[sl], np.float32)
        out, xo = np.zeros((NY, NX), np.float32), 0
        for rx, ry, rw, rh in REGIONS:
            out[:rh, xo:xo + rw] = a[ry:ry + rh, rx:rx + rw]
            xo += rw + GAP
        return out
    scis, rmss, rms0, whts, factors = [], [], [], [], {}
    cache = CACHE / "section"
    cache.mkdir(exist_ok=True)
    # the cached cuts are reused unless a band's mosaics changed (section.json: the region and, per band, path, size
    # and modification time of the two mosaics the cut was made from). A cache from before the manifest is trusted if
    # its arrays have the section's shape. A cache of another region is an error. Cutting costs about 64 s per band (the .fits.gz mosaics are
    # decompressed whole), whatever the section size.
    man_file = cache / "section.json"
    man = json.loads(man_file.read_text()) if man_file.exists() else {"region": None, "bands": {}}
    region = {"regions": [list(r) for r in REGIONS] or None, "square": None if REGIONS else [x0, y0, SIZE],
              "gap": GAP if REGIONS else None}
    legacy, before = man["region"] is None, json.dumps(man, sort_keys=True)

    def source_stat(band):
        """Path, size and modification time of the band's science and weight mosaics (None if one is missing)."""
        out = {}
        for kind in ("sci_bkgsub", "wht"):
            f = fname(band, kind)
            if not f.exists():
                return None
            out[kind] = [str(f), f.stat().st_size, int(f.stat().st_mtime)]
        return out

    for b in BANDS:
        fs, fw = cache / f"{b}_sci.npy", cache / f"{b}_wht.npy"
        src, have = source_stat(b), fs.exists() and fw.exists()
        if have and (np.load(fs, mmap_mode="r").shape != (NY, NX) or (not legacy and man["region"] != region)):
            raise ValueError(f"{cache} holds the cuts of another region ({man['region']}); this run asks for {region}. "
                             "Give every region its own cache directory (MM_CACHE)")
        fresh = have and (legacy or src is None or man["bands"].get(b) == src)
        if fresh:
            s, w = np.load(fs), np.load(fw)
        else:
            if have:
                log.info("%s: cached cut is stale (its mosaic changed): cut again", b)
            s = cut(fits.getdata(fname(b, "sci_bkgsub")))
            w = cut(fits.getdata(fname(b, "wht")))
            np.save(fs, s); np.save(fw, w)
        if src is not None:
            man["bands"][b] = src
        s[~np.isfinite(s)] = 0
        if (w > 0).mean() > 0.05:
            th, fa = noise_region_factors(s, w, 3)
            r = rescaled_rms(w, th, fa).astype(np.float32)
            factors[b] = [round(float(x), 4) for x in fa]
        else:
            r = np.full(w.shape, np.inf, np.float32)
            factors[b] = None
        scis.append(s); rmss.append(r); whts.append(w)
        rms0.append(np.where(w > 0, 1 / np.sqrt(np.where(w > 0, w, 1)), np.inf).astype(np.float32))   # weight-map noise
        log.info("%s: coverage in section %.3f, noise factors %s (%.0f s)", b, (w > 0).mean(), factors[b], time.time() - t0)
    man["region"] = region
    if json.dumps(man, sort_keys=True) != before:                # atomic: jobs that share a cache start together
        tmp = cache / f"section.json.{os.getpid()}"
        tmp.write_text(json.dumps(man, indent=1))
        os.replace(tmp, man_file)
    if MOCK:
        scis = white_noise(np.random.default_rng(1234), rmss)
        log.info("MOCK: the data are white noise at the measured pixel rms (seed 1234)")
    names, W = template_bank(BANDS)
    bank_prior = None
    if BANK_FILE:
        bank = json.load(open(BANK_FILE))
        names, W = bank["names"], np.array(bank["weights"], float)
        bank_prior = bank.get("prior")                           # v23: prior weights of the templates
        log.info("max-matched bank from %s: %d templates", BANK_FILE, len(names))
    psf = {b: fits.getdata(BASE / "psfs" / f"{b}_psf_norm.fits").astype(np.float32) for b in BANDS}
    psf = {b: p / p.sum() for b, p in psf.items()}
    kern = matching_kernels(psf)
    from scipy.signal import fftconvolve
    prof, prof_m = source_profiles(psf, kern)                          # injected source, native and PSF-matched
    log.info("injected sources: %s", f"exponential, r_e = {RE_ARCSEC}\"" if RE_ARCSEC > 0 else "point sources")
    fwhm_m = gaussian_fwhm(psf[MATCH_BAND])
    scis_m, rmss_m = psf_match(scis, whts, kern, base=rmss if MOCK else None)   # mock: its noise is white at rmss
    log.info("bands PSF-matched to %s (PSF FWHM %.2f px); every template and the NIRCam opt stack from them, smoothed "
             "with the release Gaussian (FWHM 3.5 px)", MATCH_BAND, fwhm_m)
    w_opt = np.array([1.0 if (b not in ACS and BAND_EDGES[b][0] >= 1.0) else 0.0 for b in BANDS])   # z7: every band redward of F090W
    w_lw = [1.0 if b in ("f277w", "f356w", "f444w") else 0.0 for b in BANDS]
    def images(sc, rr, r0, scm, rrm, bits=None, rn=None):
        """The four detection images of bands sc (rescaled rms rr; weight-map rms r0 for the release LW stack) and of
        the PSF-matched bands scm (rms rrm). bits: a dict that receives the max-matched flag segmentation map. rn: the
        native max-matched rms (v19, once MN is set)."""
        g, _, meta = max_matched_arrays(scm, rrm, W, KERNEL, DET["thresh"], MM["k_eff"], MM["sigmas"], MM["sigma_ref"])
        if bits is not None:
            bits["map"] = meta["bits"]
        out = {"chi_mean": chi_mean(sc, rr), "max_matched": g,
               "nircam_opt": smoothed_template(scm, rrm, w_opt, KERNEL, MM["sigma_opt"]), "lw_stack": linear_stack(sc, r0, w_lw)}
        if CHI_SMOOTH:
            snr = smoothed_snr(sc, rr, CHISIG)
            out.update(chi_smooth=chi_mean_smoothed(snr), chi_pos=chi_mean_smoothed(snr, positive=True))
        if CHI_POS_REL:
            out["chi_pos_release"] = chi_mean(sc, rr, positive=True)
        if UNION:
            out["union"] = max_matched_arrays(scm, rrm, UN["W"], KERNEL, DET["thresh"], UN["k_eff"], UN["sigmas"], MM["sigma_ref"])[0]
        if NATIVE_CMP and "k_eff" in MN:                            # v19: native against PSF-matched
            out["max_matched_native"] = max_matched_arrays(sc, rn, W, KERNEL, DET["thresh"], MN["k_eff"], MN["sigmas"], MM["sigma_ref"])[0]
            out["chi_pos_matched"] = chi_mean_smoothed(smoothed_snr(scm, rrm, CHISIG_M), positive=True)
        if LANG and LG and rn is not None:                       # v22: exact-filter detection maps, native bands
            from lang_methods import images as lang_images
            out.update(lang_images(sc, rn, LG))
        return out
    # 3. detection images and counts
    # threshold in units of the smoothed noise: the release value, 1.2 over the smoothed noise of a native band (release
    # kernel); PSF matching correlates the noise, so 1.2 / sigma of a PSF-matched stack would be a much lower threshold
    cov = [i for i, r in enumerate(rmss) if np.isfinite(r).mean() > 0.5]
    MM["sigma_ref"] = float(np.median(template_noise([scis[i] for i in cov], [rmss[i] for i in cov], np.eye(len(cov)), KERNEL)))
    KN = float(np.sqrt((KERNEL.astype(float) ** 2).sum()))
    def weight_noise_setup():
        """sigma_k = ||K||, K_eff from the template correlations at the depths of rmss_m (max-matched and union)."""
        from onecat.significance import effective_templates_weights
        iv = np.array([np.where(np.isfinite(r), 1 / np.where(np.isfinite(r), r, 1) ** 2, 0)[::16, ::16].ravel() for r in rmss_m]).T
        iv = iv[iv.sum(1) > 0]
        iv = iv[np.random.default_rng(0).choice(len(iv), size=min(len(iv), 4000), replace=False)]
        keff_w = effective_templates_weights(W, iv)
        MM.update(max_matched_arrays(scis_m, rmss_m, W, KERNEL, DET["thresh"], k_eff=keff_w, sigmas=np.full(len(W), KN),
                                     sigma_ref=MM["sigma_ref"])[2])
        MM["sigma_opt"] = KN
        if UNION:
            UN.update(k_eff=effective_templates_weights(UN["W"], iv), sigmas=np.full(len(UN["W"]), KN))
        log.info("weight-map noise: c_b %s, g_b %s, sigma_k = ||K|| = %.4f, K_eff %.2f", CB, GB, KN, keff_w)
    if UNION:
        UN["W"] = np.eye(len(BANDS))[cov]
    if WEIGHT_NOISE:
        weight_noise_setup()
    else:
        MM.update(max_matched_arrays(scis_m, rmss_m, W, KERNEL, DET["thresh"], sigma_ref=MM["sigma_ref"])[2])
        MM["sigma_opt"] = float(template_noise(scis_m, rmss_m, w_opt[None, :], KERNEL)[0])     # NIRCam opt stack (PSF-matched z7)
    MM["thresh_opt"] = DET["thresh"] / MM["sigma_ref"]          # the same threshold, in sigma of its smoothed noise
    k_eff = MM["k_eff"]
    log.info("max-matched: K_eff %.2f, SEP threshold %.3f, single-template threshold %.3f, sigma_k %.3f-%.3f",
             k_eff, MM["thresh_detect"], MM["thresh_flag"], MM["sigmas"].min(), MM["sigmas"].max())
    if UNION:                                                    # one template per band with data: the single-band union
        if not WEIGHT_NOISE:                                     # weight-map noise: set in weight_noise_setup
            meta = max_matched_arrays(scis_m, rmss_m, UN["W"], KERNEL, DET["thresh"], sigma_ref=MM["sigma_ref"])[2]
            UN.update(k_eff=meta["k_eff"], sigmas=meta["sigmas"])
        log.info("union of single bands: %d bands, K_eff %.2f", len(cov), UN["k_eff"])
    if CHI_SMOOTH:                                               # smoothed S/N noise per band (robust, on the data)
        from scipy.signal import fftconvolve
        for s, r in zip(scis, rmss):
            ok = np.isfinite(r)
            z = fftconvolve(np.where(ok, s / np.where(ok, r, 1), 0), KERNEL, mode="same")[::3, ::3][ok[::3, ::3]]
            CHISIG.append(float(1.4826 * np.median(np.abs(z - np.median(z)))) if z.size > 1000 else 1.0)
        log.info("chi-means smoothed before combining: smoothed S/N noise per band %s", [round(x, 3) for x in CHISIG])
    full = images(scis, rmss, rms0, scis_m, rmss_m)
    rng = np.random.default_rng(42)
    # false detections on the real noise: the negated bands (sources become negative; correlated noise and artifacts
    # stay). The chi-mean is sign-blind (its image does not change), so it has no such test.
    neg_imgs = images([-x for x in scis], rmss, rms0, [-x for x in scis_m], rmss_m)
    # white noise at the measured pixel noise (PSF-matched as the data): idealized, for relative comparison (its draws
    # also keep the injection positions of v01-v08)
    kernels = [None] * len(BANDS)
    if COLORED or NOISE_ACF:                                     # the data's pixel correlations, measured on empty sky
        from scipy import ndimage
        _, segd = detect(full["max_matched"], "max_matched", segmentation_map=True)
        sky = ~ndimage.binary_dilation(segd > 0, iterations=5)
        kernels = []
        for i, (sc, r) in enumerate(zip(scis, rmss)):
            ok = np.isfinite(r) & sky
            if ok.mean() < 0.05:
                kernels.append(None)
                continue
            z = np.where(np.isfinite(r), sc / np.where(np.isfinite(r), r, 1), 0)
            k, rx, ry = noise_kernel(z, ok)
            kernels.append(k)
            log.info("%s: noise autocorrelation at 1 px: %.3f (x), %.3f (y)", BANDS[i], rx, ry)
    if COLORED:
        noise = colored_noise(rng, rmss, kernels)
        log.info("calibration noise: colored with the measured pixel correlations of each band")
    else:
        noise = white_noise(rng, rmss)
    noise_m, _ = psf_match(noise, whts, kern)
    from scipy.signal import fftconvolve
    if NOISE_ACF:
        # v21: rms x corr. rms_m = c_b kappa_b rms_b: rms_b the pixel rms (weight map times the empty-sky noise factors)
        # and kappa_b = ||K * k_b * n_b|| / ||K * k_b||, n_b the coloring kernel of the measured pixel autocorrelation
        # (within MM_ACF_R px). Closed form, no simulated noise; GB holds kappa_b.
        for i, b in enumerate(BANDS):
            if kernels[i] is None or b not in CB:
                continue
            GB[b] = round(acf_noise_factor(fftconvolve(KERNEL.astype(float), kern[b].astype(float)), kernels[i]), 4)
            rmss_m[i] = np.where(whts[i] > 0, CB[b] * GB[b] * rmss[i], np.inf).astype(np.float32)
        weight_noise_setup()
    elif NOISE_CORR:
        # v18: c_b holds for white pixels only. With correlated pixels PSF matching lowers the noise less, by band. g_b:
        # the robust sigma of K * (noise_m / rms_m) on the calibration noise (no sources) over ||K||; rms_m *= g_b
        for i, (nm, rm) in enumerate(zip(noise_m, rmss_m)):
            ok = np.isfinite(rm) & (nm != 0)
            if ok.mean() < 0.05:
                continue
            z = fftconvolve(np.where(ok, nm / np.where(ok, rm, 1), 0), KERNEL, mode="same")[::3, ::3][ok[::3, ::3]]
            GB[BANDS[i]] = round(float(1.4826 * np.median(np.abs(z - np.median(z)))) / KN, 4)
            rmss_m[i] = (rm * GB[BANDS[i]]).astype(np.float32)
        weight_noise_setup()
    if NATIVE_CMP:
        # v19: native max-matched. rms_n,b = g_n,b / sqrt(wht_b), g_n,b the robust sigma of K * (noise_b * sqrt(wht_b))
        # over ||K|| on the calibration noise (no PSF matching, so no c_b); K_eff from the template correlations.
        # v20: without MM_NOISE_CORR (the v16 model, white pixels) g_n,b = 1
        from onecat.significance import effective_templates_weights
        MN["g"] = {}
        for i, (nz, r0) in enumerate(zip(noise, rms0)):
            ok = np.isfinite(r0) & (nz != 0)
            if ok.mean() < 0.05:
                continue
            if NOISE_ACF:                                        # v21: closed form, on the pixel rms
                MN["g"][BANDS[i]] = round(acf_noise_factor(KERNEL, kernels[i]), 4) if kernels[i] is not None else 1.0
                continue
            if not NOISE_CORR:
                MN["g"][BANDS[i]] = 1.0
                continue
            z = fftconvolve(np.where(ok, nz / np.where(ok, r0, 1), 0), KERNEL, mode="same")[::3, ::3][ok[::3, ::3]]
            MN["g"][BANDS[i]] = round(float(1.4826 * np.median(np.abs(z - np.median(z)))) / KN, 4)
        MN["rms"] = [(r0 * MN["g"].get(b, 1.0)).astype(np.float32) for b, r0 in zip(BANDS, rmss if NOISE_ACF else rms0)]
        iv = np.array([np.where(np.isfinite(r), 1 / np.where(np.isfinite(r), r, 1) ** 2, 0)[::16, ::16].ravel() for r in MN["rms"]]).T
        iv = iv[iv.sum(1) > 0]
        iv = iv[np.random.default_rng(0).choice(len(iv), size=min(len(iv), 4000), replace=False)]
        MN.update(k_eff=float(effective_templates_weights(W, iv)), sigmas=np.full(len(W), KN))
        for s_, r_ in zip(scis_m, rmss_m):                         # positive chi-mean on the PSF-matched bands
            ok = np.isfinite(r_)
            z = fftconvolve(np.where(ok, s_ / np.where(ok, r_, 1), 0), KERNEL, mode="same")[::3, ::3][ok[::3, ::3]]
            CHISIG_M.append(float(1.4826 * np.median(np.abs(z - np.median(z)))) if z.size > 1000 else 1.0)
        log.info("native max-matched: g_n %s, K_eff %.2f; PSF-matched smoothed S/N noise per band %s", MN["g"],
                 MN["k_eff"], [round(x, 3) for x in CHISIG_M])
        if LANG:                                                  # v22: kernels, priors, band correlations, nulls
            from lang_methods import setup as lang_setup
            LG.update(lang_setup(scis, MN["rms"], np.asarray(W, float), list(names), BANDS, prof,
                                 sky if (COLORED or NOISE_ACF) else None, prior=bank_prior))
    if NOISE_CORR or NATIVE_CMP:
        full = images(scis, rmss, rms0, scis_m, rmss_m, rn=MN.get("rms"))
        neg_imgs = images([-x for x in scis], rmss, rms0, [-x for x in scis_m], rmss_m, rn=MN.get("rms"))
    noise_imgs = images(noise, rmss, rms0, noise_m, rmss_m, rn=MN.get("rms"))
    if not (NATIVE_CMP and SAVE_SECTION):
        del noise
    if not (ORACLE or SAVE_SECTION):
        del noise_m
    def count_all(tag):
        c = {f"{k}_data": len(detect(v, k)) for k, v in full.items()}
        c.update({f"{k}_negated": (len(detect(v, k)) if k not in ("chi_mean", "chi_smooth") else None) for k, v in neg_imgs.items()})
        c.update({f"{k}_white_noise": len(detect(v, k)) for k, v in noise_imgs.items()})
        log.info("detections at the %s thresholds: %s", tag, c)
        return c
    counts_release = count_all("release")
    # 4. injections
    h = WIN // 2
    seds, norm_band, mags = sed_library(BANDS)
    ib = {b: i for i, b in enumerate(BANDS)}
    good = np.all([np.isfinite(rmss[ib[b]]) for b in REQUIRED], axis=0)
    if REGIONS:                                                  # v19: the whole window inside data
        from scipy import ndimage
        good = ndimage.distance_transform_edt(good) > h + 4
    positions, tries = [], 0
    if POSITIONS_FROM:                                           # the same sources as an earlier run
        positions = [tuple(int(v) for v in yx) for yx in np.load(POSITIONS_FROM)][:NPOS]
        log.info("positions from %s: %d", POSITIONS_FROM, len(positions))
    while len(positions) < NPOS and tries < 50 * NPOS:
        tries += 1
        y, x = int(rng.integers(h + 60, NY - h - 60)), int(rng.integers(h + 60, NX - h - 60))
        if not good[y, x]:
            continue
        wsl = (slice(y - h, y + h), slice(x - h, x + h))
        near = lambda o: np.any(np.hypot(o["x"] - h, o["y"] - h) < 4.0) if len(o) else False
        if any(near(detect(full[k][wsl], k)) for k in ORIG):
            continue
        positions.append((y, x))
    log.info("%d empty positions (%d tries)", len(positions), tries)
    np.save(OUT / "positions.npy", np.array(positions, np.int32))   # (y, x) in the section, for other codes on the same sources
    release = {k: threshold(k) for k in full}
    n_false = None
    keff_of = {"max_matched": k_eff, "max_matched_native": MN.get("k_eff", 1.0), "union": UN.get("k_eff", 1.0)}
    if CAL_FROM:                                                # v22 mock: the thresholds of the data run
        prev = json.loads(Path(CAL_FROM).read_text())["thresholds"]
        CAL.update({k: v for k, v in prev["equal_purity"].items() if k in full})
        for key in THR:
            THR[key].update(prev.get(key) or {})
        log.info("thresholds from %s", CAL_FROM)
    elif CAL_ON == "pastro":
        # v22: the reference image at p_astro = PASTRO sets the common false count n_ref; every image with a negated
        # test runs at the lower of its own PASTRO threshold and its n_ref threshold, so that both comparisons (equal
        # p_astro, equal false count) follow from the injection records; the sign-blind chi-means keep FA_TARGET
        # white-noise detections
        ref = pastro_thresholds(full[PASTRO_REF], neg_imgs[PASTRO_REF], PASTRO_REF, keff_of.get(PASTRO_REF, 1.0))
        n_false = ref["negated_at_pastro"]
        for k in full:
            if k in SIGN_BLIND:
                CAL[k] = calibrate(noise_imgs[k], k, FA_TARGET)
                continue
            r = pastro_thresholds(full[k], neg_imgs[k], k, keff_of.get(k, 1.0), n_false)
            for key in THR:
                THR[key][k] = r[key]
            CAL[k] = min(r["pastro"], r["equal_false"])
            log.info("%s: p_astro %.2f at %.3f (%d negated); %d negated at %.3f (p_astro %.3f)", k, PASTRO, r["pastro"],
                     r["negated_at_pastro"], n_false, r["equal_false"], r["pastro_at_equal_false"])
    elif CAL_ON == "negated_frac":
        # v22: relative purity for every image with a negated-data test: FALSE_FRAC negated over data detections in its
        # faintest factor of two; the sign-blind chi-means keep FA_TARGET white-noise detections
        for k in full:
            if k in SIGN_BLIND:
                CAL[k] = calibrate(noise_imgs[k], k, FA_TARGET)
                continue
            r = threshold(k)
            CAL[k] = calibrate_false_fraction(full[k], neg_imgs[k], k, FALSE_FRAC, keff_of.get(k, 1.0), 0.3 * r, 3.0 * r)
            log.info("%s: %.3f at a faint false fraction of %.2f", k, CAL[k], FALSE_FRAC)
    elif CAL_ON == "negated":
        # equal purity on the real noise: max-matched at FALSE_FRAC negated over data detections in its faintest factor of
        # two, the NIRCam opt and LW stacks at the same number of negated detections; the sign-blind chi-mean keeps the
        # release threshold (its false detections cannot be counted)
        t_mm = calibrate_false_fraction(full["max_matched"], neg_imgs["max_matched"], "max_matched", FALSE_FRAC, k_eff, 1.0, 10.0)
        n_false = len(detect(neg_imgs["max_matched"], "max_matched", t_mm))
        CAL.update(max_matched=t_mm, **{k: calibrate(neg_imgs[k], k, n_false)
                                        for k in ("nircam_opt", "lw_stack", *(LANG_METHODS if LANG else ())) if k in neg_imgs})
        log.info("negated calibration: max-matched at %.2f faint false fraction, %d negated detections per section",
                 FALSE_FRAC, n_false)
    else:
        # equal purity: every detection image at the threshold that gives FA_TARGET detections in its white-noise image
        CAL.update({k: calibrate(v, k, FA_TARGET) for k, v in noise_imgs.items()})
    MM["thresh_detect"], MM["thresh_opt"] = CAL["max_matched"], CAL["nircam_opt"]
    MM["sigma_ref"] = DET["thresh"] / CAL["max_matched"]          # so that max_matched_arrays gives thresh_detect = CAL
    MM["thresh_flag"] = float(ndtri(np.exp(log_ndtr(CAL["max_matched"]) / k_eff)))
    log.info("equal-purity thresholds (%s): %s (release %s)", f"from {CAL_FROM}" if CAL_FROM else CAL_ON,
             {k: round(v, 3) for k, v in CAL.items()}, {k: round(v, 3) for k, v in release.items()})
    counts = count_all("equal-purity")
    faint = {k: round(faint_false_fraction(full[k], neg_imgs[k], k, CAL[k], keff_of.get(k, 1.0)), 4)
             for k in full if k not in SIGN_BLIND}
    log.info("faint false fractions (negated over data, faintest factor of two): %s", faint)
    if SAVE_SECTION:
        tpl = {"max_matched": (W, names, MM["k_eff"], MM["sigmas"])}
        if UNION:
            tpl["union"] = (UN["W"], [BANDS[i] for i in cov], UN["k_eff"], UN["sigmas"])
        if NATIVE_CMP:
            tpl["max_matched_native"] = (W, names, MN["k_eff"], MN["sigmas"],
                                         {"data": scis, "negated": [-x for x in scis], "noise": noise}, MN["rms"])
        save_section(OUT, full, neg_imgs, noise_imgs, scis_m, rmss_m, noise_m, tpl)
        if NATIVE_CMP:
            del noise
    del neg_imgs, noise_imgs
    res = {}
    for name, sedlist in seds.items():
        if ONLY and name not in ONLY:
            continue
        comp = {k: [] for k in full}
        sel_t = SELECTION_TEMPLATE.get(name)
        ix = names.index(sel_t) if sel_t in names else None
        if ORACLE:                                              # the stack built for each SED: weights, noise, threshold
            comp["oracle"] = []
            orw = [np.array([sd.get(b, 0.0) for b in BANDS], float) for sd in sedlist]
            orsig = [MM["sigma_opt"] if WEIGHT_NOISE else float(template_noise(scis_m, rmss_m, w[None, :], KERNEL)[0]) for w in orw]
            if CAL_FROM:                                        # v22 mock: the data run's oracle thresholds
                orthr = json.loads(Path(CAL_FROM).read_text())["results"][name]["oracle_thresholds"]
            elif CAL_ON == "pastro":                            # v22: as the other images (n_ref of the reference)
                orp = [pastro_thresholds(smoothed_template(scis_m, rmss_m, w, KERNEL, sg),
                                         smoothed_template([-x for x in scis_m], rmss_m, w, KERNEL, sg),
                                         "nircam_opt", 1.0, n_false) for w, sg in zip(orw, orsig)]
                orthr = [min(o["pastro"], o["equal_false"]) for o in orp]
                THR["oracle"] = {name: orp}
            elif CAL_ON == "negated_frac":                      # v22: relative purity on the data and negated data
                orthr = [calibrate_false_fraction(smoothed_template(scis_m, rmss_m, w, KERNEL, sg),
                                                  smoothed_template([-x for x in scis_m], rmss_m, w, KERNEL, sg),
                                                  "nircam_opt", FALSE_FRAC, 1.0, 1.0, 12.0) for w, sg in zip(orw, orsig)]
            else:
                orthr = [calibrate(smoothed_template(noise_m, rmss_m, w, KERNEL, sg), "nircam_opt", FA_TARGET) for w, sg in zip(orw, orsig)]
            log.info("%s: oracle stacks for %d SEDs, equal-purity thresholds %s", name, len(orw), [round(t, 3) for t in orthr])
        sel = {"full_pipeline": [], "single_template": [], "disagree": []}
        offsets = []                                               # catalog position - injected position (px), detected
        rows = []                                                  # v18: one record per injection
        for m in mags[name]:
            f = 10 ** (-0.4 * (m - ZP))
            hit = {k: 0 for k in comp}
            nfull = nsingle = ndis = 0
            for ip, (y, x) in enumerate(positions):
                sed = sedlist[ip % len(sedlist)]
                row = {"sed_class": name, "sed_index": ip % len(sedlist), "mag": float(m), "y": int(y), "x": int(x)}
                rows.append(row)
                wsl = (slice(y - h, y + h), slice(x - h, x + h))
                ws = [s[wsl].copy() for s in scis]
                wr = [r[wsl] for r in rmss]
                w0 = [r[wsl] for r in rms0]
                wm = [s[wsl].copy() for s in scis_m]
                wrm = [r[wsl] for r in rmss_m]
                for b, a in sed.items():
                    if a > 0:
                        p = prof[b]; c = p.shape[0] // 2
                        ws[ib[b]][h - c:h + c + 1, h - c:h + c + 1] += f * a * p
                        wm[ib[b]][h - c:h + c + 1, h - c:h + c + 1] += f * a * prof_m[b]      # the same source, PSF-matched
                if ORACLE:
                    i_ = ip % len(sedlist)
                    o = detect(smoothed_template(wm, wrm, orw[i_], KERNEL, orsig[i_]), "nircam_opt", thresh=orthr[i_])
                    dd = np.hypot(o["x"] - h, o["y"] - h) if len(o) else np.array([np.inf])
                    if dd.min() < 2.5:
                        hit["oracle"] += 1
                    record(row, "oracle", o, dd)
                fb = {}
                wn = [r[wsl] for r in MN["rms"]] if "rms" in MN else None
                for meth, img in images(ws, wr, w0, wm, wrm, fb, rn=wn).items():
                    if meth == "max_matched":
                        o, segw = detect(img, meth, segmentation_map=True)
                    else:
                        o = detect(img, meth)
                    dd = np.hypot(o["x"] - h, o["y"] - h) if len(o) else np.array([np.inf])
                    if dd.min() < 2.5:
                        hit[meth] += 1
                    record(row, meth, o, dd)
                    if meth == "max_matched":
                        omm, dmm = o, dd
                if ix is None:                                     # no selection template for this class
                    continue
                gx = smoothed_template(wm, wrm, W[ix], KERNEL, MM["sigmas"][ix])     # the single-template image S_X
                single = bool(template_selection(gx, [h], [h], MM["thresh_flag"], DET["minarea"])[1][0])
                if dmm.min() < 2.5:
                    j = int(np.argmin(dmm))
                    offsets.append((float(m), float(omm["x"][j] - h), float(omm["y"][j] - h)))
                    infull = bool((((fb["map"][segw == j + 1] >> ix) & 1).sum()) >= DET["minarea"])   # as det_flag in the catalog
                else:
                    infull = False
                nfull += infull; nsingle += single; ndis += infull != single
                row.update(sel_full=infull, sel_single=single)
            for meth in comp:
                comp[meth].append(hit[meth] / len(positions))
            for k_, v_ in (("full_pipeline", nfull), ("single_template", nsingle), ("disagree", ndis)):
                sel[k_].append(v_ / len(positions))
            log.info("%s m = %.2f: %s; selection on %s: full %.2f, single %.2f, disagree %.3f", name, m,
                     {k: round(v[-1], 2) for k, v in comp.items()}, sel_t, sel["full_pipeline"][-1],
                     sel["single_template"][-1], sel["disagree"][-1])
        from astropy.table import Table
        Table(rows=rows).write(OUT / f"injections_{name}.fits", overwrite=True)
        fit = {}
        for meth, c in comp.items():
            fit[meth] = m50_of(mags[name], c)
        res[name] = {"normalization_band": norm_band[name], "n_seds": len(sedlist),
                     "oracle_thresholds": [round(float(t), 5) for t in orthr] if ORACLE else None,
                     "sed": {k: round(v, 4) for k, v in sedlist[0].items() if v > 0},
                     "mags": mags[name].tolist(), "completeness": comp, "logistic": fit,
                     "delta_m50_vs_chi_mean": {k: (round(fit[k]["m50"] - fit["chi_mean"]["m50"], 3)
                                                   if fit[k]["m50"] is not None and fit["chi_mean"]["m50"] is not None else None) for k in fit},
                     "selection": None if ix is None else {"template": sel_t, **sel,
                                   "logistic": {k_: m50_of(mags[name], sel[k_]) for k_ in ("full_pipeline", "single_template")},
                                   "max_abs_difference": round(float(np.max(np.abs(np.subtract(sel["full_pipeline"], sel["single_template"])))), 4),
                                   "offset_px_quantiles_50_90_99": [round(float(q), 3) for q in np.quantile(np.hypot(*np.array(offsets)[:, 1:].T), [0.5, 0.9, 0.99])] if offsets else None}}
        log.info("%s: m50 %s; minus chi-mean %s", name, {k: v["m50"] for k, v in fit.items()}, res[name]["delta_m50_vs_chi_mean"])
    out = {"noise_model": ("rms_acf" if NOISE_ACF else "weight_map_cb_gb" if NOISE_CORR else "weight_map_cb") if WEIGHT_NOISE else "measured", "c_b": CB, "g_b": GB or None,
           "calibration_noise": "colored" if COLORED else "white", "positions_from": POSITIONS_FROM or None,
           "section": {"x0": x0, "y0": y0, "size": SIZE, "regions": REGIONS or None, "gap": GAP if REGIONS else None,
                       "shape": [NY, NX], "bands": BANDS, "required": REQUIRED},
           "max_matched_native": {"k_eff": round(MN["k_eff"], 3), "g_n": MN["g"]} if "k_eff" in MN else None, "k_eff": round(k_eff, 3), "templates": names, "counts": counts,
           "injected_r_e_arcsec": RE_ARCSEC,
           "counts_release_thresholds": counts_release, "thresholds": {"equal_purity": {k: round(v, 4) for k, v in CAL.items()},
           "release": {k: round(v, 4) for k, v in release.items()}, "white_noise_false_detections_per_section": FA_TARGET,
           "calibration": CAL_ON, "calibrated_from": CAL_FROM or None, "negated_false_detections_per_section": n_false,
           "max_matched_faint_false_fraction_target": FALSE_FRAC if CAL_ON == "negated" else None,
           "faint_false_fraction_target": FALSE_FRAC if CAL_ON == "negated_frac" else None,
           "pastro_target": PASTRO if CAL_ON == "pastro" else None, "pastro_reference": PASTRO_REF if CAL_ON == "pastro" else None,
           "pastro_n_min": PASTRO_NMIN if CAL_ON == "pastro" else None,
           **({k: {m: (round(v, 4) if isinstance(v, float) else v) for m, v in d.items()} for k, d in THR.items() if k != "oracle"}
              if CAL_ON == "pastro" or CAL_FROM else {}), "oracle_pastro": THR.get("oracle"),
           "faint_false_fraction": faint},
           "max_matched": {"sigmas": [round(float(v), 5) for v in MM["sigmas"]], "thresh_detect": round(MM["thresh_detect"], 4),
                           "thresh_flag": round(MM["thresh_flag"], 4), "sigma_opt": round(MM["sigma_opt"], 5),
                           "thresh_opt": round(MM["thresh_opt"], 4), "sigma_ref": round(MM["sigma_ref"], 5), "match_band": MATCH_BAND, "fwhm_matched_px": round(fwhm_m, 3),
                           "smoothing": "every template and the NIRCam opt stack from the bands PSF-matched to F444W, each "
                                        "smoothed with the release Gaussian (FWHM 3.5 px) before the maximum"},
           "lang": __import__("lang_methods").summary(LG) if LG else None,
           "noise_factors": factors, "n_positions": len(positions), "detection_params": DET, "kernel_fwhm_pix": 3.5,
           "results": res, "seconds": round(time.time() - t0)}
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(res), figsize=(5 * len(res), 4), squeeze=False)
    axes = axes[0]
    for ax, (name, r) in zip(axes, res.items()):
        for meth, lab, col, ls in (("nircam_opt", "NIRCam opt stack (prop)", "#257de0", "-"), ("max_matched", "Max-matched EL (prop)", "#00b894", "-"),
                                   ("chi_mean", "Chi-mean (cur)", "#ec4647", "--"), ("lw_stack", "LW stack (cur)", "#f2a600", "--"),
                                   ("chi_smooth", "Chi-mean smoothed first", "#8e44ad", ":"), ("chi_pos", "Positive chi-mean, smoothed", "#7f8c8d", ":"),
                                   ("chi_pos_release", "Positive chi-mean (aperpy main)", "#e67e22", "--"),
                                   ("union", "Union of single bands", "#555555", "-."),
                                   ("max_matched_native", "Max-matched, native bands", "#00b894", "--"),
                                   ("chi_pos_matched", "Positive chi-mean, PSF-matched", "#7f8c8d", "-."), ("oracle", "Best possible (own-SED stack)", "#000000", "-"),
                                   ("lang_union", LANG_LABELS["lang_union"], "#d35400", "-"),
                                   ("lang_weighted", LANG_LABELS["lang_weighted"], "#d35400", "--"),
                                   ("lang_bayes", LANG_LABELS["lang_bayes"], "#c0392b", "-"),
                                   ("lang_union_prof", LANG_LABELS["lang_union_prof"], "#d35400", ":"),
                                   ("lang_union_corr", LANG_LABELS["lang_union_corr"], "#d35400", "-.")):
            if meth not in r["completeness"]:
                continue
            ax.plot(r["mags"], r["completeness"][meth], ls, color=col, lw=2.5,
                    label=f"{lab}: m50 " + (f"{r['logistic'][meth]['m50']:.2f}" if r['logistic'][meth]['m50'] is not None else "outside range"))
        ax.axhline(0.5, color="0.6", lw=0.8)
        ax.set_xlabel(f"{r['normalization_band'].upper()} (AB)")
        ax.set_ylabel("Completeness")
        ax.set_title(TITLES.get(name, name))
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "completeness.png", dpi=130)
    fig, axes = plt.subplots(1, len(res), figsize=(5 * len(res), 4), squeeze=False)
    for ax, (name, r) in zip(axes[0], res.items()):
        s_ = r["selection"]
        if s_ is None:
            ax.set_axis_off()
            continue
        ax.plot(r["mags"], r["completeness"]["max_matched"], "-", color="#00b894", lw=2.5, label="max-matched catalog")
        ax.plot(r["mags"], s_["full_pipeline"], "-", color="#257de0", lw=2.5, label=f"catalog + flag {s_['template']}")
        ax.plot(r["mags"], s_["single_template"], "--", color="#e03e45", lw=2, label=f"single template {s_['template']}")
        ax.axhline(0.5, color="0.6", lw=0.8)
        ax.set_xlabel(f"{r['normalization_band'].upper()} (AB)"); ax.set_ylabel("Completeness")
        ax.set_title(f"{TITLES.get(name, name)}: max difference {100 * s_['max_abs_difference']:.1f} pp", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "selection_check.png", dpi=130)
    log.info("done in %.0f s", time.time() - t0)


if __name__ == "__main__":
    main()
