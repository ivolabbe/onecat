# aperpy config of the onecat end-to-end example: a 512 x 512 px MINERVA-UDS cutout (ten bands) or its mock
# (../make_mock.py). Input directory: ONECAT_E2E_DATA (default ../data), with uds_<band>_{sci,wht}.fits and
# psfs/<band>_psf.fits; outputs: ONECAT_E2E_WORK (default ../work). aperpy: APERPY (default ~/code/aperpy-onecat,
# branch feat/onecat-detection). Every name below is read by an aperpy script; the comments say what differs from
# aperpy's config_example.py.
import glob
import os
from collections import OrderedDict

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.environ.get('ONECAT_E2E_DATA', os.path.join(HERE, '..', 'data'))) + '/'
WORK = os.path.abspath(os.environ.get('ONECAT_E2E_WORK', os.path.join(HERE, '..', 'work'))) + '/'
APERPY = os.environ.get('APERPY', os.path.expanduser('~/code/aperpy-onecat'))
OVERWRITE = False

### GENERAL
KERNELS = {'f444w': 'regularization'}
DETECTION_PARAMS = {'thresh': 1.2, 'minarea': 3, 'kernelfwhm': 3.5, 'deblend_nthresh': 64, 'deblend_cont': 1e-5,
                    'clean_param': 1.0, 'clean': False}     # MINERVA release; onecat sets its own threshold
PHOT_APER = [0.2, 0.32, 0.48, 0.7, 1.0, 1.4]               # ABC-Kron's apertures (it needs their point-source floors)
PHOT_AUTOPARAMS = 2.5, 1.0
PHOT_FLUXRADIUS = 0.5, 0.6
PHOT_KRONPARAM = 6.0
PHOT_USEMASK = True
FLAG_CLEANED = True
USE_CLEANED = True
PIXEL_SCALE = 0.04
APPLY_MWDUST = None                                         # no Milky Way dust correction (needs SFD maps and eazy)
USE_FFT_CONV = True
CONV_MISSING_FRAC = 0.05
PHOT_EMPTYAPER_DIAMS = np.linspace(0.16, 1.4, 12)          # fewer empty-aperture sizes than the release (30)
PHOT_EMPTYAPER_SEED = 1
GROW_SEGMAP = True
BLEND_SHRINK_FACTOR = 1.2
SCI_APER = 0.32
MAKE_SCIREADY_ALL = True

### DIRECTORIES
PROJECT, VERSION = 'MINERVA-UDS', 'e2e'
DIR_IMAGES = DATA                                           # read only: aperpy writes into WORK
DIR_PSFS = DATA + 'psfs/'
DIR_OUTPUT = WORK + 'output/'
DIR_KERNELS = WORK + 'kernels/'                             # matching kernels from the PSFs (run.py)
DIR_CATALOGS = WORK + 'catalogs/'
IS_COMPRESSED = False
USE_EXPTIME = False                                         # the cutout has no exposure-time maps
PATH_SW_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_SW_ETCv2.txt')
PATH_LW_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_LW_ETCv2.txt')
PATH_WFC_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_WFC3_ETCv2.txt')
PATH_ACS_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_ACS_ETCv2.txt')
PATH_UVIS_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_UVIS_ETCv2.txt')
PATH_NIRISS_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_NIRISS_ETCv2.txt')
SKYEXT = ''
BLOCK_WHT_REPLACE = WHT_REPLACE = ('sci', 'wht')
DIRWHT_REPLACE = (DIR_OUTPUT, DIR_IMAGES)
DIR_SFD = None                                              # no dust maps (APPLY_MWDUST = None)
ZSPEC = None                                                # no spectroscopic redshifts
ZCOL, ZRA, ZDEC, ZCONF = 'z', 'ra', 'dec', ('use', 1)
MAX_SEP = 0.3 * u.arcsec
TRANSLATE_FNAME = None

### MEDIAN FILTERING, BACKGROUNDS (not used: the mock has no background)
IS_CLUSTER = False
FILTER_SIZE, MED_CENTERS, MED_SIZE, BLOCK_SIZE = 5, SkyCoord(34.4 * u.deg, -5.2 * u.deg), 1.3 * u.arcmin, 4
BACKPARAMS = {'bw': 128, 'bh': 128, 'fw': 3, 'fh': 3, 'maskthresh': 1, 'fthresh': 0.}
BACKTYPE = 'var'

### FILTERS
FILTERS_UVIS, FILTERS_ACS, FILTERS_WFC, FILTERS_NIRISS = [], ['F606W', 'F814W'], [], []
HST_FILTERS = FILTERS_ACS
SW_FILTERS = ['F115W', 'F150W', 'F200W']
LW_FILTERS = ['F277W', 'F335M', 'F356W', 'F410M', 'F444W']
WEBB_FILTERS = SW_FILTERS + LW_FILTERS
FILTERS = [f.lower() for f in HST_FILTERS + WEBB_FILTERS]

### DETECTION: onecat over all bands (G, threshold from the negated data, SEP once; build_detection.py calls onecat)
DETECTION_GROUPS = {'ALL': {'filters': tuple(FILTERS), 'method': 'onecat'}}
USE_COMBINED_KRON_IMAGE = True
KRON_COMBINED_BANDS = {'ALL': ('f277w', 'f356w', 'f444w')}   # Kron radii on the PSF-matched LW stack (as MINERVA LW)
KRON_ZPT = 28.9
KRON_MASKBLENDS = True
KRON_SUBAPER_MAX = 2.0
KRON_BADKRON_RULE = 'subaper'
KRON_OVERLAP_FRAC = None

### ABC-KRON TOTAL-FLUX CORRECTION (run by make_supercatalog.py)
USE_ABCKRON = True
ABCKRON_APPLY = 'none'      # add tot_cor_abc only; 'rescale' (f_X <- f_X / tot_cor * tot_cor_abc) needs the catalog-kind
                            # check, which wants more S/N > 20 rows than a 512 px cutout has (UDS: 18)
ABCKRON_MODEL = None                                        # calibrate the field (cached in catalogs/.../abckron/runs)
ABCKRON_OVERRIDES = {   # a small calibration for a 512 px field (the release: 12000 G and 96000 R injections)
    'pipeline': {'n_inject_G': 1500, 'n_inject_R': 6000, 'workers': 8},
    'noise': {'n_apertures': 6000, 'edge_pix': 30,
              'radii_pix': [1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.5, 8.75, 10.0, 12.5, 15.0, 17.5, 20.0]}}

DETECTION_NICKNAMES = list(DETECTION_GROUPS)                # more than three bands: the nickname is the group name
DETECTION_IMAGES = OrderedDict()                            # filled once make_mock.py has written the images
for _f in FILTERS:
    _g = glob.glob(f'{DIR_IMAGES}*{_f}*sci.fits*')
    if _g:
        DETECTION_IMAGES[_f] = _g[0]
ID_FLOOR = 0                                                # keep the segmentation labels as IDs
XCAT_FILENAMES_MAIN, XCAT_NAME_MAIN, XCAT_RAD_MAIN = None, 'id', 0.08

### ZEROPOINTS (images in 10 nJy)
TARGET_ZP = 28.9
FLUX_UNIT = '10*nJy'
PHOT_ZP = OrderedDict((f, 28.9) for f in FILTERS)

### PSFs (given with the cutout; aperpy's make_psfs.py is not run)
MATCH_BAND = 'f444w'
PSF_REF_NAME = f'{MATCH_BAND}_psf.fits'

### AREA (from the F444W header)
_g = glob.glob(f'{DIR_IMAGES}*{MATCH_BAND}*sci.fits*')
if _g:
    _h = fits.getheader(_g[0])
    _ra0, _dec0 = _h['CRVAL1'], _h['CRVAL2']
    RA_RANGE = (_ra0 - _h['CRPIX1'] * PIXEL_SCALE / 3600, _ra0 + (_h['NAXIS1'] - _h['CRPIX1']) * PIXEL_SCALE / 3600)
    DEC_RANGE = (_dec0 - _h['CRPIX2'] * PIXEL_SCALE / 3600, _dec0 + (_h['NAXIS2'] - _h['CRPIX2']) * PIXEL_SCALE / 3600)
else:
    RA_RANGE = DEC_RANGE = (0.0, 0.0)

### FLAGS (as the release, minus those that need Gaia, PSF star lists, region masks or WFC3 bands)
FLUX_RATIO_USE, FLUX_RATIO_FILTS, FLUX_RATIO_APERSIZE = True, ['f200w', 'f444w'], (0.7, 0.32)
PS_WEBB_USE, PS_WEBB_FLUXRATIO, PS_WEBB_FLUXRATIO_RANGE = True, (0.7, 0.32), (1.0, 1.2)
PS_WEBB_FILT, PS_WEBB_MAGLIMIT, PS_WEBB_APERSIZE = 'f200w', 25.0, 0.7
PS_HST_USE, PS_HST_FLUXRATIO, PS_HST_FLUXRATIO_RANGE = False, (1.4, 0.7), (1.0, 1.2)
PS_HST_FILT, PS_HST_MAGLIMIT, PS_HST_APERSIZE = 'f160w', 23.8, 0.7
AUTOSTAR_USE, AUTOSTAR_BANDS, AUTOSTAR_XMATCH_RADIUS, AUTOSTAR_NFILT = False, FILTERS, 0.3 * u.arcsec, 1
GAIA_USE, GAIA_ROW_LIMIT, GAIA_XMATCH_RADIUS = False, 10000, 0.6 * u.arcsec
EXTERNALSTARS_USE, FN_EXTERNALSTARS, EXTERNALSTARS_XMATCH_RADIUS = False, None, 1 * u.arcsec
COVERAGE_USE, COV_FILTS, COV_APERSIZE, COV_NBAND, COV_NAME = True, FILTERS, 0.7, 4, 'jwst'
COV_SEL_EAZY, COV_USE_PHOT = True, True
COVERAGE2_USE, COV2_FILTS, COV2_APERSIZE, COV2_NBAND, COV2_NAME = True, ['f606w', 'f814w'], 0.7, 2, 'acs'
COV2_SEL_EAZY, COV2_USE_PHOT = False, False
NBANDS_USE, NBANDS_FILTS, NBANDS_NAME, NBANDS_SEL_EAZY, NBANDS_NLIM_EAZY = True, WEBB_FILTERS, 'JWST', False, None
NBANDS2_USE, NBANDS2_FILTS, NBANDS2_NAME, NBANDS2_SEL_EAZY, NBANDS2_NLIM_EAZY = True, ['F335M', 'F410M'], 'MB', False, None
BADWHT_USE = True
FN_BADWHT = (glob.glob(DIR_IMAGES + '*f200w*wht.fits*') or [None])[0]
SATURATEDSTAR_MAGLIMIT, SATURATEDSTAR_FILT, SATURATEDSTAR_APERSIZE = 21, 'f200w', 0.7
EXTRABAD_USE, FN_EXTRABAD, EXTRABAD_XMATCH_RADIUS, EXTRABAD_LABEL = False, '', 0.5 * u.arcsec, ''
REGMASK_USE, FN_REGMASK, FILTERS_TO_SKIP = False, None, []
BP_USE, BP_FLUXRATIO, BP_FLUXRATIO_RANGE = True, (0.7, 0.32), (0, 1.1)
BP_FILT, BP_MAGLIMIT, BP_APERSIZE = {'ALL': 'f444w'}, 26., 0.7
SB_USE, SB_SN_LIMIT, SB_APERSIZE, SB_USE_PHOT = True, 3, 0.2, True
ANBP_USE, ANBP_XMATCH_RADIUS, ANBP_MIN_NPIX, ANBP_MAX_NPIX = True, 3 * u.arcsec, 10, 10000
BK_MINSIZE, BK_SLOPE = 3.5, 250
BADOBJECT_USE, PATH_BADOBJECT = False, None
XCAT_FILENAME, XCAT_NAME, XCAT_RAD = None, ('id', 'DR1'), 0.08
XCAT2_FILENAME, XCAT2_NAME, XCAT2_RAD = None, ('id', 'INT_v2'), 0.08
XCAT3_FILENAME, XCAT3_NAME, XCAT3_RAD = None, ('id_msa', 'msa'), 0.24
