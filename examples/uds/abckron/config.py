# MINERVA-UDS n3.0 with onecat detection, aperpy photometry, catalog 2: ABC-Kron totals on the NIRCam Kron image.
# The config of catalog 1 (../config.py) with three changes:
#   - the Kron image (aperpy's combined KRON image: Kron radius, Kron flux and the total) is the noise-equal stack of
#     all 19 NIRCam bands PSF-matched to F444W (as catalog 1 since 2026-12-16; onecat writes it, --kron-image);
#   - ABC-Kron corrects the totals (USE_ABCKRON, 'rescale': f_X, e_X <- f_X, e_X / tot_cor * tot_cor_abc), calibrated
#     on this field with injections detected as the catalog was (onecat's G rebuilt in every injection's stamp);
#   - its own version directory, sharing catalog 1's detection products (run_catalog.sbatch SHARE_DETECTION).
import importlib.util
import os

os.environ.setdefault('UDS_VERSION', 'onecat-abckron-v01')
_spec = importlib.util.spec_from_file_location(
    'uds_catalog1_config', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config.py'))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
globals().update({k: v for k, v in vars(_base).items() if not k.startswith('_')})   # every setting of catalog 1

DIR_CONFIG = os.path.dirname(os.path.abspath(__file__))
KRON_COMBINED_BANDS = dict(_base.KRON_COMBINED_BANDS)
KRON_COMBINED_BANDS['ACS+WEBB'] = tuple(f.lower() for f in _base.SW_FILTERS + _base.LW_FILTERS)   # all NIRCam bands
USE_ABCKRON = True
ABCKRON_APPLY = 'rescale'
ABCKRON_MODEL = None      # calibrate on this field (cached in the ABC-Kron work directory of the catalog)
ABCKRON_WORKERS = 30      # injection processes of the calibration (run_catalog.sbatch: 32 CPUs)
