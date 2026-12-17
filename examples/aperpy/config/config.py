# aperpy config of the onecat + aperpy examples: the end-to-end mock's config (../../end_to_end/config/config.py, a
# mock field in ten bands) without ABC-Kron. Detection method 'onecat' (aperpy src/onecat_detection.py).
# Input directory: ONECAT_E2E_DATA; outputs: ONECAT_E2E_WORK (run.py sets both).
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    'onecat_e2e_config', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'end_to_end', 'config',
                                      'config.py'))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
globals().update({k: v for k, v in vars(_base).items() if not k.startswith('_')})

USE_ABCKRON = False
ANBP_USE = False   # artifacts near bad pixels: the mock's G has none, and upstream combine fails on an image without any
METHOD = os.environ.get('APERPY_EXAMPLE_METHOD', 'onecat')   # run.py sets it: 'onecat', or 'chi-mean' to compare
DETECTION_GROUPS = {'ALL': {'filters': tuple(_base.FILTERS), 'method': METHOD}}
if os.environ.get('APERPY_EXAMPLE_P_ASTRO'):     # run.py --p-astro: onecat's purity of the faintest detections
    DETECTION_GROUPS['ALL']['onecat_p_astro'] = float(os.environ['APERPY_EXAMPLE_P_ASTRO'])
if os.environ.get('APERPY_EXAMPLE_SFD'):        # run.py --sfd: SFD dust maps, which upstream combine always opens
    DIR_SFD = os.environ['APERPY_EXAMPLE_SFD']  # (E(B-V) column only: APPLY_MWDUST stays None, no correction)
if METHOD == 'chi-mean':                        # aperpy's own detection: two weight classes (the mock has two depths)
    DETECTION_GROUPS['ALL'].update(n_regions=2, positive_only=True)
# onecat options read from the group (both optional): 'onecat_bank': 'sed' (default: every band, the SED template bank)
# or 'jwst_flat' (the JWST bands, one flat f_nu template); 'onecat_kron_image': True (onecat also writes the Kron image
# of KRON_COMBINED_BANDS, which source_extract.py then uses); 'onecat_p_astro' (default 0.8)
