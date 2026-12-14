#!/bin/bash
#SBATCH --job-name=uds-venv
#SBATCH --partition=datamover
#SBATCH --nodelist=data-mover04   # dave2 (also in datamover) cannot resolve ws-uv.canfar.net (2026-12-15)
#SBATCH --time=02:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2
#SBATCH --output=venv_%j.log
# The Python environment of the onecat UDS run (datamover: the only partition with internet). Third-party packages only:
# onecat and aperpy come from the run version's code/ directory (PYTHONPATH in the job scripts).
# Versions: onecat's tested stack (numpy, scipy, astropy) and aperpy's requirements.txt pins at ff13c26 otherwise.
# Run from /fred/oz030/ilabbe/minerva/UDS: sbatch onecat-v01/code/onecat/examples/uds/setup_venv.sbatch
set -euo pipefail
module purge >/dev/null 2>&1
module load gcccore/13.3.0 python/3.12.3
VENV=${UDS_VENV:-/fred/oz030/ilabbe/minerva/UDS/venv-onecat}
[ -x $VENV/bin/python ] || python -m venv $VENV
$VENV/bin/python -m pip install --upgrade pip wheel
$VENV/bin/python -m pip install \
  numpy==2.5.5 scipy==1.18.1 astropy==8.0.3 matplotlib tqdm==4.67.1 alive-progress==3.2.0 \
  astroquery==0.4.9.post1 photutils==3.0.0 regions==0.10 sep==1.4.1 astro-sedpy==0.3.2 extinction==0.4.7 \
  sfdmap2==0.2.2.post3 scikit-image==0.25.2 opencv-python-headless==4.10.0.84 shapely==2.2.0 pyia \
  "regionmap @ git+https://github.com/ivolabbe/regionmap.git"
$VENV/bin/python -m pip freeze > $VENV/requirements_frozen.txt
$VENV/bin/python -c "import numpy, astropy, photutils, sep, regions, sfdmap2, extinction, astroquery, shapely, regionmap; print('imports ok')"
