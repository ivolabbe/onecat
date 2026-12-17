#!/bin/bash
#SBATCH --job-name=uds-venv
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --output=venv_%j.log
# The Python environment of the onecat UDS run, in two steps, because only the datamover nodes have internet and they
# lack the compute nodes' Python 3.12 module:
#   STEP=download (datamover, Python 3.11 with pip): wheels for CPython 3.12 / manylinux into $WHEELS
#   STEP=build    (milan, module python/3.12.3, no internet): the venv from $WHEELS only
# Third-party packages only: onecat and aperpy come from the run version's code/ directory (PYTHONPATH in the job
# scripts). Versions: onecat's tested stack (numpy, scipy, astropy) and aperpy's requirements.txt pins at ff13c26.
# Run from /fred/oz030/ilabbe/minerva/UDS (the login environment sets SBATCH_PARTITION=milan, so give -p):
#   sbatch -p datamover --mem=1500M --export=ALL,STEP=download onecat-v01/code/onecat/examples/uds/setup_venv.sbatch
#   sbatch -p milan --mem=8G --dependency=afterok:<id> --export=ALL,STEP=build onecat-v01/code/onecat/examples/uds/setup_venv.sbatch
set -euo pipefail
STEP=${STEP:?STEP=download or STEP=build}
ROOT=/fred/oz030/ilabbe/minerva/UDS
WHEELS=${UDS_WHEELS:-$ROOT/wheels-py312}
VENV=${UDS_VENV:-$ROOT/venv-onecat}
PKGS="numpy==2.5.5 scipy==1.18.1 astropy==8.0.3 matplotlib tqdm==4.67.1 alive-progress==3.2.0 astroquery==0.4.9.post1
      photutils==3.0.0 regions==0.10 sep==1.4.1 astro-sedpy==0.3.2 extinction==0.4.7 sfdmap2==0.2.2.post3
      scikit-image==0.25.2 opencv-python-headless==4.10.0.84 shapely==2.2.0 pyia about-time==4.2.1 eazy==0.8.5
      h5py==3.13.0 peakutils==1.3.5 dust-extinction==1.7 geopandas fsspec aiohttp"   # the last three: regionmap's
                                                        # dependencies (fetched --no-deps)
PURE_SDISTS="eazy==0.8.5 dust-extinction==1.7"          # source only on PyPI: built to py3 wheels in the download step
# eazy: aperpy's combine_catalogs_kronlike.py takes the filter pivots (Milky Way dust) from eazy's FILTER.RES.latest,
# in an eazy-photoz checkout ($EAZYCODE in run_catalog.sbatch); the download step clones it at a fixed commit
EAZYCODE=${EAZYCODE:-$ROOT/eazy-photoz}
EAZY_PHOTOZ_COMMIT=0499b4b
module purge >/dev/null 2>&1
if [ "$STEP" = download ]; then
  module load gcc/12.3.0 python/3.11.3
  mkdir -p $WHEELS
  export PIP_REQUIRE_VIRTUALENV=false
  export PIP_EXISTS_ACTION=i                            # a rerun keeps files already in $WHEELS (pip asks otherwise)
  WHL="--only-binary=:all: --implementation cp --python-version 3.12 --abi cp312 --abi abi3 --abi none
       --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux2014_x86_64 --platform any"
  # per package: wheels for CPython 3.12 with their dependencies; a package (or dependency) without such a wheel
  # falls back to its source distribution (no dependencies), which the build step compiles
  for pkg in $PKGS pip setuptools wheel cython; do
    python3 -m pip download -q -d $WHEELS $WHL "$pkg" && continue
    echo "no wheel for $pkg or a dependency: wheel without dependencies, then the missing ones as source"
    python3 -m pip download -q -d $WHEELS $WHL --no-deps "$pkg" || python3 -m pip download -q -d $WHEELS --no-deps --no-binary=:all: "$pkg"
  done
  for sdist in grapheme==0.6.0; do                      # dependencies published as source only (alive-progress)
    python3 -m pip download -q -d $WHEELS --no-deps --no-binary=:all: "$sdist"
  done
  python3 -m pip download -q -d $WHEELS --no-deps "regionmap @ git+https://github.com/ivolabbe/regionmap.git"
  python3 -m pip wheel -q --no-deps -w $WHEELS $PURE_SDISTS   # pure Python: the build step has no build backends
  ls $WHEELS | wc -l
  [ -d $EAZYCODE ] || git clone -q https://github.com/gbrammer/eazy-photoz.git $EAZYCODE
  git -C $EAZYCODE checkout -q $EAZY_PHOTOZ_COMMIT
  ls -la $EAZYCODE/filters/FILTER.RES.latest
elif [ "$STEP" = build ]; then
  module load gcccore/13.3.0 python/3.12.3
  # the login profile's modules (python 3.11, hatchling, poetry) leave their site-packages on PYTHONPATH; pip would
  # count those as installed and leave them out of the venv
  export PYTHONPATH= PYTHONNOUSERSITE=1
  [ -x $VENV/bin/python ] || python -m venv $VENV
  $VENV/bin/python -m pip install --no-index --find-links $WHEELS --upgrade pip wheel setuptools
  $VENV/bin/python -m pip install --no-index --find-links $WHEELS $PKGS regionmap
  $VENV/bin/python -m pip check
  $VENV/bin/python -m pip freeze > $VENV/requirements_frozen.txt
  $VENV/bin/python -c "import numpy, astropy, photutils, sep, regions, sfdmap2, extinction, astroquery, shapely, regionmap, geopandas, skimage, cv2, alive_progress, sedpy, pyia, eazy.filters; print('imports ok')"
  # also at eazy's default place (<eazy>/data/eazy-photoz), for jobs without $EAZYCODE
  EAZYDATA=$($VENV/bin/python -c "import eazy.utils; print('EAZYDATA', eazy.utils.path_to_eazy_data())" | awk '/^EAZYDATA/{print $2}')
  ln -sfn $EAZYCODE $EAZYDATA/eazy-photoz
  (cd $EAZYCODE/filters && $VENV/bin/python -c "import eazy.filters; print(len(eazy.filters.FilterFile().filters), 'eazy filters')")
fi
