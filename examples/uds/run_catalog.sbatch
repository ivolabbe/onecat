#!/bin/bash
#SBATCH --job-name=uds-onecat
#SBATCH --partition=milan
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=250G
#SBATCH --output=%x_%j.log
# The MINERVA-UDS catalog with onecat detection and aperpy's photometry (latest aperpy with the onecat connector), from
# the aperpy config alone. STEPS (in order): onecat (onecat alone: G, threshold, segmentation, objects, flags,
# catalog, aperpy's Kron image), apdetect (aperpy's build_detection.py on onecat's products), detect (both), qa
# (onecat's noise QA, on its own), phot (source_extract.py, combine_catalogs_kronlike.py, make_supercatalog.py),
# combine (phot after source_extract.py: the last two only), section (onecat on SECTION, a check), bench (onecat
# bench); default "detect phot".
# Run from the version directory, e.g. /fred/oz030/ilabbe/minerva/UDS/onecat-v01:
#   sbatch --export=ALL,STEPS=detect code/onecat/examples/uds/run_catalog.sbatch
#   sbatch --dependency=afterok:<detect job> --export=ALL,STEPS=phot code/onecat/examples/uds/run_catalog.sbatch
# CONFIG_DIR (default code/onecat/examples/uds) selects the config: examples/uds (aperpy's Kron rule) or
# examples/uds/abckron (ABC-Kron totals on the NIRCam Kron stack; its version directory onecat-abckron-v01 shares the
# detection of onecat-v01: SHARE_DETECTION=/fred/oz030/ilabbe/minerva/UDS/onecat-v01, STEPS=phot).
set -euo pipefail
STEPS=${STEPS:-"detect phot"}
V=$PWD
CODE=$V/code
CONFIG_DIR=${CONFIG_DIR:-$CODE/onecat/examples/uds}
module purge >/dev/null 2>&1
module load gcccore/13.3.0 python/3.12.3
PY=${UDS_VENV:-/fred/oz030/ilabbe/minerva/UDS/venv-onecat}/bin/python
export PYTHONPATH=$CODE/onecat/src:$CODE/aperpy/src:$CODE/abckron/src PYTHONNOUSERSITE=1   # replaces the login modules' path
export APERPY=$CODE/aperpy/
# eazy-photoz checkout (setup_venv.sbatch): aperpy's combine step reads the filter pivots from its FILTER.RES.latest
export EAZYCODE=${EAZYCODE:-/fred/oz030/ilabbe/minerva/UDS/eazy-photoz}
export UDS_VERSION=$(basename $V) UDS_RUNS=$(dirname $(dirname $V))/
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
# onecat's threads (onecat.parallel): ONECAT_THREADS on strips, regions and templates (default the job's CPUs);
# ONECAT_BAND_THREADS whole bands at once (default: as many as fit the job's memory, or ONECAT_MEMORY_GB if set;
# STEPS=bench measures the bytes per band and recommends it per node); STRIP_ROWS likewise
export ONECAT_THREADS=${ONECAT_THREADS:-$SLURM_CPUS_PER_TASK}
[ -n "${ONECAT_BAND_THREADS:-}" ] && export ONECAT_BAND_THREADS
STRIP_ROWS=${STRIP_ROWS:-1024}
# BANK: onecat templates, sed (every band of the group, the SED bank) or jwst_flat (the JWST bands, one flat f_nu
# template: a linear stack); default the config's DETECTION_GROUPS[...]['onecat_bank'], else sed
BANK_ARG=${BANK:+--bank $BANK}
# SECTION="X0 Y0 W H": STEPS=section runs onecat on that section of the mosaics (with the flux stack), into
# catalogs/ACS+WEBB_onecat_x<X0>_y<Y0>_<W>x<H>/
SECTION=${SECTION:-"13500 13500 2048 2048"}
# NOISE_QA: the detect step's noise QA, off (default), sample (two 4096 px windows) or full; STEPS=qa runs it on its own
# afterwards (QA_MODE full, the default: the whole mosaic; or sample), e.g. STEPS="detect qa"
NOISE_QA=${NOISE_QA:-off}
# DEBUG_PRODUCTS=1: onecat also writes its intermediate images into catalogs/ACS+WEBB_onecat/ACS+WEBB_onecat_debug/
# (onecat.debug: negated G, G's blank sky, per band the S/N, noise factor and sky; about 12 bytes per pixel per band)
DEBUG_ARG=${DEBUG_PRODUCTS:+--debug-products}
QA_MODE=${QA_MODE:-full}
export MPLBACKEND=Agg
echo "$(date -u +%FT%TZ) job $SLURM_JOB_ID on $(hostname), steps: $STEPS, config $CONFIG_DIR, bank ${BANK:-config}"
cat $CODE/CODE_VERSIONS.txt
$PY -c "import numpy, astropy, photutils, sep, onecat; print('numpy', numpy.__version__, 'astropy', astropy.__version__, 'photutils', photutils.__version__, 'sep', sep.__version__, 'onecat', onecat.__file__)"
case " $STEPS " in *" phot "*|*" combine "*)   # fail now, not after hours of source_extract.py: the combine step's needs
  $PY -c "import eazy.filters, sfdmap2, extinction, astroquery; print('combine imports ok')"
  ls $EAZYCODE/filters/FILTER.RES.latest ;;
esac
[ "${UDS_PREP:-1}" = 0 ] || bash $CODE/onecat/examples/uds/prep_uds.sh   # UDS_PREP=0: inputs in place (cut_section.py)
if [ -n "${SHARE_DETECTION:-}" ]; then           # catalog 2: link catalog 1's onecat detection products (files only, so
  src=$SHARE_DETECTION/catalogs/ACS+WEBB_onecat  # that aperpy writes this version's photometry here)
  dst=$V/catalogs/ACS+WEBB_onecat
  mkdir -p $dst
  for f in $src/ACS+WEBB_onecat* $src/regions; do ln -sfn $f $dst/$(basename $f); done
  mkdir -p $dst/f444w                            # and onecat's Kron image (onecat aperpy --kron-image)
  for f in $src/f444w/ACS+WEBB_KRON_K*; do [ -e $f ] && ln -sfn $f $dst/f444w/$(basename $f); done
  echo "linked the detection of $SHARE_DETECTION: $(ls $dst | wc -l) entries"
fi
step() { echo "$(date -u +%FT%TZ) === $*"; /usr/bin/time -v $PY "$@"; }
for s in $STEPS; do
  case $s in
    onecat) # onecat alone: G, threshold, segmentation, objects, flags, catalog and aperpy's Kron image (all in
            # catalogs/ACS+WEBB_onecat/), with onecat's log (INFO lines in this job log, DEBUG in the file)
            step -m onecat.cli aperpy $CONFIG_DIR ACS+WEBB --strip-rows $STRIP_ROWS $BANK_ARG --noise-qa $NOISE_QA $DEBUG_ARG \
                 --kron-image --kernel f444w --log $V/onecat_detect_$SLURM_JOB_ID.log ;;
    apdetect) # aperpy's build_detection.py: finds onecat's products (method 'onecat', OVERWRITE False) and builds
            # the rest
            step $APERPY/src/build_detection.py $CONFIG_DIR ACS+WEBB ;;
    detect) # both of the above
            step -m onecat.cli aperpy $CONFIG_DIR ACS+WEBB --strip-rows $STRIP_ROWS $BANK_ARG --noise-qa $NOISE_QA $DEBUG_ARG \
                 --kron-image --kernel f444w --log $V/onecat_detect_$SLURM_JOB_ID.log
            step $APERPY/src/build_detection.py $CONFIG_DIR ACS+WEBB ;;
    section) # onecat on a section (SECTION), with the flux stack and the noise QA of the whole section: a check
            step -m onecat.cli aperpy $CONFIG_DIR ACS+WEBB $BANK_ARG --region $SECTION --total-image --noise-qa full \
                 --log $V/onecat_section_$SLURM_JOB_ID.log ;;
    bench)  # onecat bench on one 4096 px window: bands at once, threads, strip rows, peak and hours per node type
            step -m onecat.cli bench $CONFIG_DIR ACS+WEBB $BANK_ARG --out $V/bench_$SLURM_JOB_ID \
                 --nodes milan:64:256 milan-c:64:514 largemem1t:64:1030 turin:128:770 \
                 --log $V/onecat_bench_$SLURM_JOB_ID.log ;;
    qa)     # the noise QA of the detection already written (G and its meta), on its own: nothing downstream reads it
            step -m onecat.cli noise-qa $CONFIG_DIR ACS+WEBB --mode $QA_MODE --log $V/onecat_qa_$SLURM_JOB_ID.log ;;
    phot)   step $APERPY/src/source_extract.py $CONFIG_DIR ACS+WEBB f444w
            step $APERPY/src/combine_catalogs_kronlike.py $CONFIG_DIR ACS+WEBB f444w
            step $APERPY/src/make_supercatalog.py $CONFIG_DIR ACS+WEBB f444w ;;
    combine) # phot after a finished source_extract.py
            step $APERPY/src/combine_catalogs_kronlike.py $CONFIG_DIR ACS+WEBB f444w
            step $APERPY/src/make_supercatalog.py $CONFIG_DIR ACS+WEBB f444w ;;
    *) echo "unknown step $s"; exit 1 ;;
  esac
done
echo "$(date -u +%FT%TZ) done"
