#!/bin/bash
# v20 (OzStar): v19 on the driver's default section, one 8192 x 8192 px square near the middle of the UDS NIRCam
# footprint at (12800, 5760), covered in the 19 bands used (16 NIRCam + F435W/F606W/F814W; worst band F090W 97.6%,
# SW chip gaps), with the native against PSF-matched comparison (MM_NATIVE_CMP=1). Section choice and coverage maps:
# ~/data/minerva/kron_injections/detection_strategies/v01/injection/v20/coverage and $B/v20/coverage.
# NOISE=cbgb (default): max-matched noise c_b g_b (v18); NOISE=cb: c_b only (v16, the model of the onecat ebdbe30
# run). Each writes into its own directory, $V/$NOISE (test: $B/v20_test/$NOISE).
# Usage: bash gen20.sh test   (flat_fnu, 5 positions, into $B/v20_test/$NOISE; the data job writes the section cache
#                              $V/section, the mock job starts after it; DEP=<job id>: start after that job succeeds)
#        bash gen20.sh        (16 jobs, after the test; prints their ids; DEP=<job id>: start after that job succeeds; MEM=<mem>, default 128G)
set -euo pipefail
B=/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0/maxmatched_test
V=$B/v20
NPOS=220; HOURS=12; MEM=${MEM:-128G}; CLASSES="flat_fnu lrd_qso1 quiescent_z3 continuum_z8 catalog line_f410m two_lines random"
NOISE=${NOISE:-cbgb}
case $NOISE in cbgb) NC=1;; cb) NC=0;; *) echo "NOISE must be cbgb or cb" >&2; exit 1;; esac
OUTV=$V/$NOISE
if [ "${1:-}" = test ]; then NPOS=5; HOURS=4; CLASSES=flat_fnu; OUTV=$B/v20_test/$NOISE; fi
BANDS=f435w,f606w,f814w,f090w,f115w,f140m,f150w,f162m,f182m,f200w,f210m,f250m,f277w,f300m,f356w,f360m,f410m,f444w,f460m
REGIONS="12800,5760,8192,8192"   # the driver default (v20)
job() {   # run(data|mock) class mock noise [dependency]
  local save=0 dep=""; [ "$2" = flat_fnu ] && save=1; [ -n "${5:-}" ] && dep="--dependency=afterok:$5"
  mkdir -p $OUTV/$1/$2
  cat > $OUTV/$1/$2/inject.sbatch <<EOS
#!/bin/bash
#SBATCH --job-name=mm20$NOISE-$2-$3
#SBATCH --time=$HOURS:00:00
#SBATCH --mem=$MEM
#SBATCH --cpus-per-task=4
#SBATCH --output=mm_inject_%j.log
set -euo pipefail
module purge >/dev/null 2>&1; module load gcccore/13.3.0 python/3.12.3 >/dev/null 2>&1
cd $OUTV/$1/$2
PYTHONPATH=$V/onecat_src MM_BANDS=$BANDS MM_REQUIRED=$BANDS MM_REGIONS="$REGIONS" MM_NATIVE_CMP=1 MM_WEIGHT_NOISE=1 MM_NOISE_CORR=$NC MM_SAVE_SECTION=$save MM_CHI_POS_REL=1 MM_NOISE=$4 MM_MOCK=$3 MM_CHI_SMOOTH=1 MM_UNION=1 MM_ORACLE=1 MM_SED_FILE=$V/v19_seds.json MM_BANK_FILE=$V/v19_bank.json MM_SEDS=$2 MM_NPOS=$NPOS MM_CACHE=$V OMP_NUM_THREADS=4 /fred/oz030/ilabbe/abckron_example/venv/bin/python $V/maxmatched_injection.py "\$PWD"
EOS
  (cd $OUTV/$1/$2 && sbatch --parsable $dep inject.sbatch)
}
ids=()
if [ "${1:-}" = test ]; then
  d=$(job data flat_fnu 0 colored ${DEP:-}); ids+=($d)
  ids+=($(job mock flat_fnu 1 white $d))
else
  for c in $CLASSES; do
    ids+=($(job data $c 0 colored ${DEP:-}))
    ids+=($(job mock $c 1 white ${DEP:-}))
  done
fi
echo "${ids[*]}"
