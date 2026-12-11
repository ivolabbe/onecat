#!/bin/bash
# v19 (OzStar): v18 on two fixed 3072 x 6144 px regions of UDS (together the area of a 6144^2 section) with full
# coverage in the 19 bands used (16 NIRCam + F435W/F606W/F814W), plus the native against PSF-matched comparison
# (MM_NATIVE_CMP=1: max-matched on the native bands, positive-only chi-mean on the PSF-matched bands).
# Usage: bash gen19.sh test   (flat_fnu, 5 positions, into $B/v19_test; the data job writes the section cache $V/section,
#                              the mock job starts after it)
#        bash gen19.sh        (16 jobs, after the test; prints their ids; DEP=<job id>: start after that job succeeds)
set -euo pipefail
B=/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0/maxmatched_test
V=$B/v19
NPOS=220; HOURS=8; CLASSES="flat_fnu lrd_qso1 quiescent_z3 continuum_z8 catalog line_f410m two_lines random"
OUTV=$V
if [ "${1:-}" = test ]; then NPOS=5; HOURS=3; CLASSES=flat_fnu; OUTV=$B/v19_test; fi
BANDS=f435w,f606w,f814w,f090w,f115w,f140m,f150w,f162m,f182m,f200w,f210m,f250m,f277w,f300m,f356w,f360m,f410m,f444w,f460m
REGIONS="10944,5760,6144,3072;19776,5568,6144,3072"
job() {   # run(data|mock) class mock noise [dependency]
  local save=0 dep=""; [ "$2" = flat_fnu ] && save=1; [ -n "${5:-}" ] && dep="--dependency=afterok:$5"
  mkdir -p $OUTV/$1/$2
  cat > $OUTV/$1/$2/inject.sbatch <<EOS
#!/bin/bash
#SBATCH --job-name=mm19-$2-$3
#SBATCH --time=$HOURS:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=4
#SBATCH --output=mm_inject_%j.log
set -euo pipefail
module purge >/dev/null 2>&1; module load gcccore/13.3.0 python/3.12.3 >/dev/null 2>&1
cd $OUTV/$1/$2
PYTHONPATH=$V/onecat_src MM_BANDS=$BANDS MM_REQUIRED=$BANDS MM_REGIONS="$REGIONS" MM_NATIVE_CMP=1 MM_WEIGHT_NOISE=1 MM_NOISE_CORR=1 MM_SAVE_SECTION=$save MM_CHI_POS_REL=1 MM_NOISE=$4 MM_MOCK=$3 MM_CHI_SMOOTH=1 MM_UNION=1 MM_ORACLE=1 MM_SED_FILE=$V/v19_seds.json MM_BANK_FILE=$V/v19_bank.json MM_SEDS=$2 MM_NPOS=$NPOS MM_CACHE=$V OMP_NUM_THREADS=4 /fred/oz030/ilabbe/abckron_example/venv/bin/python $V/maxmatched_injection.py "\$PWD"
EOS
  (cd $OUTV/$1/$2 && sbatch --parsable $dep inject.sbatch)
}
ids=()
if [ "${1:-}" = test ]; then
  d=$(job data flat_fnu 0 colored); ids+=($d)
  ids+=($(job mock flat_fnu 1 white $d))
else
  for c in $CLASSES; do
    ids+=($(job data $c 0 colored ${DEP:-}))
    ids+=($(job mock $c 1 white ${DEP:-}))
  done
fi
echo "${ids[*]}"
