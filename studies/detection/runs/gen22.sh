#!/bin/bash
# v22 (OzStar): v21 plus the exact-filter detection maps (MM_LANG=1, lang_methods.py; Lang & Hogg 2026): union,
# weighted union and Bayesian mixture over the bank on the native bands, the union with source-profile kernels and the
# union with band correlations. v21 itself: v20 (one 8192 x 8192 px UDS section at (12800, 5760), 19 bands, native against PSF-matched) with the
# noise model of the sims from 2026-12-12 on, "rms x corr" (NOISE=acf, MM_NOISE_CORR=acf): rms_m = c_b kappa_b rms_b,
# the pixel rms times the closed-form factor of the measured pixel autocorrelation. NOISE=cbgb (c_b g_b, v18) and
# NOISE=cb (c_b only, v16) remain for comparison. Each writes into its own directory, $V/$NOISE (test:
# $B/v22_test/$NOISE). The section cache of v20 ($B/v20/section) is read, not rebuilt.
# Deploy first (see README_v22.md): maxmatched_injection.py, mm_onecat.py, lang_methods.py, v19_seds.json, v19_bank.json and
# onecat_src (the onecat package of this branch) into $V.
# Usage: CAL=pastro bash gen22.sh quick   (plumbing check, 2048 px, 3 positions, about 30 min)
#        bash gen22.sh test   (flat_fnu, 5 positions, into $B/v22_test/$NOISE; the mock job starts after the data job;
#                              DEP=<job id>: start after that job succeeds)
#        bash gen22.sh        (16 jobs, after the test; prints their ids; DEP=<job id>; MEM=<mem>, default 128G)
set -euo pipefail
B=/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0/maxmatched_test
V=$B/v22
SEC=$B/v20   # section cache of v20
NPOS=220; HOURS=12; MEM=${MEM:-128G}; CLASSES="flat_fnu lrd_qso1 quiescent_z3 continuum_z8 catalog line_f410m two_lines random"
NOISE=${NOISE:-acf}
case $NOISE in acf) NC=acf;; cbgb) NC=1;; cb) NC=0;; *) echo "NOISE must be acf, cbgb or cb" >&2; exit 1;; esac
# CAL (2026-12-13): white_noise (the first launch: 10 white-noise detections per section) or pastro (p_astro PASTRO of
# the faintest entries, measured on the negated data; every image also at the false count of max_matched there; the
# mock jobs take the thresholds of their class's data job and wait for it)
CAL=${CAL:-white_noise}; PASTRO=${PASTRO:-0.8}
case $CAL in
  white_noise) TAG=$NOISE; CALENV="";;
  pastro) TAG=${NOISE}_pastro$(awk -v p=$PASTRO 'BEGIN{printf "%03d", p*100+0.5}'); CALENV="MM_CAL=pastro MM_PASTRO=$PASTRO";;
  *) echo "CAL must be white_noise or pastro" >&2; exit 1;;
esac
OUTV=$V/$TAG
if [ "${1:-}" = test ]; then NPOS=5; HOURS=4; CLASSES=flat_fnu; OUTV=$B/v22_test/$TAG; fi
if [ "${1:-}" = quick ]; then   # plumbing check: a 2048 px square in the middle of the section, its own cache
  NPOS=3; HOURS=2; MEM=32G; CLASSES=flat_fnu; OUTV=$B/v22_quick/$TAG; SEC=$B/v22_quick/cache; mkdir -p $SEC
fi
BANDS=f435w,f606w,f814w,f090w,f115w,f140m,f150w,f162m,f182m,f200w,f210m,f250m,f277w,f300m,f356w,f360m,f410m,f444w,f460m
REGIONS="12800,5760,8192,8192"   # the driver default (v20)
[ "${1:-}" = quick ] && REGIONS="15872,8832,2048,2048"
job() {   # run(data|mock) class mock noise [dependency]
  local save=0 dep="" calenv=$CALENV; [ "$2" = flat_fnu ] && save=1; [ -n "${5:-}" ] && dep="--dependency=afterok:$5"
  if [ "$3" = 1 ] && [ "$CAL" = pastro ]; then calenv="MM_CAL_FROM=$OUTV/data/$2/results.json"; fi
  mkdir -p $OUTV/$1/$2
  cat > $OUTV/$1/$2/inject.sbatch <<EOS
#!/bin/bash
#SBATCH --job-name=mm22$TAG-$2-$3
#SBATCH --time=$HOURS:00:00
#SBATCH --mem=$MEM
#SBATCH --cpus-per-task=4
#SBATCH --output=mm_inject_%j.log
set -euo pipefail
module purge >/dev/null 2>&1; module load gcccore/13.3.0 python/3.12.3 >/dev/null 2>&1
cd $OUTV/$1/$2
PYTHONPATH=$V/onecat_src $calenv MM_BANDS=$BANDS MM_REQUIRED=$BANDS MM_REGIONS="$REGIONS" MM_NATIVE_CMP=1 MM_LANG=1 MM_WEIGHT_NOISE=1 MM_NOISE_CORR=$NC MM_SAVE_SECTION=$save MM_CHI_POS_REL=1 MM_NOISE=$4 MM_MOCK=$3 MM_CHI_SMOOTH=1 MM_UNION=1 MM_ORACLE=1 MM_SED_FILE=$V/v19_seds.json MM_BANK_FILE=$V/v19_bank.json MM_SEDS=$2 MM_NPOS=$NPOS MM_CACHE=$SEC OMP_NUM_THREADS=4 /fred/oz030/ilabbe/abckron_example/venv/bin/python $V/maxmatched_injection.py "\$PWD"
EOS
  (cd $OUTV/$1/$2 && sbatch --parsable $dep inject.sbatch)
}
ids=()
if [ "${1:-}" = test ] || [ "${1:-}" = quick ]; then
  d=$(job data flat_fnu 0 colored ${DEP:-}); ids+=($d)
  ids+=($(job mock flat_fnu 1 white $d))
else
  for c in $CLASSES; do
    d=$(job data $c 0 colored ${DEP:-}); ids+=($d)
    if [ "$CAL" = pastro ]; then ids+=($(job mock $c 1 white $d)); else ids+=($(job mock $c 1 white ${DEP:-})); fi
  done
fi
echo "${ids[*]}"
