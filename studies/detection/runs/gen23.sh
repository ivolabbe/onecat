#!/bin/bash
# v23 (OzStar): the default regions of 2026-12-13, both centered on image pixel (14500, 14500) of the UDS mosaic:
#   SIZE=small (default)  2000 x 2000 px (80 arcsec) at (13500, 13500)
#   SIZE=large            8192 x 8192 px at (10404, 10404)
# with the v22 driver (MM_LANG=1: exact-filter union, weighted union, Bayes, source-profile kernels, band correlations),
# the rms x corr noise model (NOISE=acf), the bank v23_bank.json (onecat's default bank with the dropout templates and
# the measured prior) and the thresholds from the negated data: CAL=pastro (default; p_astro PASTRO = 0.8 of the
# faintest entries, and every image also at the false count of max_matched there; a mock job takes the thresholds of
# its class's data job and waits for it) or CAL=white_noise (10 white-noise detections per section, as v20-v22).
# Each region has its own section cache, $B/sections/<x0>_<y0>_<w>_<h>; the first job on a region cuts it (about 20 min),
# so run the test first and start the other jobs after it.
# Deploy first (README_v23.md): maxmatched_injection.py, mm_onecat.py, lang_methods.py, v23_seds.json, v23_bank.json and
# onecat_src (the onecat package of this branch) into $V.
# Usage: [SIZE=small|large] bash gen23.sh test   (flat_fnu, 5 positions; data job, then its mock job)
#        [SIZE=...] DEP=<test data job> bash gen23.sh   (16 jobs; prints their ids; MEM=<mem> overrides the default)
set -euo pipefail
B=/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0/maxmatched_test
V=$B/v23
SIZE=${SIZE:-small}
case $SIZE in
  small) REGIONS="13500,13500,2000,2000"; MEM=${MEM:-16G}; HOURS=6;;   # peak 6.8 GiB on 2048 px (v22 quick)
  large) REGIONS="10404,10404,8192,8192"; MEM=${MEM:-128G}; HOURS=12;;    # peak 66-77 GiB on 8192 px (v20-v22)
  *) echo "SIZE must be small or large" >&2; exit 1;;
esac
SEC=$B/sections/${REGIONS//,/_}; mkdir -p $SEC
NPOS=220; CLASSES="flat_fnu lrd_qso1 quiescent_z3 continuum_z8 catalog line_f410m two_lines random"
NOISE=${NOISE:-acf}
case $NOISE in acf) NC=acf;; cbgb) NC=1;; cb) NC=0;; *) echo "NOISE must be acf, cbgb or cb" >&2; exit 1;; esac
CAL=${CAL:-pastro}; PASTRO=${PASTRO:-0.8}
case $CAL in
  white_noise) TAG=$NOISE; CALENV="";;
  pastro) TAG=${NOISE}_pastro$(awk -v p=$PASTRO 'BEGIN{printf "%03d", p*100+0.5}'); CALENV="MM_CAL=pastro MM_PASTRO=$PASTRO";;
  *) echo "CAL must be white_noise or pastro" >&2; exit 1;;
esac
OUTV=$V/$SIZE/$TAG
if [ "${1:-}" = test ]; then NPOS=5; HOURS=4; CLASSES=flat_fnu; OUTV=$B/v23_test/$SIZE/$TAG; fi
# every band that covers more than 10% of the regions (F335M and F480M: 21% small, 39% large); an injection position
# needs the 19 bands that cover at least 90%
BANDS=f435w,f606w,f814w,f090w,f115w,f140m,f150w,f162m,f182m,f200w,f210m,f250m,f277w,f300m,f335m,f356w,f360m,f410m,f444w,f460m,f480m
REQUIRED=f435w,f606w,f814w,f090w,f115w,f140m,f150w,f162m,f182m,f200w,f210m,f250m,f277w,f300m,f356w,f360m,f410m,f444w,f460m
job() {   # run(data|mock) class mock noise [dependency]
  local save=0 dep="" calenv=$CALENV; [ "$2" = flat_fnu ] && save=1; [ -n "${5:-}" ] && dep="--dependency=afterok:$5"
  if [ "$3" = 1 ] && [ "$CAL" = pastro ]; then calenv="MM_CAL_FROM=$OUTV/data/$2/results.json"; fi
  mkdir -p $OUTV/$1/$2
  cat > $OUTV/$1/$2/inject.sbatch <<EOS
#!/bin/bash
#SBATCH --job-name=mm23$SIZE-$2-$3
#SBATCH --time=$HOURS:00:00
#SBATCH --mem=$MEM
#SBATCH --cpus-per-task=4
#SBATCH --output=mm_inject_%j.log
set -euo pipefail
module purge >/dev/null 2>&1; module load gcccore/13.3.0 python/3.12.3 >/dev/null 2>&1
cd $OUTV/$1/$2
PYTHONPATH=$V/onecat_src $calenv MM_BANDS=$BANDS MM_REQUIRED=$REQUIRED MM_REGIONS="$REGIONS" MM_NATIVE_CMP=1 MM_LANG=1 MM_WEIGHT_NOISE=1 MM_NOISE_CORR=$NC MM_SAVE_SECTION=$save MM_CHI_POS_REL=1 MM_NOISE=$4 MM_MOCK=$3 MM_CHI_SMOOTH=1 MM_UNION=1 MM_ORACLE=1 MM_SED_FILE=$V/v23_seds.json MM_BANK_FILE=$V/v23_bank.json MM_SEDS=$2 MM_NPOS=$NPOS MM_CACHE=$SEC OMP_NUM_THREADS=4 /fred/oz030/ilabbe/abckron_example/venv/bin/python $V/maxmatched_injection.py "\$PWD"
EOS
  (cd $OUTV/$1/$2 && sbatch --parsable $dep inject.sbatch)
}
ids=()
if [ "${1:-}" = test ]; then
  d=$(job data flat_fnu 0 colored ${DEP:-}); ids+=($d)
  ids+=($(job mock flat_fnu 1 white $d))
else
  for c in $CLASSES; do
    d=$(job data $c 0 colored ${DEP:-}); ids+=($d)
    if [ "$CAL" = pastro ]; then ids+=($(job mock $c 1 white $d)); else ids+=($(job mock $c 1 white ${DEP:-})); fi
  done
fi
echo "${ids[*]}"
