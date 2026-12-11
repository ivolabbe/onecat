#!/bin/bash
# v18 (OzStar): v17 plus the correlated-noise correction g_b of the PSF-matched bands (MM_NOISE_CORR=1) and records:
# injections_<class>.fits per job, section images and catalogs in the flat_fnu jobs (MM_SAVE_SECTION=1).
# Usage: bash gen18.sh        (16 jobs; prints their ids)
#        bash gen18.sh test   (flat_fnu data and mock, 5 positions, into $B/v18_test)
set -euo pipefail
B=/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0/maxmatched_test
V=$B/v18
NPOS=220; HOURS=4; CLASSES="flat_fnu lrd_qso1 quiescent_z3 continuum_z8 catalog line_f335m two_lines random"
OUTV=$V
if [ "${1:-}" = test ]; then NPOS=5; HOURS=2; CLASSES=flat_fnu; OUTV=$B/v18_test; fi
job() {   # run(data|mock) class mock noise
  local save=0; [ "$2" = flat_fnu ] && save=1
  mkdir -p $OUTV/$1/$2
  cat > $OUTV/$1/$2/inject.sbatch <<EOS
#!/bin/bash
#SBATCH --job-name=mm18-$2-$3
#SBATCH --time=$HOURS:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=4
#SBATCH --output=mm_inject_%j.log
set -euo pipefail
module purge >/dev/null 2>&1; module load gcccore/13.3.0 python/3.12.3 >/dev/null 2>&1
cd $OUTV/$1/$2
PYTHONPATH=$B/v17/onecat_src MM_WEIGHT_NOISE=1 MM_NOISE_CORR=1 MM_SAVE_SECTION=$save MM_CHI_POS_REL=1 MM_POSITIONS=$B/v15/$1/$2/positions.npy MM_NOISE=$4 MM_MOCK=$3 MM_CHI_SMOOTH=1 MM_UNION=1 MM_ORACLE=1 MM_SED_FILE=$V/v14_seds.json MM_BANK_FILE=$V/v15_bank.json MM_SEDS=$2 MM_NPOS=$NPOS MM_CACHE=$B/v01 OMP_NUM_THREADS=4 /fred/oz030/ilabbe/abckron_example/venv/bin/python $V/maxmatched_injection.py "\$PWD"
EOS
  (cd $OUTV/$1/$2 && sbatch --parsable inject.sbatch)
}
ids=()
for c in $CLASSES; do
  ids+=($(job data $c 0 colored))
  ids+=($(job mock $c 1 white))
done
echo "${ids[*]}"
