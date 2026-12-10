#!/bin/bash
# v17 (OzStar): v16 plus aperpy main's positive-only chi-mean (MM_CHI_POS_REL=1; Sam Cutler, ff13c26).
# v16 settings: weight-map noise (MM_WEIGHT_NOISE=1: rms_b = c_b / sqrt(wht_b), sigma_k = ||K||, K_eff from the template
# correlations) on the v15 positions of every SED class, real data (colored-noise calibration) and white-noise mock.
# Usage: bash gen16.sh   (writes and submits 16 jobs; prints their ids)
set -euo pipefail
B=/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0/maxmatched_test
V=$B/v17
job() {   # run(data|mock) class mock noise
  mkdir -p $V/$1/$2
  cat > $V/$1/$2/inject.sbatch <<EOS
#!/bin/bash
#SBATCH --job-name=mm17-$2-$3
#SBATCH --time=12:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=4
#SBATCH --output=mm_inject_%j.log
set -euo pipefail
module purge >/dev/null 2>&1; module load gcccore/13.3.0 python/3.12.3 >/dev/null 2>&1
cd $V/$1/$2
PYTHONPATH=$V/onecat_src MM_WEIGHT_NOISE=1 MM_CHI_POS_REL=1 MM_POSITIONS=$B/v15/$1/$2/positions.npy MM_NOISE=$4 MM_MOCK=$3 MM_CHI_SMOOTH=1 MM_UNION=1 MM_ORACLE=1 MM_SED_FILE=$V/v14_seds.json MM_BANK_FILE=$V/v15_bank.json MM_SEDS=$2 MM_NPOS=220 MM_CACHE=$B/v01 OMP_NUM_THREADS=4 /fred/oz030/ilabbe/abckron_example/venv/bin/python $V/maxmatched_injection.py "\$PWD"
EOS
  (cd $V/$1/$2 && sbatch --parsable inject.sbatch)
}
ids=()
for c in flat_fnu lrd_qso1 quiescent_z3 continuum_z8 catalog line_f335m two_lines random; do
  ids+=($(job data $c 0 colored))
  ids+=($(job mock $c 1 white))
done
echo "${ids[*]}"
