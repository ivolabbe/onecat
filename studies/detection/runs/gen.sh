#!/bin/bash
# Writes the v14 job scripts (OzStar). Usage: bash gen.sh smoke | full ; submits them.
set -euo pipefail
B=/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0/maxmatched_test
V=$B/v15
mode=$1
job() {   # dir sedfile class npos mock hours
  mkdir -p $V/$1
  cat > $V/$1/inject.sbatch <<EOS
#!/bin/bash
#SBATCH --job-name=mm15-$(basename $1)-$5
#SBATCH --time=$6:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=4
#SBATCH --output=mm_inject_%j.log
set -euo pipefail
module purge >/dev/null 2>&1; module load gcccore/13.3.0 python/3.12.3 >/dev/null 2>&1
cd $V/$1
MM_NOISE=colored MM_MOCK=$5 MM_CHI_SMOOTH=1 MM_UNION=1 MM_ORACLE=1 MM_SED_FILE=$V/$2 MM_BANK_FILE=$V/v15_bank.json MM_SEDS=$3 MM_NPOS=$4 MM_CACHE=$B/v01 OMP_NUM_THREADS=4 /fred/oz030/ilabbe/abckron_example/venv/bin/python $V/maxmatched_injection.py "\$PWD"
EOS
  (cd $V/$1 && sbatch --parsable inject.sbatch)
}
if [ "$mode" = smoke ]; then
  a=$(job smoke/data_catalog v14_seds_smoke.json catalog 8 0 2); b=$(job smoke/mock_line_f444w v14_seds_smoke.json line_f444w 8 1 2)
  echo "smoke $a $b"
else
  ids=()
  for c in flat_fnu lrd_qso1 quiescent_z3 continuum_z8 catalog line_f277w two_lines random; do
    ids+=($(job data/$c v14_seds.json $c 220 0 12))
  done
  echo "full ${ids[*]}"
fi
