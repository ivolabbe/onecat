#!/bin/bash
#SBATCH --job-name=mm20-noisediag
#SBATCH --time=2:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --output=noise_diag_%j.log
set -euo pipefail
module purge >/dev/null 2>&1; module load gcccore/13.3.0 python/3.12.3 >/dev/null 2>&1
cd /fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0/maxmatched_test/v20/noise_diag
PYTHONPATH=/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0/maxmatched_test/v20/onecat_src:/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0/maxmatched_test/v20 OMP_NUM_THREADS=4 /fred/oz030/ilabbe/abckron_example/venv/bin/python /fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0/maxmatched_test/v20/noise_gauss_diag.py $PWD
