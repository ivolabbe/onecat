#!/bin/bash
# v20: the noise diagnostic, then per noise treatment (cbgb, cb) the test and the grid (afterok on its test's data job).
# The cb test starts after the cbgb test data job, which writes the shared section cache.
set -euo pipefail
B=/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0/maxmatched_test
cd $B/v20
D=$(sbatch --parsable --chdir=$B/v20/noise_diag noise_diag/diag.sbatch)
t1=$(NOISE=cbgb bash gen20.sh test); d1=${t1%% *}
t2=$(NOISE=cb DEP=$d1 bash gen20.sh test); d2=${t2%% *}
g1=$(NOISE=cbgb DEP=$d1 bash gen20.sh)
g2=$(NOISE=cb DEP=$d2 bash gen20.sh)
echo "diag $D"; echo "test_cbgb $t1"; echo "test_cb $t2"; echo "grid_cbgb $g1"; echo "grid_cb $g2"
