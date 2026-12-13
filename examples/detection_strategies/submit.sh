#!/bin/bash
# Submit a detection-strategy test (onecat.strategy) to SLURM: one prepare job, one inject job per SED class after it,
# one summarize job after those. Everything the run needs is in the TOML file; this script only reads its [slurm]
# table, name, out and inject.seds.
#
#   bash submit.sh configs/uds_small.toml            # submit
#   bash submit.sh configs/uds_small.toml dry        # write the sbatch files, submit nothing
#
# The code that runs is a copy of this checkout's src/onecat in <out>/onecat_src with its commit in CODE_VERSION,
# so the run directory records the code that made it. The checkout must be clean. The run uses a copy of the config
# (<out>/config.toml, with the bank and SED files next to it): out, cache and the data patterns must be absolute.
set -euo pipefail
CFG=$(realpath "$1"); MODE=${2:-submit}
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
PY=${PYTHON:-python3}
if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no -- src)" ]; then
  echo "uncommitted changes in $REPO/src: commit first, so CODE_VERSION names the code that runs" >&2; exit 1
fi
read -r NAME OUT MEM HOURS CLASSES < <(PYTHONPATH=$REPO/src $PY - "$CFG" <<'EOF'
import json, sys, tomllib
from onecat.strategy import StrategyConfig
cfg = StrategyConfig.load(sys.argv[1])
raw = tomllib.loads(open(sys.argv[1]).read())
slurm = raw.get("slurm", {})
paths = [raw["out"], raw["cache"], raw["data"]["sci"], raw["data"]["wht"], raw["data"]["psf"]]
if not all(p.startswith("/") for p in paths):
    sys.exit("submit.sh: out, cache and the data patterns must be absolute paths (the run uses a copy of the config)")
classes = cfg.sed_classes or list(json.loads(cfg.seds_file.read_text())["seds"])
print(cfg.name, cfg.out, slurm.get("memory", "16G"), slurm.get("hours", 6), ",".join(classes))
EOF
)
mkdir -p "$OUT/onecat_src" "$OUT/logs"
rsync -a --delete --exclude __pycache__ "$REPO/src/onecat" "$OUT/onecat_src/"
git -C "$REPO" rev-parse --short HEAD > "$OUT/onecat_src/CODE_VERSION"
cp "$CFG" "$OUT/config.toml"
for f in $(dirname "$CFG")/*.json; do cp "$f" "$OUT/"; done          # bank and SED files named in the config
sed -i.bak -e 's#^out = .*#out = "."#' "$OUT/config.toml" && rm -f "$OUT/config.toml.bak"

job() {   # step, name suffix, extra arguments, dependency
  local f=$OUT/logs/$1${2:+_$2}.sbatch
  cat > "$f" <<EOS
#!/bin/bash
#SBATCH --job-name=${NAME}-$1${2:+-$2}
#SBATCH --time=${HOURS}:00:00
#SBATCH --mem=${MEM}
#SBATCH --cpus-per-task=4
#SBATCH --output=$OUT/logs/$1${2:+_$2}_%j.log
set -euo pipefail
module purge >/dev/null 2>&1; module load gcccore/13.3.0 python/3.12.3 >/dev/null 2>&1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd $OUT
PYTHONPATH=$OUT/onecat_src $PY -m onecat.cli strategy config.toml $1 $3
EOS
  if [ "$MODE" = dry ]; then echo "dry:$f"; else sbatch --parsable ${4:+--dependency=afterok:$4} "$f"; fi
}

prep=$(job prepare "" "" "")
ids=()
for c in ${CLASSES//,/ }; do ids+=("$(job inject "$c" "--sed $c" "$([ "$MODE" = dry ] || echo "$prep")")"); done
dep=$(IFS=:; echo "${ids[*]}")
sum=$(job summarize "" "" "$([ "$MODE" = dry ] || echo "$dep")")
echo "prepare $prep; inject ${ids[*]}; summarize $sum"
