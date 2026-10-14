#!/bin/bash
# Train the PerLoF ensemble: N cross-fitted runs of one config that differ only in their seed,
# and the ensemble experiment whose score is their mean.
#
#   notebooks/sumstats_ensemble.sh EXP_DIR [N_SEEDS=4] [CONFIG=configs/genebass_sumstats.yaml]
#
# Writes EXP_DIR/seed<k>/config.yaml (the config with `repeat: rep<k>`, i.e. seed base_seed + k)
# and submits one GPU job per seed (sumstats_crossfit_packed.sbatch: 6 models, then --score).
# Writes EXP_DIR/config.yaml, the config plus `ensemble_of: [the seed dirs]`. Once the jobs are
# done, EXP_DIR scores variants like any crossfit experiment:
#
#   python notebooks/sumstats_crossfit.py --apply VARIANTS.parquet --exp-dir EXP_DIR \
#       --config EXP_DIR/config.yaml --output OUT.parquet
#
# A seed dir that already has a crossfit/ is not submitted again. DRY_RUN=1 prints the sbatch
# calls instead of submitting. PYTHON: the interpreter of the jobs and of this script
# (default: the repo's .venv-portable or .venv, a sibling deeprvat2_sumstats/.venv-portable, else `python`).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
EXP_DIR=${1:?give the experiment dir}
N=${2:-4}
CONFIG=${3:-$REPO/configs/genebass_sumstats.yaml}
if [[ -z "${PYTHON:-}" ]]; then
    PYTHON=python
    for p in "$REPO/.venv-portable/bin/python" "$REPO/.venv/bin/python" "$REPO/../deeprvat2_sumstats/.venv-portable/bin/python"; do
        if [[ -x "$p" ]]; then PYTHON=$p; break; fi
    done
fi
export PYTHON
mkdir -p "$EXP_DIR"
EXP_DIR=$(cd "$EXP_DIR" && pwd)
"$PYTHON" - "$CONFIG" "$EXP_DIR" "$N" <<'PY'
import sys
from pathlib import Path

import yaml

config, exp_dir, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
cfg = yaml.safe_load(open(config))
assert "ensemble_of" not in cfg, f"{config} is an ensemble config"
members = [exp_dir / f"seed{k}" for k in range(n)]
for k, m in enumerate(members):
    (m / "slurm_logs").mkdir(parents=True, exist_ok=True)
    if not (m / "crossfit").exists():
        (m / "config.yaml").write_text(
            f"# {config.name}, seed repeat rep{k}: member {k} of the ensemble {exp_dir.name}\n"
            + yaml.safe_dump({**cfg, "repeat": f"rep{k}"}, sort_keys=False)
        )
ens = {k: v for k, v in cfg.items() if k != "repeat"} | {"ensemble_of": [str(m) for m in members]}
(exp_dir / "config.yaml").write_text(
    f"# ensemble of {n} crossfit experiments (mean score): seed0 .. seed{n - 1}\n" + yaml.safe_dump(ens, sort_keys=False)
)
PY
for k in $(seq 0 $((N - 1))); do
    m=$EXP_DIR/seed$k
    if [[ -d $m/crossfit ]]; then
        echo "$m: has a crossfit, not submitted"
    else
        ${DRY_RUN:+echo} sbatch --chdir="$m" --export=ALL "$REPO/notebooks/sumstats_crossfit_packed.sbatch" "$REPO"
    fi
done
echo "ensemble: $EXP_DIR (config.yaml; scores once the $N seed jobs are done)"
