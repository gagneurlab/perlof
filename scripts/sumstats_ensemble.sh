#!/bin/bash
# Train a PERLoF experiment: the ensemble of n_seeds cross-fitted runs of one config that differ only
# in their seed, whose score is their mean.
#
#   cp configs/genebass_sumstats.yaml EXP_DIR/config.yaml     # then edit it
#   scripts/sumstats_ensemble.sh EXP_DIR
#
# EXP_DIR/config.yaml defines the experiment: `data` (how the training table is made), `model`,
# `training`, `seed` and `n_seeds`. This script
#   * builds the training table from `data` (scripts/build_training_table.py) at the config's
#     `training_table`, default EXP_DIR/training_table.parquet, unless it is built from it already;
#   * writes EXP_DIR/seed<k>/config.yaml, the config with seed + k (generated, don't edit);
#   * submits one GPU job per seed (sumstats_crossfit_packed.sbatch: 6 models, then --score); each
#     model saves the config it trained with as seed<k>/crossfit/<model>/train_config.yaml;
#   * adds `ensemble_of: [the seed dirs]` to EXP_DIR/config.yaml;
#   * submits a CPU job that, once the seed jobs are done (all of them succeeded), writes the
#     portable bundle EXP_DIR/perlof_model (scripts/export_release.py, labelled "PERLoF <EXP_DIR's
#     name>"), which `perlof-predict` scores with. Not if EXP_DIR/perlof_model exists.
# Once the jobs are done, EXP_DIR scores variants like any crossfit experiment:
#
#   python scripts/sumstats_crossfit.py --apply VARIANTS.parquet --exp-dir EXP_DIR \
#       --config EXP_DIR/config.yaml --output OUT.parquet
#
# A seed dir that already has a crossfit/ is not submitted again (a warning if its config is no longer
# the one EXP_DIR/config.yaml gives). DRY_RUN=1 prints the sbatch calls instead of submitting; it
# still builds the table and writes the configs. PYTHON: the interpreter of the jobs and of this
# script (default: the repo's .venv-portable or .venv, a sibling deeprvat2_sumstats/.venv-portable,
# else `python`).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
EXP_DIR=${1:?give the experiment dir}
if [[ $# -gt 1 ]]; then
    echo "only EXP_DIR: the seeds are n_seeds in EXP_DIR/config.yaml" >&2
    exit 1
fi
if [[ -z "${PYTHON:-}" ]]; then
    PYTHON=python
    for p in "$REPO/.venv-portable/bin/python" "$REPO/.venv/bin/python" "$REPO/../deeprvat2_sumstats/.venv-portable/bin/python"; do
        if [[ -x "$p" ]]; then PYTHON=$p; break; fi
    done
fi
export PYTHON
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
EXP_DIR=$(cd "$EXP_DIR" && pwd)
if [[ ! -f $EXP_DIR/config.yaml ]]; then
    echo "$EXP_DIR/config.yaml is missing: copy $REPO/configs/genebass_sumstats.yaml there and edit it" >&2
    exit 1
fi
"$PYTHON" - "$REPO" "$EXP_DIR" <<'PY'
import subprocess
import sys
from pathlib import Path

import yaml

repo, exp_dir = Path(sys.argv[1]), Path(sys.argv[2])
config_path = exp_dir / "config.yaml"
cfg = yaml.safe_load(open(config_path))
missing = [k for k in ("seed", "n_seeds", "data", "model", "training") if k not in cfg]
assert not missing, f"{config_path} lacks {missing}"
members = [exp_dir / f"seed{k}" for k in range(cfg["n_seeds"])]
if "ensemble_of" in cfg:
    assert cfg["ensemble_of"] == [str(m) for m in members], (
        f"{config_path}: ensemble_of is not seed0 .. seed{cfg['n_seeds'] - 1} of {exp_dir}"
    )

# the training table: relative paths are relative to the experiment dir
table = exp_dir / cfg.get("training_table", "training_table.parquet")
subprocess.run(
    [sys.executable, str(repo / "scripts" / "build_training_table.py"), "--config", str(config_path), "--output", str(table)],
    check=True,
)

run = {k: v for k, v in cfg.items() if k not in ("n_seeds", "ensemble_of")}
for k, m in enumerate(members):
    member = {**run, "seed": cfg["seed"] + k, "training_table": str(table)}
    path = m / "config.yaml"
    if (m / "crossfit").exists():
        if not path.exists() or yaml.safe_load(open(path)) != member:
            print(f"warning: {m} is trained already, with another config than {config_path} gives now", file=sys.stderr)
        continue
    (m / "slurm_logs").mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"# Written by scripts/sumstats_ensemble.sh from ../config.yaml, seed {cfg['seed']} + {k}: member {k}\n"
        f"# of the ensemble {exp_dir.name}. Edit ../config.yaml, not this file.\n"
        + yaml.safe_dump(member, sort_keys=False)
    )

if "ensemble_of" not in cfg:
    # appended, so the hand-written config keeps its comments
    with open(config_path, "a") as f:
        f.write(
            "\n# Written by scripts/sumstats_ensemble.sh: the members, whose mean score is this experiment's.\n"
            + yaml.safe_dump({"ensemble_of": [str(m) for m in members]}, sort_keys=False)
        )
PY
N=$("$PYTHON" -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['n_seeds'])" "$EXP_DIR/config.yaml")
jobs=()
for k in $(seq 0 $((N - 1))); do
    m=$EXP_DIR/seed$k
    if [[ -d $m/crossfit ]]; then
        echo "$m: has a crossfit, not submitted"
    elif [[ -n "${DRY_RUN:-}" ]]; then
        echo sbatch --chdir="$m" --export=ALL "$REPO/scripts/sumstats_crossfit_packed.sbatch" "$REPO"
        jobs+=("<seed$k job>")
    else
        job=$(sbatch --parsable --chdir="$m" --export=ALL "$REPO/scripts/sumstats_crossfit_packed.sbatch" "$REPO")
        echo "$m: job $job"
        jobs+=("${job%%;*}")
    fi
done

# the portable bundle, once every seed job is done
bundle=$EXP_DIR/perlof_model
if [[ -e $bundle ]]; then
    echo "$bundle exists, not written again"
else
    export_cmd=("$PYTHON" "$REPO/scripts/export_release.py" --ensemble "$EXP_DIR/config.yaml" --output "$bundle"
        --label "PERLoF $(basename "$EXP_DIR")")
    dependency=()
    if [[ ${#jobs[@]} -gt 0 ]]; then
        dependency=(--dependency="afterok:$(IFS=:; echo "${jobs[*]}")")
    fi
    ${DRY_RUN:+echo} sbatch "${dependency[@]}" --job-name=export_release --partition=highperformance \
        --ntasks=1 --cpus-per-task=2 --mem=16G --time=01:00:00 --chdir="$EXP_DIR" \
        --output="$EXP_DIR/export_release_%j.out" --export=ALL --wrap="$(printf '%q ' "${export_cmd[@]}")"
fi
echo "ensemble: $EXP_DIR (config.yaml; scores once the $N seed jobs are done, perlof_model after them)"
