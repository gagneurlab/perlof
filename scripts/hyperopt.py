"""The hyperparameter search of the PERLoF architecture (Optuna, TPE on val_pearson with the
calibration tolerances as constraints; the selection: the best worst rank over val_pearson, calibration, gene constraint).
What a trial is and what it is scored on: `perlof.hyperopt`. The search is defined by one config,
configs/hyperopt_perlof_leakyt.yaml: the base config (the released model's), the search space, the
feasibility tolerances, the selection rule and the sampler's seed.

    # once: the study dir, its training table, the coding SNVs of the gene-constraint genes, the
    # study, and trial 0 = the base config itself
    python scripts/hyperopt.py prepare --config configs/hyperopt_perlof_leakyt.yaml --study-dir STUDY

    # workers, one GPU each, until the study has n_trials trials (scripts/hyperopt_worker.sbatch)
    sbatch --array=0-3 scripts/hyperopt_worker.sbatch <repo> STUDY

    # the trials table, the trials kept at each step of the selection, the selected trial and its config
    python scripts/hyperopt.py summary --study-dir STUDY

(scripts/hyperopt_submit.sh submits all three to slurm.)

then train the selected config as any experiment: `scripts/sumstats_ensemble.sh` with
STUDY/selected_config.yaml as EXP_DIR/config.yaml.

Reproducibility: the study is an Optuna journal file (STUDY/study.journal) with every trial's
parameters, values and metrics. A worker's sampler is seeded with sampler.seed + its worker index,
so a single worker reproduces the search exactly; with several, which trial gets which suggestion
depends on the order the trials finish in (the trials themselves are still seeded).

A worker that was killed (time limit) leaves its trial RUNNING: `worker --fail-running`, run
when no other worker is, marks such trials failed and queues their parameters again.

Layout of STUDY:
    hyperopt.yaml, base_config.yaml     the hyperopt config and the base config, as run
    training_table.parquet              the training table (built from base_config's `data`)
    constraint_snvs.parquet             the coding SNVs of the gene-constraint genes
    study.journal                       the Optuna study
    trials/trial_<n>/seed<k>/           each seed's config.yaml and crossfit/full/ (checkpoint, logs)
    trials/trial_<n>/metrics.yaml       the trial's metrics
    trials/trial_<n>/val_units.parquet  per val unit, what its val_pearson and calibration are pooled from
    trials.parquet, trials.tsv          (summary) one row per trial
    selected_config.yaml                (summary) the selected trial's config, n_seeds as the base
"""

import argparse
import logging
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import optuna
import polars as pl
import yaml
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState

from perlof import hyperopt
from perlof.models import load_model
from perlof.release import fill_annotations, fill_missing, is_coding, missing_value_specs
from perlof.sumstats_data import annotation_columns, check_training_table, load_training_table, split_train_val

REPO_DIR = Path(__file__).resolve().parent.parent
CROSSFIT = REPO_DIR / "scripts" / "sumstats_crossfit.py"
BUILD_TABLE = REPO_DIR / "scripts" / "build_training_table.py"
VAL_FRAC = 0.3  # as sumstats_crossfit.py

logger = logging.getLogger("hyperopt")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s")


def _yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def _write_yaml(path, data, header=""):
    path.write_text(header + yaml.safe_dump(data, sort_keys=False))


def _storage(study_dir):
    path = study_dir / "study.journal"
    return JournalStorage(JournalFileBackend(str(path), lock_obj=JournalFileOpenLock(str(path))))


def _sampler(hcfg, worker=0):
    """A worker's sampler: multivariate TPE seeded with sampler.seed + the worker index; it reads
    the feasibility from the constraints `run_trial` sets."""
    s = hcfg["sampler"]
    return optuna.samplers.TPESampler(
        seed=s["seed"] + worker,
        n_startup_trials=s["n_startup_trials"],
        multivariate=True,
    )


def _load_study(study_dir, hcfg, worker=0):
    return optuna.load_study(study_name=hcfg["study_name"], storage=_storage(study_dir), sampler=_sampler(hcfg, worker))


# --------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------
def constraint_snvs(gcfg, training_table, anno_cols) -> pl.DataFrame:
    """The coding SNVs (`is_coding`) of `n_genes` genes drawn (seeded) from the genes with an s_het
    and annotated SNVs that are not in the training table; at most `max_snvs_per_gene` per gene (a
    seeded random subset), annotations filled as the release fills them. id, region, cls, shet and
    the model's annotation columns."""
    shet = (
        pl.read_csv(gcfg["shet_file"], separator="\t", columns=["ensg", "post_mean"])
        .rename({"ensg": "region", "post_mean": "shet"})
        .unique("region")
    )
    annotation = pl.scan_parquet(gcfg["annotation_file"])
    schema = annotation.collect_schema().names()
    training_genes = pl.read_parquet(training_table, columns=["region"])["region"].unique()
    annotated = annotation.select("region").unique().collect()["region"]
    candidates = (
        shet.filter(pl.col("region").is_in(annotated.implode()) & ~pl.col("region").is_in(training_genes.implode()))
        ["region"].sort().to_list()
    )
    rng = np.random.default_rng(gcfg["seed"])
    genes = sorted(rng.choice(candidates, size=min(gcfg["n_genes"], len(candidates)), replace=False).tolist())
    logger.info("Gene constraint: %d of %d candidate genes (s_het, annotated, not training genes)", len(genes), len(candidates))

    lf = annotation.filter(pl.col("region").is_in(genes)).filter(is_coding(schema))
    lf = fill_annotations(fill_missing(lf, missing_value_specs(training_table, anno_cols)), anno_cols)
    class_cols = [c for c in schema if c.startswith("consequence_") or c.startswith("loftee_")]
    snvs = (
        lf.select("id", "region", *sorted(set(anno_cols) | set(class_cols)))
        .with_columns(_h=pl.struct("id", "region").hash(seed=gcfg["seed"]))
        .sort("region", "_h")
        .group_by("region", maintain_order=True)
        .head(gcfg["max_snvs_per_gene"])
        .collect(engine="streaming")
    )
    snvs = snvs.with_columns(cls=hyperopt.constraint_class(snvs.columns)).join(shet, on="region")
    return snvs.select("id", "region", "cls", "shet", *anno_cols)


def import_trials(study, old_dir, hcfg, study_dir):
    """Adds to the (empty) `study` the complete trials of the study in `old_dir` whose parameters lie
    in this config's search space (e.g. those of the activations still searched), in the order of
    their old numbers (the old trial 0, the base config, stays 0), so that the sampler starts from
    them. Their metrics are the old ones with the calibration (mu, calibration_error and the
    constraints) recomputed from their val_units.parquet as `hyperopt.calibration` pools it now;
    their trial dirs are symlinks to the old ones (nothing is trained again). Each keeps its old
    study and number as user attrs imported_from / imported_number."""
    old_dir = old_dir.resolve()
    old_hcfg = _yaml(old_dir / "hyperopt.yaml")
    for key in ("base_config", "training_table", "n_seeds"):
        if old_hcfg.get(key) != hcfg.get(key):
            raise SystemExit(f"--import-from {old_dir}: its {key} {old_hcfg.get(key)!r} is not {hcfg.get(key)!r}")
    # never open the old journal in place (its lock writes next to it): a copy
    journal = study_dir / "import_source.journal"
    shutil.copy(old_dir / "study.journal", journal)
    old = optuna.load_study(
        study_name=old_hcfg["study_name"],
        storage=JournalStorage(JournalFileBackend(str(journal), lock_obj=JournalFileOpenLock(str(journal)))),
    )
    dists = hyperopt.distributions(hcfg["search_space"])
    (study_dir / "trials").mkdir(exist_ok=True)
    skipped = []
    for t in sorted(old.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)), key=lambda t: t.number):
        units_path = old_dir / "trials" / f"trial_{t.number:04d}" / "val_units.parquet"
        if not hyperopt.in_space(t.params, hcfg["search_space"]) or "metrics" not in t.user_attrs or not units_path.exists():
            skipped.append(t.number)
            continue
        metrics = dict(t.user_attrs["metrics"])
        metrics.update(hyperopt.calibration_from_unit_stats(pl.read_parquet(units_path)))
        metrics["calibration_error"] = hyperopt.calibration_error(metrics)
        constraints = hyperopt.constraint_values(metrics, hcfg["feasibility"])
        frozen = optuna.trial.create_trial(
            params=t.params, distributions=dists, value=t.value,
            user_attrs={**t.user_attrs, "metrics": _plain(metrics), "constraints": constraints,
                        "imported_from": str(old_dir), "imported_number": t.number},
        )
        for name, value in constraints.items():
            frozen.set_constraint(name, value)
        study.add_trial(frozen)
        number = len(study.trials) - 1
        link = study_dir / "trials" / f"trial_{number:04d}"
        if not link.exists():
            link.symlink_to(old_dir / "trials" / f"trial_{t.number:04d}", target_is_directory=True)
    journal.unlink()
    logger.info("Imported %d trials of %s (old numbers %s); skipped %d (outside the search space, or incomplete)",
                len(study.trials), old_dir, [t.user_attrs["imported_number"] for t in study.trials], len(skipped))


def cmd_prepare(args):
    study_dir = args.study_dir.resolve()
    study_dir.mkdir(parents=True, exist_ok=True)
    hcfg = _yaml(args.config)
    base_path = (REPO_DIR / hcfg["base_config"]) if not Path(hcfg["base_config"]).is_absolute() else Path(hcfg["base_config"])
    base = {k: v for k, v in _yaml(base_path).items() if k not in ("ensemble_of",)}
    shutil.copy(args.config, study_dir / "hyperopt.yaml")
    shutil.copy(base_path, study_dir / "base_config.yaml")

    # every point of the space must build a config; trial 0 is the base config
    params0 = hyperopt.base_params(base, hcfg["search_space"])
    logger.info("Trial 0 (the base config): %s", params0)

    table = study_dir / "training_table.parquet"
    if hcfg.get("training_table"):
        table = Path(hcfg["training_table"])
        logger.info("Using the training table %s", table)
    else:
        subprocess.run([sys.executable, str(BUILD_TABLE), "--config", str(base_path), "--output", str(table)], check=True)
    check_training_table({**base, "training_table": str(table)})

    snv_path = study_dir / "constraint_snvs.parquet"
    if args.import_from and not snv_path.exists():
        # the imported trials' shet_abs_rho is on the old study's genes: the same genes, as the same config draws them
        old_hcfg = _yaml(args.import_from / "hyperopt.yaml")
        if old_hcfg["constraint_genes"] != hcfg["constraint_genes"]:
            raise SystemExit(f"--import-from {args.import_from}: other constraint_genes than {args.config}")
        shutil.copy(args.import_from / "constraint_snvs.parquet", snv_path)
        logger.info("Copied %s from %s", snv_path.name, args.import_from)
    if not snv_path.exists():
        snvs = constraint_snvs(hcfg["constraint_genes"], table, annotation_columns(table))
        snvs.write_parquet(snv_path)
        logger.info("Wrote %s: %d SNVs of %d genes", snv_path, snvs.height, snvs["region"].n_unique())

    _write_yaml(study_dir / "paths.yaml", {"training_table": str(table), "constraint_snvs": str(snv_path)})
    study = optuna.create_study(
        study_name=hcfg["study_name"],
        storage=_storage(study_dir),
        sampler=_sampler(hcfg),
        direction=hyperopt.DIRECTION,
        load_if_exists=True,
    )
    if len(study.directions) != 1:
        raise SystemExit(f"{study_dir} holds a study of {len(study.directions)} objectives (an earlier version): use a new study dir")
    study.set_metric_names([hyperopt.OBJECTIVE])
    if not study.trials:
        if args.import_from:
            import_trials(study, args.import_from, hcfg, study_dir)
        if not any(t.user_attrs.get("base_config") for t in study.trials):
            study.enqueue_trial(params0, user_attrs={"base_config": True})
    logger.info("Study %s in %s: %d trials", hcfg["study_name"], study_dir, len(study.trials))


# --------------------------------------------------------------------------
# worker
# --------------------------------------------------------------------------
def train_seeds(config, trial_dir, n_seeds, table, python):
    """Train the `full` model of `config` for seeds config.seed + 0 .. n_seeds − 1 in parallel (one
    process each, as sumstats_crossfit_packed.sbatch); the seed dirs."""
    seed_dirs, procs = [], []
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "POLARS_MAX_THREADS": "2",
           "PYTHONPATH": f"{REPO_DIR / 'src'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    for k in range(n_seeds):
        seed_dir = trial_dir / f"seed{k}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        member = {**config, "seed": config["seed"] + k, "training_table": str(table)}
        member.pop("n_seeds", None)
        _write_yaml(seed_dir / "config.yaml", member, f"# Written by scripts/hyperopt.py: seed {k} of {trial_dir.name}\n")
        log = open(seed_dir / "train.log", "w")
        procs.append((subprocess.Popen(
            [python, str(CROSSFIT), "--config", str(seed_dir / "config.yaml"), "--exp-dir", str(seed_dir), "--train", "full"],
            stdout=log, stderr=subprocess.STDOUT, env=env,
        ), log))
        seed_dirs.append(seed_dir)
    failed = []
    for (proc, log), seed_dir in zip(procs, seed_dirs):
        if proc.wait() != 0:
            failed.append(str(seed_dir / "train.log"))
        log.close()
    if failed:
        raise RuntimeError(f"training failed, see {failed}")
    return seed_dirs


def evaluate(seed_dirs, val_df, snvs, min_anchor_variants=10):
    """The trial's metrics: the ensemble's (the mean φ of the seeds) val metrics, calibration and gene
    constraint, and each seed's val metrics (seed<k>/val_pearson, ...); and the ensemble's
    `hyperopt.unit_stats`."""
    val_phi, snv_phi, metrics = [], [], {}
    for k, seed_dir in enumerate(seed_dirs):
        model = load_model(seed_dir / "crossfit" / "full" / "best_model.ckpt")
        val_phi.append(hyperopt.phi(model, val_df))
        snv_phi.append(hyperopt.phi(model, snvs))
        metrics.update({f"seed{k}/{name}": v for name, v in hyperopt.val_metrics(val_df, val_phi[-1]).items()})
    val_score, snv_score = np.mean(val_phi, axis=0), np.mean(snv_phi, axis=0)
    metrics.update(hyperopt.val_metrics(val_df, val_score))
    metrics.update(hyperopt.calibration(val_df, val_score, min_anchor_variants))
    metrics["calibration_error"] = hyperopt.calibration_error(metrics)
    metrics.update(hyperopt.constraint_rho(snvs, snv_score))
    metrics["shet_abs_rho"] = abs(metrics[f"rho/{hyperopt.ALL_CODING}"])
    metrics["val_score_sd"] = float(np.std(val_score))
    return metrics, hyperopt.unit_stats(val_df, val_score, min_anchor_variants)


def _wandb_log(hcfg, trial, metrics):
    if not hcfg.get("wandb"):
        return
    try:
        import wandb

        run = wandb.init(**hcfg["wandb"], group=hcfg["study_name"], name=f"trial_{trial.number:04d}",
                         config=trial.params, reinit=True)
        run.log({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        run.finish()
    except Exception as e:  # logging must not fail the trial
        logger.warning("wandb logging failed: %s", e)


def _plain(metrics):
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in metrics.items()}


def run_trial(trial, hcfg, base, study_dir, paths, data, python):
    overrides = hyperopt.suggest(trial, hcfg["search_space"])
    trial.set_user_attr("overrides", overrides)
    config = hyperopt.apply(base, overrides)
    trial_dir = study_dir / "trials" / f"trial_{trial.number:04d}"
    if os.environ.get("SLURM_JOB_ID"):
        trial.set_user_attr("slurm_job", os.environ["SLURM_JOB_ID"])
    logger.info("Trial %d: %s", trial.number, overrides)
    seed_dirs = train_seeds(config, trial_dir, hcfg["n_seeds"], paths["training_table"], python)
    metrics, stats = evaluate(seed_dirs, data["val"], data["snvs"], hcfg["feasibility"].get("min_anchor_variants", 10))
    constraints = hyperopt.constraint_values(metrics, hcfg["feasibility"])
    stats.write_parquet(trial_dir / "val_units.parquet")
    _write_yaml(trial_dir / "metrics.yaml", {"metrics": _plain(metrics), "constraints": _plain(constraints)})
    trial.set_user_attr("metrics", _plain(metrics))
    trial.set_user_attr("constraints", constraints)
    for name, value in constraints.items():  # the sampler's feasibility: every value <= 0
        trial.set_constraint(name, value)
    _wandb_log(hcfg, trial, {**metrics, **{f"constraint/{k}": v for k, v in constraints.items()}})
    return metrics[hyperopt.OBJECTIVE]


def cmd_worker(args):
    study_dir = args.study_dir.resolve()
    hcfg = _yaml(study_dir / "hyperopt.yaml")
    base = {k: v for k, v in _yaml(study_dir / "base_config.yaml").items() if k not in ("ensemble_of",)}
    paths = _yaml(study_dir / "paths.yaml")
    worker = args.worker if args.worker is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    study = _load_study(study_dir, hcfg, worker)

    if args.fail_running:
        for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
            logger.warning("Trial %d was left running: failed, its parameters queued again", t.number)
            study._storage.set_trial_state_values(t._trial_id, TrialState.FAIL)
            study.enqueue_trial(t.params, user_attrs={"retry_of": t.number})

    df, _ = load_training_table(paths["training_table"])
    val_units = split_train_val(df, VAL_FRAC)["val"]
    data = {
        "val": df.filter(pl.col("unit").is_in(val_units)),
        "snvs": pl.read_parquet(paths["constraint_snvs"]),
    }
    n_trials = args.n_trials or hcfg["n_trials"]
    while len(study.trials) < n_trials:
        trial = study.ask()
        try:
            value = run_trial(trial, hcfg, base, study_dir, paths, data, args.python)
        except Exception:
            logger.exception("Trial %d failed", trial.number)
            study.tell(trial, state=TrialState.FAIL)
            continue
        if not math.isfinite(value):
            logger.error("Trial %d: %s is %s", trial.number, hyperopt.OBJECTIVE, value)
            study.tell(trial, state=TrialState.FAIL)
            continue
        study.tell(trial, value)
        logger.info("Trial %d: %s", trial.number, {k: trial.user_attrs["metrics"][k] for k in hyperopt.RANKING}
                    | {"constraints": trial.user_attrs["constraints"]})
    logger.info("The study has %d trials", len(study.trials))


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------
def cmd_summary(args):
    study_dir = args.study_dir.resolve()
    hcfg = _yaml(study_dir / "hyperopt.yaml")
    base = {k: v for k, v in _yaml(study_dir / "base_config.yaml").items() if k not in ("ensemble_of",)}
    study = _load_study(study_dir, hcfg)
    rows = []
    for t in study.trials:
        constraints = t.user_attrs.get("constraints", {})
        row = {
            "number": t.number,
            "state": t.state.name,
            "feasible": t.state == TrialState.COMPLETE and bool(constraints) and all(v <= 0 for v in constraints.values()),
            "imported_number": t.user_attrs.get("imported_number"),  # its number in the study it was imported from
            **{f"param/{k}": v for k, v in t.params.items()},
            **{f"constraint/{k}": v for k, v in constraints.items()},
            **{k: v for k, v in t.user_attrs.get("metrics", {}).items()},
        }
        rows.append(row)
    trials = pl.DataFrame(rows, infer_schema_length=None)
    trials.write_parquet(study_dir / "trials.parquet")
    trials.write_csv(study_dir / "trials.tsv", separator="\t")
    complete = [r for r in rows if r["state"] == "COMPLETE"]
    logger.info("%d trials: %s", len(rows), trials.group_by("state").len().rows())
    logger.info("Feasible: %d of %d complete trials", sum(r["feasible"] for r in complete), len(complete))

    sel = {"rule": "worst_rank", "n_boot": 2000, "alpha": 0.05, "seed": 0, **(hcfg.get("selection") or {})}
    stats = {}
    for r in complete:
        path = study_dir / "trials" / f"trial_{r['number']:04d}" / "val_units.parquet"
        if r["feasible"] and not path.exists():
            logger.warning("Trial %d has no %s: left out of the selection", r["number"], path.name)
            r["feasible"] = False
        elif r["feasible"]:
            stats[r["number"]] = pl.read_parquet(path)
    chosen, kept = hyperopt.select(complete, stats, **sel)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250):
        cols = ["number", *hyperopt.RANKING, "val_mse", *[c for c in trials.columns if c.startswith("mu/")]]
        if sel["rule"] == "worst_rank":
            table = hyperopt.worst_rank_table(complete)
            print(f"Feasible trials by worst rank ({table.height}; the first is selected):")
            print(table.join(trials.select(c for c in ["number", "imported_number", "val_mse"] if c in trials.columns),
                             on="number", how="left", maintain_order="left").head(20))
        else:
            for metric, numbers in kept.items():
                print(f"Kept by {metric} ({len(numbers)}):")
                print(trials.filter(pl.col("number").is_in(numbers)).sort(metric, descending=hyperopt.RANKING[metric] == "maximize")
                      .select(c for c in cols if c in trials.columns))
    if chosen is None:
        logger.warning("No feasible trial: nothing selected")
        return
    t = study.trials[chosen["number"]]
    config = hyperopt.apply(base, t.user_attrs["overrides"])
    header = (
        f"# Selected by scripts/hyperopt.py summary from {study_dir}: trial {t.number}\n"
        f"# ({', '.join(f'{k} = {chosen[k]:.4g}' for k in hyperopt.RANKING)}); the base config\n"
        f"# {hcfg['base_config']} with {t.user_attrs['overrides']}\n"
    )
    _write_yaml(study_dir / "selected_config.yaml", config, header)
    logger.info("Selected trial %d: %s -> %s", t.number, t.user_attrs["overrides"], study_dir / "selected_config.yaml")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--config", type=Path, required=True, help="the hyperopt config")
    p.add_argument("--study-dir", type=Path, required=True)
    p.add_argument("--import-from", type=Path, default=None,
                   help="a study dir: start a new study from its complete trials that lie in this search space")
    p.set_defaults(func=cmd_prepare)
    p = sub.add_parser("worker")
    p.add_argument("--study-dir", type=Path, required=True)
    p.add_argument("--n-trials", type=int, default=None, help="stop at this many trials (default: the config's n_trials)")
    p.add_argument("--worker", type=int, default=None, help="worker index, seeds the sampler (default: SLURM_ARRAY_TASK_ID or 0)")
    p.add_argument("--fail-running", action="store_true", help="fail the trials left RUNNING and queue them again")
    p.add_argument("--python", default=sys.executable, help="interpreter of the training processes")
    p.set_defaults(func=cmd_worker)
    p = sub.add_parser("summary")
    p.add_argument("--study-dir", type=Path, required=True)
    p.set_defaults(func=cmd_summary)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
