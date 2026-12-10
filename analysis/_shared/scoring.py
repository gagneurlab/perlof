"""PERLoF scores for the benchmark notebooks, via ``sumstats_crossfit.py --apply``.

Every (id, region) is scored by a model of the crossfit experiment that has not seen it: its
held-out fold model if it is in the training data, the full model otherwise.
"""

import os
import subprocess
import sys
from pathlib import Path

import polars as pl

CROSSFIT = Path(__file__).resolve().parents[2] / "scripts" / "sumstats_crossfit.py"


def model_inputs(exp_dir):
    """The annotations the models of a crossfit experiment (or of the first member of an
    ensemble, `ensemble_of`) take, from the full model's checkpoint."""
    import torch  # only when scoring: the figure notebooks import this module without torch

    from perlof.paths import load_yaml

    config = load_yaml(f"{exp_dir}/config.yaml")  # ${PERLOF_DATA} -> the data root
    crossfit = Path(config["ensemble_of"][0] if config.get("ensemble_of") else exp_dir) / "crossfit"
    ckpt = torch.load(crossfit / "full" / "best_model.ckpt", map_location="cpu", weights_only=False)
    return list(ckpt["hyper_parameters"]["annotations"])


def missing_inputs(exp_dir, variant_file):
    """The experiment's model inputs that `variant_file` lacks."""
    inputs = model_inputs(exp_dir)
    columns = pl.scan_parquet(variant_file).collect_schema().names()
    return [a for a in inputs if a not in columns]


def score_variants(exp_dir, variant_file, output, rerun=False):
    """--apply output (id, region, score, model, ...) for every (id, region) of `variant_file`.

    Scores only if `output` doesn't exist yet (or `rerun`); `variant_file` needs unique
    (id, region) and the raw annotation columns the models were trained on. Missing
    `consequence_*` columns are added as 0: the annotation pipeline only makes a dummy
    for consequences that occur in the variant set, so a missing one means no variant
    has it. Any other missing input is an error.
    """
    if rerun or not os.path.exists(output):
        missing = missing_inputs(exp_dir, variant_file)
        not_consequence = [a for a in missing if not a.startswith("consequence_")]
        if not_consequence:
            raise ValueError(f"{variant_file} lacks inputs of {exp_dir}: {not_consequence}")
        patched = None
        if missing:
            print(f"{variant_file} has none of these consequences, set to 0: {missing}")
            patched = Path(output).with_name(f".{Path(output).stem}_input.parquet")
            pl.scan_parquet(variant_file).with_columns(
                pl.lit(0, dtype=pl.Int8).alias(a) for a in missing
            ).sink_parquet(patched)
        try:
            run = subprocess.run(
                [sys.executable, str(CROSSFIT), "--apply", str(patched or variant_file),
                 "--exp-dir", str(exp_dir), "--config", f"{exp_dir}/config.yaml", "--output", str(output)],
                capture_output=True, text=True,
                # our own checkpoints; torch >= 2.6 would otherwise refuse the numpy scalars in them.
                # PYTHONPATH: the script needs this repo's perlof, whatever copy
                # of the package the calling environment has installed
                env={**os.environ, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
                     "PYTHONPATH": os.pathsep.join(filter(None, [str(CROSSFIT.parent.parent / "src"), os.environ.get("PYTHONPATH")]))},
            )
        finally:
            if patched is not None:
                patched.unlink(missing_ok=True)
        # the script logs to stderr; show it in the notebook, not only in the server's terminal
        print(run.stderr[-5000:])
        run.check_returncode()
    return pl.read_parquet(output)
