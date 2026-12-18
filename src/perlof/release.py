"""The released PERLoF model as a portable bundle, and scoring new variants with it.

    perlof-predict --annotations variants.parquet --output scores.parquet   # the released model, from Hugging Face
    perlof-predict --model perlof_model --annotations variants.parquet --output scores.parquet

A bundle is a directory that needs nothing else: no training data, no config, no paths of the
cluster it was trained on.

    perlof_model/
      manifest.yaml          format, the annotation columns in order, seeds, models, checksums
      routing.parquet        id, region, fold of every training variant
      seed0/{fold0..fold4,full}.ckpt   ... seed3/

Every checkpoint holds only what scoring needs: the hyperparameters (the annotation list, the
annotation scaling fitted on its training variants, the score signs and ranges) and the weights,
all plain types, so it loads with `torch.load(weights_only=True)`. The units' pLoF anchors are left
out: they enter the training loss, not the score.

Routing (`route`): every variant is scored by a model that has seen neither its gene nor, where
possible, its variant id. A variant of a training gene by the fold model that held out that gene;
a variant of another gene whose id is a training variant by a fold model that held out that id;
everything else by the `full` model, trained on all genes. The score is the mean over the seeds;
column `model` says which model of each seed scored it. Routing is always on, so a released
score is never fitted to its own training data: the bundle ships every model it needs (all folds and
the full model of every seed).

Coding variants only: PERLoF is trained on coding variants (missense, synonymous, pLoF) and reads
every variant as one, so its scores of UTR, intronic or non-coding-transcript variants mean
nothing. `CODING_COLUMNS` defines the coding rows; `score` warns about the others and drops them
with `coding_only`.

Where the bundle comes from (`resolve_bundle`): a local directory, or a Hugging Face model repo
`owner/name[@revision]` (also `hf://owner/name[@revision]`), downloaded once into the Hugging Face
cache. The default is the released model, `DEFAULT_MODEL`.

`export` writes a bundle from crossfit experiments (scripts/export_release.py);
`scripts/sumstats_crossfit.py --apply` routes with the same `route`.
"""

import argparse
import datetime
import hashlib
import logging
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

from perlof.models import _current_hparams, load_model, model_from_checkpoint, score_variants
from perlof.sumstats_data import smart_standardize
from perlof.vep_benchmarks import CODING_COLUMNS  # re-exported

logger = logging.getLogger(__name__)

FORMAT = "perlof-model/1"
# the released bundle on Hugging Face; pin a revision with `@<tag or commit>`
DEFAULT_MODEL = "slondhe/PERLoF"
HF_REPO = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*")
FULL = "full"
KEY = ["id", "region"]
# the output columns, as those of `sumstats_crossfit.py --apply`
OUTPUT_COLUMNS = ["id", "region", "score", "model", "is_training_row", "in_training_gene", "id_in_training_data"]
CHUNK_SIZE = 1_000_000
# a member collapsed in training (`collapse`): φ varies less than this (SD) over its training variants (a healthy
# one: ~0.3), or for more than this share of them the last head layer is flat (`head_dead_fraction`; a healthy
# one: <= 0.1, a collapsed tanh head 1, also where the free part still spreads φ to an SD of ~0.12)
MIN_PHI_SD = 0.05
MAX_HEAD_DEAD = 0.5


def model_names(n_folds):
    return [f"fold{k}" for k in range(n_folds)] + [FULL]


# --------------------------------------------------------------------------
# routing
# --------------------------------------------------------------------------
def route(keys, rows):
    """Which model scores each (id, region) of `keys`: one that has seen neither the gene
    nor, where possible, the variant id. `rows` are the training variants (id, region, fold).

    * region is a training gene -> the fold that held out that gene, for every variant
      of it, in the training table or not (e.g. above the allele-count threshold). That
      fold also dropped the gene's training ids under every other gene (`drop_heldout`).
    * region is not a training gene, but the id is in the training table under some
      gene -> the lowest fold that held out one of its genes; any such fold has dropped
      all copies of the id.
    * everything else -> the full model, which has seen neither.

    The one case no model covers: a variant of training gene A that is not a training
    row of A, but is one of another gene B in a different fold. A's fold still wins
    (never seen the gene), but it has trained on the id through B; these rows are
    counted in the log.
    """
    gene_fold = rows.select("region", pl.col("fold").alias("gene_fold")).unique()
    by_id = rows.group_by("id").agg(pl.col("fold").min().alias("id_fold"))
    routed = (
        # maintain_order: `score` matches the routed rows to its chunk by position
        keys.join(rows, on=["id", "region"], how="left", validate="1:1", maintain_order="left")
        .join(gene_fold, on="region", how="left", validate="m:1", maintain_order="left")
        .join(by_id, on="id", how="left", validate="m:1", maintain_order="left")
        .with_columns(
            is_training_row=pl.col("fold").is_not_null(),
            in_training_gene=pl.col("gene_fold").is_not_null(),
            id_in_training_data=pl.col("id_fold").is_not_null(),
            model=pl.when(pl.col("gene_fold").is_not_null() | pl.col("id_fold").is_not_null())
            .then(pl.lit("fold") + pl.coalesce("gene_fold", "id_fold").cast(pl.String))
            .otherwise(pl.lit(FULL)),
        )
    )
    # fold k trained on an id unless one of the id's training genes is in fold k
    id_seen = (
        routed.filter(pl.col("in_training_gene") & ~pl.col("is_training_row"))
        .select("id", "region", "gene_fold")
        .join(rows.select("id", "fold"), on="id")
        .group_by("id", "region")
        .agg((pl.col("fold") != pl.col("gene_fold")).all().alias("id_seen"))
        .filter("id_seen")
    )
    if id_seen.height:
        logger.warning(
            "%d rows of a training gene are training rows of another gene in a "
            "different fold: their gene's fold model has trained on the variant id",
            id_seen.height,
        )
    return routed.drop("fold", "gene_fold", "id_fold")


def fill_annotations(annotations: pl.LazyFrame, anno_cols, source="the annotations") -> pl.LazyFrame:
    """`annotations` with the consequence one-hots it lacks (no variant has that consequence) as 0.
    A null or NaN in an annotation column is an error: a missing score has the annotation pipeline's
    fill value and its `_is_na` flag (`fill_missing` writes them), never a 0. So is any other
    missing column."""
    present = set(annotations.collect_schema().names())
    absent = [c for c in anno_cols if c not in present and c.startswith("consequence_")]
    if absent:
        logger.warning("Filling absent consequence columns with 0: %s", absent)
        annotations = annotations.with_columns(pl.lit(0, dtype=pl.Float32).alias(c) for c in absent)
    schema = annotations.collect_schema()
    missing = [c for c in [*KEY, *anno_cols] if c not in schema.names()]
    if missing:
        raise ValueError(f"{source} lacks {len(missing)} column(s) the model needs: {missing}")
    n_missing = annotations.select(
        (pl.col(c).is_null() | pl.col(c).is_nan()).sum() if schema[c].is_float() else pl.col(c).null_count()
        for c in anno_cols
    ).collect().row(0, named=True)
    n_missing = {c: n for c, n in n_missing.items() if n}
    if n_missing:
        raise ValueError(
            f"{source} has nulls or NaNs in {len(n_missing)} annotation column(s) (counts: {n_missing}); "
            "a missing score needs the annotation pipeline's fill value and its _is_na flag"
        )
    return annotations


def is_coding(columns) -> pl.Expr:
    """True for the coding rows (`CODING_COLUMNS`) of a frame with `columns`."""
    present = [c for c in CODING_COLUMNS if c in columns]
    if not present:
        raise ValueError(f"none of the coding consequence columns {CODING_COLUMNS} is present")
    return pl.any_horizontal([pl.col(c).cast(pl.Float64).fill_null(0) == 1 for c in present])


def missing_value_specs(training_table, anno_cols) -> dict:
    """{flag: {"columns": [...], "fill": [...]}} for every `<name>_is_na` flag among `anno_cols`:
    the columns it flags (`<name>`, or the `<name>_*` columns when there is no `<name>`, as
    loftee2_is_na for loftee2_relaxed / loftee2_strict) and the one value each holds where the flag
    is set in the training table, the annotation pipeline's fill value."""
    table = pl.read_parquet(training_table, columns=list(anno_cols))
    specs = {}
    for flag in [c for c in anno_cols if c.endswith("_is_na")]:
        name = flag.removesuffix("_is_na")
        columns = [name] if name in anno_cols else [c for c in anno_cols if c.startswith(f"{name}_") and c != flag]
        flagged = table.filter(pl.col(flag) == 1)
        fills = []
        for c in columns:
            values = flagged[c].unique().to_list() if flagged.height else []
            if len(values) > 1:
                raise ValueError(f"{c} holds {len(values)} values where {flag} is set, not one fill value")
            # never missing in the training data: the pipeline's fill is unknown, 0 as for the others
            fills.append(float(values[0]) if values else 0.0)
        specs[flag] = {"columns": columns, "fill": fills}
    return specs


def fill_missing(annotations: pl.LazyFrame, specs) -> pl.LazyFrame:
    """Nulls in the flagged columns of `specs` (`missing_value_specs`) as the annotation pipeline
    writes them: the column's fill value, and its `_is_na` flag set (made if absent). Rows without
    nulls keep their flags, so an already filled file is unchanged."""
    names = set(annotations.collect_schema().names())
    exprs = []
    for flag, spec in specs.items():
        columns = [c for c in spec["columns"] if c in names]
        if not columns:
            continue
        any_null = pl.any_horizontal([pl.col(c).is_null() for c in columns])
        old = pl.col(flag).cast(pl.Int8) if flag in names else pl.lit(0, dtype=pl.Int8)
        exprs.append(pl.when(any_null).then(pl.lit(1, dtype=pl.Int8)).otherwise(old).alias(flag))
        exprs += [pl.col(c).fill_null(fill) for c, fill in zip(spec["columns"], spec["fill"]) if c in names]
    return annotations.with_columns(exprs) if exprs else annotations


# --------------------------------------------------------------------------
# the bundle
# --------------------------------------------------------------------------
def _plain(x):
    """`x` with numpy scalars as Python numbers and tuples as lists, for weights_only loading."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def slim_checkpoint(checkpoint) -> dict:
    """A training checkpoint reduced to what scoring needs: {"hyper_parameters", "state_dict"},
    the options the model has dropped removed, plain types only, and no units (n_genes 0, no
    anchors β1, no per-unit bias)."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hparams = _plain(_current_hparams(ckpt["hyper_parameters"]))
    hparams["n_genes"] = 0
    state = {k: v for k, v in ckpt["state_dict"].items() if k not in ("b_j", "beta1")}
    state["beta1"] = torch.zeros(0)
    return {"format": FORMAT, "hyper_parameters": hparams, "state_dict": state}


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _routing_rows(crossfit_dir):
    return (
        pl.read_parquet(Path(crossfit_dir) / "training_variant_scores.parquet", columns=["id", "region", "fold"])
        .unique()
        .sort("region", "id")
    )


def collapse(model, x_raw: np.ndarray) -> dict:
    """phi_sd, head_dead (`head_dead_fraction`) of `model` over raw annotations [V, A] (its training variants), and
    collapsed: phi_sd < MIN_PHI_SD or head_dead > MAX_HEAD_DEAD."""
    cols = list(model.hparams.annotations)
    x, _ = smart_standardize(x_raw, cols, model.hparams.annotation_standardize_dict)
    a = torch.tensor(x, dtype=torch.float32, device=next(model.parameters()).device)
    with torch.no_grad():
        sd = float(score_variants(model, a).std())
    dead = model.head_dead_fraction(a) if hasattr(model, "head_dead_fraction") else 0.0
    return {"phi_sd": sd, "head_dead": dead, "collapsed": sd < MIN_PHI_SD or dead > MAX_HEAD_DEAD}


def training_annotations(training_table, cols) -> np.ndarray:
    """The raw annotations `cols` of the training table's rows, NaN as 0 (for `collapse`)."""
    return np.nan_to_num(pl.read_parquet(training_table, columns=list(cols)).to_numpy().astype(np.float64))


def export(members, output, training_table, name="crossfit", label="PERLoF", check_collapse=True) -> Path:
    """Write the bundle of an ensemble to `output` (a new directory): `members` are its crossfit
    experiments (each with <member>/<name>/{fold0..,full}/best_model.ckpt and
    training_variant_scores.parquet), trained on `training_table` with different seeds. Each
    slimmed checkpoint is checked to score as its original and, with `check_collapse`, not to have
    collapsed in training (`collapse`). The manifest records the annotation
    pipeline's fill values (`missing_value_specs`), so that `score` can fill nulls as it does."""
    members, output = [Path(m) for m in members], Path(output)
    if output.exists():
        raise FileExistsError(f"{output} exists")
    rows = _routing_rows(members[0] / name)
    for m in members[1:]:
        if not _routing_rows(m / name).equals(rows):
            raise ValueError(f"{m}: other training variants or folds than {members[0]}")
    names = model_names(int(rows["fold"].max()) + 1)
    output.mkdir(parents=True)
    # a refused member (e.g. collapsed) leaves no partial bundle behind, which would look like one to load
    try:
        rows.write_parquet(output / "routing.parquet")
        annotations, seeds, train_raw = None, [], None
        for k, member in enumerate(members):
            seed = f"seed{k}"
            (output / seed).mkdir()
            seeds.append({"name": seed, "source": member.name})
            for model_name in names:
                original = member / name / model_name / "best_model.ckpt"
                slim = slim_checkpoint(original)
                cols = slim["hyper_parameters"]["annotations"]
                if annotations is None:
                    annotations = list(cols)
                elif list(cols) != annotations:
                    raise ValueError(f"{original}: other annotations than the other models")
                path = output / seed / f"{model_name}.ckpt"
                torch.save(slim, path)
                # standardised-scale random annotations
                x = torch.randn(2000, len(cols), generator=torch.Generator().manual_seed(0))
                with torch.no_grad():
                    a = score_variants(load_model(original), x)
                    b = score_variants(model_from_checkpoint(torch.load(path, weights_only=True), path), x)
                if not torch.equal(a, b):
                    raise AssertionError(f"{path} scores differently from {original}")
                if check_collapse:
                    if train_raw is None:
                        train_raw = training_annotations(training_table, cols)
                    c = collapse(load_model(original), train_raw)
                    if c["collapsed"]:
                        raise AssertionError(
                            f"{original}: collapsed in training (φ SD {c['phi_sd']:.3g} over the training variants, last "
                            f"head layer flat for {c['head_dead']:.0%} of them); leave this member out "
                            "or train it again with another seed"
                        )
        files = sorted(p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file())
        manifest = {
            "format": FORMAT,
            "label": label,
            "created": datetime.date.today().isoformat(),
            "annotations": annotations,
            "n_folds": len(names) - 1,
            "models": names,
            "seeds": seeds,
            "n_training_variants": rows.height,
            "missing_values": missing_value_specs(training_table, annotations),
            "files": {f: _sha256(output / f) for f in files},
        }
        with open(output / "manifest.yaml", "w") as f:
            yaml.safe_dump(manifest, f, sort_keys=False)
        logger.info("Wrote %s: %d seeds x %d models, %d training variants", output, len(seeds), len(names), rows.height)
        return output
    except BaseException:
        shutil.rmtree(output, ignore_errors=True)
        raise


@dataclass
class Bundle:
    path: Path
    manifest: dict
    # {seed: {model name: model}}
    models: dict
    # id, region, fold of the training variants
    rows: pl.DataFrame

    @property
    def annotations(self) -> list:
        return list(self.manifest["annotations"])


def parse_hf_spec(spec: str):
    """`(repo_id, revision)` of a Hugging Face spec `[hf://]owner/name[@revision]`, else None."""
    repo, at, revision = str(spec).removeprefix("hf://").partition("@")
    if not HF_REPO.fullmatch(repo) or (at and not revision):
        return None
    return repo, revision or None


def resolve_bundle(spec=DEFAULT_MODEL) -> Path:
    """The local directory of the bundle `spec`: a directory as it is, or a Hugging Face model repo
    `[hf://]owner/name[@revision]` downloaded into (or found in) the Hugging Face cache."""
    path = Path(spec)
    if not str(spec).startswith("hf://") and path.is_dir():
        return path
    hf = parse_hf_spec(spec)
    if hf is None:
        raise FileNotFoundError(f"{spec}: neither a bundle directory nor a Hugging Face repo (owner/name[@revision])")
    repo_id, revision = hf
    from huggingface_hub import snapshot_download

    logger.info("Model %s%s from Hugging Face", repo_id, f"@{revision}" if revision else "")
    return Path(snapshot_download(repo_id=repo_id, revision=revision, repo_type="model"))


def load_bundle(path=DEFAULT_MODEL, device=None, check=True) -> Bundle:
    """The bundle at `path` (a directory or a Hugging Face repo, `resolve_bundle`), its models on
    `device` (default: the GPU if there is one) in eval mode. With `check`, every file's checksum is
    compared with the manifest's."""
    path = resolve_bundle(path)
    with open(path / "manifest.yaml") as f:
        manifest = yaml.safe_load(f)
    if manifest.get("format") != FORMAT:
        raise ValueError(f"{path}: format {manifest.get('format')!r}, not {FORMAT!r}")
    if check:
        bad = [f for f, digest in manifest["files"].items() if _sha256(path / f) != digest]
        if bad:
            raise ValueError(f"{path}: files that do not match the manifest's checksums: {bad}")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models = {}
    for seed in manifest["seeds"]:
        models[seed["name"]] = {}
        for name in manifest["models"]:
            ckpt_path = path / seed["name"] / f"{name}.ckpt"
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            models[seed["name"]][name] = model_from_checkpoint(ckpt, ckpt_path).to(device)
    rows = pl.read_parquet(path / "routing.parquet")
    return Bundle(path=path, manifest=manifest, models=models, rows=rows)


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def _scan(annotations) -> pl.LazyFrame:
    if isinstance(annotations, pl.LazyFrame):
        return annotations
    if isinstance(annotations, pl.DataFrame):
        return annotations.lazy()
    path = Path(annotations)
    if path.suffix in (".csv", ".tsv") or path.name.endswith((".csv.gz", ".tsv.gz")):
        return pl.scan_csv(path, separator="\t" if ".tsv" in path.name else ",")
    return pl.scan_parquet(path)


def _phi(model, x_raw: np.ndarray) -> np.ndarray:
    """φ of `model` for raw annotations [V, A] (scaled with the model's own factors), float32."""
    cols = list(model.hparams.annotations)
    x, _ = smart_standardize(x_raw, cols, model.hparams.annotation_standardize_dict)
    device = next(model.parameters()).device
    with torch.no_grad():
        return score_variants(model, torch.tensor(x, dtype=torch.float32, device=device)).cpu().numpy()


def score(bundle, annotations, coding_only=False, chunk_size=CHUNK_SIZE) -> pl.DataFrame:
    """The PERLoF score of every row of `annotations` (a DataFrame, LazyFrame, or a parquet / csv /
    tsv path with `id`, `region` and the bundle's raw annotation columns; one row per (id, region)),
    in their order: id, region, score (the mean over the seeds), model (see `route`), and whether
    the variant is a training row, of a training gene, or its id a training variant.

    A missing score may be given as null: it gets the annotation pipeline's fill value and its
    `_is_na` flag set (`fill_missing`; the flag columns may then be left out). Absent consequence
    columns are 0; any other null or NaN is an error (`fill_annotations`).

    Rows that are not coding (`is_coding`) get a score that means nothing: they are counted in a
    warning, and dropped with `coding_only`."""
    bundle = bundle if isinstance(bundle, Bundle) else load_bundle(bundle)
    cols = bundle.annotations
    lf = fill_missing(_scan(annotations), bundle.manifest.get("missing_values", {}))
    lf = fill_annotations(lf, cols)
    coding = is_coding(lf.collect_schema().names())
    n_other = lf.select((~coding).sum()).collect().item()
    if n_other and coding_only:
        logger.info("Dropping %d rows that are not coding (--coding-only)", n_other)
        lf = lf.filter(coding)
    elif n_other:
        logger.warning(
            "%d rows are not coding (no coding consequence, no LOFTEE call): PERLoF is trained on coding "
            "variants and their scores mean nothing; --coding-only drops them", n_other,
        )
    id_dtype = bundle.rows.schema["id"]
    n_rows = lf.select(pl.len()).collect().item()
    parts = []
    for start in range(0, n_rows, chunk_size):
        chunk = lf.slice(start, chunk_size).select(*KEY, *cols).collect()
        keys = chunk.select(pl.col("id").cast(id_dtype), pl.col("region").cast(pl.String))
        routed = route(keys, bundle.rows)
        total = np.zeros(chunk.height, dtype=np.float32)
        model_col = routed["model"]
        for name in model_col.unique().sort():
            rows = (model_col == name).to_numpy()
            x_raw = chunk.filter(pl.Series(rows)).select(cols).to_numpy()
            subtotal = None
            for seed_models in bundle.models.values():
                phi = _phi(seed_models[name], x_raw)
                subtotal = phi if subtotal is None else subtotal + phi
            total[rows] = subtotal
        n_seeds = np.float32(len(bundle.models))
        parts.append(routed.with_columns(score=pl.Series(total / n_seeds, dtype=pl.Float32)).select(OUTPUT_COLUMNS))
        logger.info("Scored %d of %d variants", min(start + chunk_size, n_rows), n_rows)
    if not parts:
        return pl.DataFrame(schema={c: pl.Float32 if c == "score" else None for c in OUTPUT_COLUMNS})
    return pl.concat(parts)


def build_parser():
    p = argparse.ArgumentParser(
        prog="perlof-predict",
        description="Score variants with the released PERLoF model (a bundle directory or a Hugging Face repo).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="the bundle: a directory (manifest.yaml, routing.parquet, seed*/) or a Hugging Face repo "
                        f"owner/name[@revision] (default: {DEFAULT_MODEL})")
    p.add_argument("--annotations", required=True,
                   help="parquet / csv / tsv with id, region and the raw annotation columns of manifest.yaml")
    p.add_argument("--output", required=True, help="output parquet (or .csv / .tsv)")
    p.add_argument("--coding-only", action="store_true",
                   help="drop the rows that are not coding (their scores mean nothing; by default kept, with a warning)")
    p.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    return p


def main(argv=None):
    logging.basicConfig(format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s", stream=sys.stderr, level=logging.INFO)
    args = build_parser().parse_args(argv)
    scores = score(load_bundle(args.model, device=args.device), args.annotations,
                   coding_only=args.coding_only)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix in (".csv", ".tsv"):
        scores.write_csv(out, separator="\t" if out.suffix == ".tsv" else ",")
    else:
        scores.write_parquet(out)
    logger.info("Wrote %s: %d variants, %d by a held-out fold model", out, scores.height, (scores["model"] != FULL).sum())


if __name__ == "__main__":
    main()
