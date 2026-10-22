"""PERLoF benchmark suite: every benchmark for every PERLoF version in one place.

Benchmarks (per unit, then mean +- `ci_width` s.e.m. over units):

1. ``ukbbgym``: Spearman rho with the Genebass carrier mean phenotype, per (gene, trait)
   (ukbbgym's gene-trait universe, ported from ukbbgym/utils/variant_filtering.py).
   Pairwise heatmap and point plot.
2. ``proteingym``: Spearman rho with the DMS score, per (gene, assay). Box and bar plot.
3. ``clinvar``: auROC of ClinVar P/LP vs. B/LB, per gene. Box and bar plot.
4. ``pg_vs_clinvar``: 2 (coding; ProteinGym is missense only) vs. 3 per score. Scatter plot with CIs on both axes.
5. ``omim_vs_clinvar_benign``: auROC of OMIM pathogenic (songlab/omim, regulatory) vs.
   ClinVar B/LB, per gene. Box and bar plot.
6. ``omim_vs_gnomad``: auROC of OMIM pathogenic vs. the gnomAD common variants of
   songlab/omim (GPN-MSA 2f), per gene. Box and bar plot.
7. ``cosmic_vs_clinvar_benign``: auROC of frequent COSMIC variants vs. ClinVar B/LB, per
   gene. Box and bar plot.
8. ``cosmic_vs_gnomad``: auROC of frequent COSMIC variants vs. the gnomAD common (MAF > 5%)
   variants of songlab/gnomad_balanced, per gene. Box and bar plot.

Each benchmark takes its own list of variant strata (names of `STRATA`): coding (pLoF,
missense, synonymous), non_coding, missense. A stratum with fewer than `min_units` units is skipped
(e.g. OMIM is regulatory only, ProteinGym missense only).

Scores are oriented so that higher = more deleterious (`direction` in
configs/benchmarks.yaml). For the auROCs, a score without a value for a variant gets its
least deleterious value (penalized, not dropped), so every score is rated on the same
variants of each gene.

PERLoF versions are scored with ``sumstats_crossfit.py --apply``
(`scoring.score_variants`): each (id, region) by a model that has not seen it.

    python analysis/_shared/benchmarks.py --out-dir figures/benchmarks
    python analysis/_shared/benchmarks.py --models deeprvat=<exp_dir> --benchmarks clinvar --no-rerun
"""

import argparse
import heapq
import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import yaml
from plotnine import (
    aes,
    coord_flip,
    element_blank,
    element_rect,
    element_text,
    geom_abline,
    geom_boxplot,
    geom_col,
    geom_errorbar,
    geom_errorbarh,
    geom_hline,
    geom_point,
    geom_text,
    geom_tile,
    geom_vline,
    ggplot,
    labs,
    scale_fill_gradient2,
    scale_fill_identity,
    theme,
    theme_minimal,
)
from plotnine.composition import Beside, Stack, plot_spacer
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from scoring import score_variants  # noqa: E402

from perlof.vep_benchmarks import (  # noqa: E402
    COORDS,
    collapse_regions,
    evaluate,
    load_benchmark,
    variant_id,
)

DEFAULT_CONFIG = REPO / "configs" / "deeprvat_benchmarks.yaml"
PAPER_FIG_DIR = REPO / "analysis" / "paper_figures" / "benchmarks"  # where the notebooks save their svgs
SCORE_DIR = "benchmark_scores"  # score_variants output, in each experiment dir

BENCHMARKS = [
    "ukbbgym", "proteingym", "clinvar", "pg_vs_clinvar", "omim_vs_clinvar_benign", "omim_vs_gnomad",
    "cosmic_vs_clinvar_benign", "cosmic_vs_gnomad",
]
# the variant sets each benchmark needs PERLoF scores for
NEEDS = {
    "ukbbgym": ["genebass"],
    "proteingym": ["proteingym"],
    "clinvar": ["clinvar"],
    "pg_vs_clinvar": ["proteingym", "clinvar"],
    "omim_vs_clinvar_benign": ["omim", "clinvar"],
    "omim_vs_gnomad": ["omim"],
    "cosmic_vs_clinvar_benign": ["cosmic", "clinvar"],
    "cosmic_vs_gnomad": ["cosmic", "gnomad_common"],
}
TITLES = {
    "ukbbgym_plddt": "UKBBGym: inside vs. outside structured regions (missense)",
    "proteingym_plddt": "ProteinGym: inside vs. outside structured regions (missense)",
    "clinvar_plddt": "ClinVar P/LP vs. B/LB: inside vs. outside structured regions (missense)",
    "ukbbgym": "UKBBGym",
    "proteingym": "ProteinGym",
    "clinvar": "ClinVar P/LP vs. B/LB",
    "pg_vs_clinvar": "ProteinGym vs. ClinVar",
    "omim_vs_clinvar_benign": "OMIM vs. ClinVar B/LB",
    "omim_vs_gnomad": "OMIM vs. gnomAD common",
    "cosmic_vs_clinvar_benign": "COSMIC vs. ClinVar B/LB",
    "cosmic_vs_gnomad": "COSMIC vs. gnomAD common",
    "ukbbgym_variance": "UKBBGym: detectable and captured variance",
    "traitgym_omim": "TraitGym: OMIM pathogenic vs. matched gnomAD common (non-coding)",
    "traitgym_gwas": "TraitGym: UKB GWAS fine-mapped vs. matched non-causal (non-coding)",
}
# the columns that identify one unit (the thing a value is computed on) of each benchmark
UNITS = {
    "ukbbgym": ["region", "phenotype"],
    "ukbbgym_plddt": ["region", "phenotype"],
    "proteingym": ["region", "file_name"],
    "proteingym_plddt": ["region", "file_name"],
    "clinvar_plddt": ["region"],
    "clinvar": ["region"],
    "omim_vs_clinvar_benign": ["region"],
    "omim_vs_gnomad": ["region"],
    "cosmic_vs_clinvar_benign": ["region"],
    "cosmic_vs_gnomad": ["region"],
}
UNIT_NAMES = {"ukbbgym": "gene-trait pairs", "ukbbgym_plddt": "gene-trait pairs", "proteingym": "assays",
              "proteingym_plddt": "assays"}

# pLoF (LOFTEE high confidence), missense or synonymous in the (id, region) row
STRATUM_COLS = ["consequence_missense_variant", "consequence_synonymous_variant", "loftee_hc"]
CODING = pl.any_horizontal(pl.col(c).fill_null(0) == 1 for c in STRATUM_COLS)
MISSENSE = pl.col("consequence_missense_variant").fill_null(0) == 1
# the strata a benchmark can be computed on, by name; each benchmark call takes its own list
STRATA = {"coding": CODING, "non_coding": ~CODING, "missense": MISSENSE}
STRATUM_LABELS = {"coding": "Coding (pLoF, missense, synonymous)", "non_coding": "Non-coding", "missense": "Missense"}
DEFAULT_STRATA = ("coding", "non_coding")  # coding and non_coding partition the variants; missense is part of coding

SNP = (pl.col("ref").str.len_chars() == 1) & (pl.col("alt").str.len_chars() == 1)
# structured protein regions in the benchmark annotation: plddt_ordered = AlphaFold pLDDT > 70,
# and 0 with plddt_ordered_is_na = 1 where the variant has no protein position / model
PLDDT_COLS = ["plddt_ordered", "plddt_ordered_is_na"]
HAS_PLDDT = pl.col("plddt_ordered_is_na") == 0
STRUCTURED = pl.col("plddt_ordered") == 1
FALLBACK_COLOR = "#9E9E9E"


# ── Config ────────────────────────────────────────────────────────────────


def load_config(path=DEFAULT_CONFIG):
    """configs/deeprvat_benchmarks.yaml with its relative paths resolved against the repo."""
    cfg = yaml.safe_load(open(path))
    cfg["scores_config"] = REPO / cfg["scores_config"]
    return cfg


def anno_config(scores_config, categories, models):
    """annotation, category, label, color, annotation_dir of every score of `categories`
    in configs/benchmarks.yaml, plus the PERLoF versions `models` (always; labelled with
    their name if the config doesn't list them). The config's other `deeprvat`-category
    entries (versions not benchmarked, elastic nets) are left out."""
    variant_scores = yaml.safe_load(open(scores_config))["variant_scores"]
    rows = [
        {"category": c, "annotation": a, "label": p["label"], "color": p["color"], "annotation_dir": p.get("direction", 1)}
        for c, annos in variant_scores.items()
        for a, p in annos.items()
        if a in models or (c in categories and c != "deeprvat")
    ]
    listed = {r["annotation"] for r in rows}
    rows += [
        {"category": "deeprvat", "annotation": m, "label": m, "color": FALLBACK_COLOR, "annotation_dir": 1}
        for m in models
        if m not in listed
    ]
    return pl.DataFrame(rows).with_columns(pl.col("annotation_dir").cast(pl.Int8))


# the files every benchmark reads its scores from (the ukbbgym ones: the master table, not the
# training annotation genebass_anno); a score is compared only if all have it
SCORE_FILES = ("genebass_master", "proteingym", "clinvar", "gpn_star_anno", "cosmic_anno")


def shared_scores(cfg):
    """The configs/benchmarks.yaml scores (of any category a benchmark or stratum may
    select) that every file of SCORE_FILES has, so every benchmark compares the same scores."""
    categories = set(yaml.safe_load(open(cfg["scores_config"]))["variant_scores"])
    listed = anno_config(cfg["scores_config"], categories, [])["annotation"].to_list()
    names = [set(pl.scan_parquet(cfg["paths"][k]).collect_schema().names()) for k in SCORE_FILES]
    return [a for a in listed if all(a in n for n in names)]


def benchmark_anno_config(cfg, models, section=None, stratum=None):
    """anno_config of the shared scores (`shared_scores`) and the PERLoF versions
    `models`, of the categories of the stratum (cfg["stratum_categories"], e.g. non_coding:
    no missense scores), else of the section (its `selected_categories`, e.g. proteingym),
    else cfg["selected_categories"]."""
    categories = (cfg.get(section) or {}).get("selected_categories", cfg["selected_categories"])
    categories = (cfg.get("stratum_categories") or {}).get(stratum, categories)
    keep = set(shared_scores(cfg)) | set(models)
    return anno_config(cfg["scores_config"], categories, models).filter(pl.col("annotation").is_in(list(keep)))


def directions(anno_cfg):
    return dict(anno_cfg.select("annotation", "annotation_dir").iter_rows())


# ── PERLoF scores ───────────────────────────────────────────────────────


def _reruns(models, rerun):
    """The model names `rerun` means: all (True), none (False) or the listed ones."""
    if isinstance(rerun, bool):
        return set(models) if rerun else set()
    unknown = set(rerun) - set(models)
    assert not unknown, f"rerun names models that are not benchmarked: {sorted(unknown)}"
    return set(rerun)


def _model_dirs(exp_dir):
    """The experiment dirs whose checkpoints score for `exp_dir`: itself, or its members
    if it is an ensemble experiment (a config.yaml with `ensemble_of`, see
    sumstats_crossfit.py's `apply_ensemble`)."""
    config = Path(exp_dir) / "config.yaml"
    members = yaml.safe_load(open(config)).get("ensemble_of") if config.exists() else None
    return members or [exp_dir]


def _check_cache(models, rerun, sets):
    """Refuses cached scores older than the model's checkpoints (a crossfit retrained, or
    an experiment dir copied with its benchmark_scores, since it was scored), and re-scoring
    a scores-only experiment (no crossfit/ checkpoints to score with)."""
    for name, exp_dir in models.items():
        ckpts = [c for d in _model_dirs(exp_dir) for c in Path(d).glob("crossfit/*/best_model.ckpt")]
        if name in rerun:
            assert ckpts, f"{name}: {exp_dir} has no crossfit checkpoints to re-score with; drop it from RERUN"
            continue
        newest = max((c.stat().st_mtime for c in ckpts), default=None)
        stale = [s for s in sets if newest is not None and (f := Path(exp_dir) / SCORE_DIR / f"{s}.parquet").exists()
                 and f.stat().st_mtime < newest]
        if stale:
            raise RuntimeError(
                f"{name}: cached {SCORE_DIR}/{{{','.join(stale)}}}.parquet in {exp_dir} are older than its "
                f"crossfit checkpoints, i.e. scored by another model; add {name!r} to RERUN"
            )


def _score_models(models, variant_file, set_name, rerun):
    """(id, region, <one column per model>) for every (id, region) of `variant_file`; the
    models in `rerun` (a set of names) are re-scored, the others read from their cache if
    it exists."""
    wide = None
    for name, exp_dir in models.items():
        output = Path(exp_dir) / SCORE_DIR / f"{set_name}.parquet"
        output.parent.mkdir(exist_ok=True)
        print(f"scoring {set_name} with {name} ({exp_dir})")
        if not output.exists() and not (Path(exp_dir) / "config.yaml").exists():
            raise FileNotFoundError(
                f"{name}: no cached {SCORE_DIR}/{set_name}.parquet and {exp_dir} has no config.yaml to score "
                f"with (a scores-only experiment); drop {name!r} or the benchmarks that need {set_name!r}"
            )
        da = score_variants(exp_dir, variant_file, output, rerun=name in rerun)
        da = da.select("id", "region", pl.col("score").alias(name))
        wide = da if wide is None else wide.join(da, on=["id", "region"], how="full", coalesce=True)
    return wide


def gnomad_common_ids(data_dir, chrom_prefix="chr"):
    """`id` of the common (MAF > 5%, label False) variants of songlab/gnomad_balanced;
    variants listed with both labels are dropped, as in `load_benchmark`."""
    return (
        pl.scan_parquet(Path(data_dir) / "gnomad_balanced" / "test.parquet")
        .select(*COORDS, "label")
        .unique(COORDS, keep="none")
        .filter(~pl.col("label"))
        .select(variant_id(chrom_prefix))
        .collect()
    )


def _cosmic_rows(cfg):
    """The COSMIC annotation rows in a gene (SNVs only with cosmic.only_snps)."""
    return (
        pl.scan_parquet(cfg["paths"]["cosmic_anno"])
        .filter(pl.col("region").is_not_null(), SNP if cfg["cosmic"]["only_snps"] else pl.lit(True))
    )


def _gnomad_common_rows(cfg):
    """The rows of the songlab/gnomad_balanced common variants in the annotation of the
    songlab sets, in the genes that have a COSMIC variant (the only genes the per-gene
    COSMIC benchmarks can use)."""
    genes = _cosmic_rows(cfg).select("region").unique()
    return (
        pl.scan_parquet(cfg["paths"]["gpn_star_anno"])
        .join(genes, on="region", how="semi")
        .join(gnomad_common_ids(cfg["paths"]["gpn_msa_data_dir"]).lazy(), on="id", how="semi")
    )


# TraitGym sets (songlab/omim_traitgym, songlab/ukb_finemapped_nc_traitgym; GPN-Star 2e, 2g):
# benchmark name here -> its name in vep_benchmarks.BENCHMARKS
TRAITGYM = {"traitgym_omim": "omim_traitgym", "traitgym_gwas": "ukb_finemapped_nc"}


def _traitgym_tables(cfg):
    """{benchmark: (id, label)} of the TraitGym sets."""
    d = cfg["paths"]["gpn_msa_data_dir"]
    return {name: load_benchmark(d, bench, "chr")[0].select("id", "label") for name, bench in TRAITGYM.items()}


def _traitgym_rows(cfg):
    """All rows of the TraitGym variants in the annotation of the songlab sets (rows
    without a gene included: the baselines rate those too)."""
    ids = pl.concat([t.select("id") for t in _traitgym_tables(cfg).values()]).unique()
    return pl.scan_parquet(cfg["paths"]["gpn_star_anno"]).join(ids.lazy(), on="id", how="semi")


def score_all(
    cfg, models, rerun=True, sets=("genebass", "proteingym", "clinvar", "omim", "cosmic", "gnomad_common", "traitgym")
):
    """PERLoF scores of every variant set in `sets`: {set: (id, region, <model>...)}.
    `rerun`: True re-scores every model, False only scores those without a cached score,
    and a list of model names re-scores just those.

    genebass: the (id, region) of the ukbbgym master table, from the training annotation.
    proteingym: ids with the `chr` prefix of the training table (without it no variant is
    routed to its held-out fold model).
    clinvar: clinvar_annotated.parquet.
    omim: the rows of the songlab/omim variants (OMIM pathogenic and gnomAD common) in the
    annotation of the songlab sets that are in a gene.
    cosmic: the COSMIC annotation rows in a gene (`_cosmic_rows`).
    traitgym: the rows of the TraitGym variants that are in a gene (`_traitgym_rows`).
    gnomad_common: the songlab/gnomad_balanced common variants in the genes with a COSMIC
    variant (`_gnomad_common_rows`).
    """
    p = cfg["paths"]
    rerun = _reruns(models, rerun)
    _check_cache(models, rerun, sets)
    scores = {}
    with tempfile.TemporaryDirectory() as tmp:
        for s in sets:
            if s == "genebass":
                keys = pl.scan_parquet(p["genebass_master"]).select("id", "region").unique()
                variant_file = f"{tmp}/genebass.parquet"
                pl.scan_parquet(p["genebass_anno"]).join(keys, on=["id", "region"], how="semi").sink_parquet(variant_file)
            elif s == "proteingym":
                variant_file = f"{tmp}/proteingym.parquet"
                (
                    pl.read_parquet(p["proteingym"])
                    .with_columns(pl.concat_str(pl.lit("chr"), pl.col("id")).alias("id"))
                    .unique(["id", "region"], keep="first", maintain_order=True)
                    .write_parquet(variant_file)
                )
            elif s == "clinvar":
                variant_file = p["clinvar"]
            elif s == "omim":
                ids = load_benchmark(p["gpn_msa_data_dir"], "omim", "chr")[0].select("id")
                variant_file = f"{tmp}/omim.parquet"
                (
                    pl.scan_parquet(p["gpn_star_anno"])
                    .filter(pl.col("region").is_not_null())  # per-gene benchmarks: intergenic rows are of no use
                    .join(ids.lazy(), on="id", how="semi")
                    .sink_parquet(variant_file)
                )
            elif s == "traitgym":
                variant_file = f"{tmp}/traitgym.parquet"
                _traitgym_rows(cfg).filter(pl.col("region").is_not_null()).sink_parquet(variant_file)
            elif s in ("cosmic", "gnomad_common"):
                variant_file = f"{tmp}/{s}.parquet"
                (_cosmic_rows(cfg) if s == "cosmic" else _gnomad_common_rows(cfg)).sink_parquet(variant_file)
            else:
                raise ValueError(f"unknown variant set {s!r}")
            scores[s] = _score_models(models, variant_file, s, rerun)
            n_null = scores[s].select(pl.col(list(models)).null_count()).sum_horizontal().item()
            assert n_null == 0, f"{s}: {n_null} (id, region) without a PERLoF score"
    return scores


def routing_table(models, sets):
    """How many (id, region) each model of the crossfit ensemble scored, per version and set."""
    return pl.concat([
        pl.read_parquet(Path(exp_dir) / SCORE_DIR / f"{s}.parquet", columns=["model"])
        .group_by("model").len()
        .with_columns(set=pl.lit(s), version=pl.lit(name))
        for s in sets for name, exp_dir in models.items()
    ]).pivot(on="version", index=["set", "model"], values="len").sort("set", "model")


# ── Metrics ───────────────────────────────────────────────────────────────


def orient_and_penalize(df, tools, dirs):
    """Each score in `tools` times its direction (higher = more deleterious); a missing
    value becomes the score's least deleterious value in `df`."""
    return df.with_columns(
        (pl.col(a).cast(pl.Float64).fill_nan(None) * dirs.get(a, 1)).pipe(lambda e: e.fill_null(e.min())).alias(a)
        for a in tools
    )


def per_gene_auroc(long, min_pos, min_neg):
    """auROC of `score` for `label` (True = positive) per (region, annotation), from the
    rank sum of the positives (Mann-Whitney U / (n_pos * n_neg), ties averaged). Genes
    with fewer than `min_pos` positives or `min_neg` negatives are dropped."""
    return (
        long
        .with_columns(pos=pl.col("label").cast(pl.Int64), rank=pl.col("score").rank("average").over(["region", "annotation"]))
        .group_by(["region", "annotation"])
        .agg(n_pos=pl.col("pos").sum(), n=pl.len(), rank_sum_pos=(pl.col("rank") * pl.col("pos")).sum())
        .with_columns(n_neg=pl.col("n") - pl.col("n_pos"))
        .filter(pl.col("n_pos") >= min_pos, pl.col("n_neg") >= min_neg)
        .with_columns(
            value=(pl.col("rank_sum_pos") - pl.col("n_pos") * (pl.col("n_pos") + 1) / 2) / (pl.col("n_pos") * pl.col("n_neg"))
        )
        .select("region", "annotation", "n_pos", "n_neg", "value")
    )


def _strata(strata):
    """{name: filter expression} from a list of STRATA names or such a dict (custom filters)."""
    return dict(strata) if isinstance(strata, dict) else {st: STRATA[st] for st in strata}


def _auroc_by_stratum(df, tools, dirs, strata, min_pos, min_neg):
    """{stratum: per_gene_auroc} of `df` (id, region, label, STRATUM_COLS, tools), with
    missing scores penalized within the stratum."""
    strata, out = _strata(strata), {}
    for st in strata:
        d = df.filter(strata[st])
        kept = [a for a in tools if d[a].is_not_null().any()]
        long = orient_and_penalize(d, kept, dirs).unpivot(
            index=["id", "region", "label"], on=kept, variable_name="annotation", value_name="score"
        )
        out[st] = per_gene_auroc(long, min_pos, min_neg)
    return out


def proteingym_unit_correlations(long, dirs, constant_as_zero=True, extra_group_cols=()):
    """Spearman rho between `annotation_score` and `dms_score` per (region, file_name,
    exp_readout, annotation), as `value`, oriented so that higher = better (the DMS score
    is fitness, so higher = less damaging). With `constant_as_zero`, a score constant
    within a unit gets rho = 0 instead of dropping the unit. `extra_group_cols` (columns
    of `long`) split each unit further."""
    unit = ["region", "file_name", "exp_readout", "annotation", *extra_group_cols]
    return (
        long
        .with_columns(pl.col(c).rank("average").over(unit).alias(f"{c}_rank") for c in ["annotation_score", "dms_score"])
        .group_by(unit)
        .agg(
            n_variants=pl.col("id").count(),
            correlation=pl.when((pl.col("annotation_score_rank").n_unique() > 1) & (pl.col("dms_score_rank").n_unique() > 1))
            .then(pl.corr("annotation_score_rank", "dms_score_rank", propagate_nans=True))
            .when(pl.lit(constant_as_zero) & (pl.col("dms_score_rank").n_unique() > 1))
            .then(0.0)
            .otherwise(None),
        )
        .drop_nans()
        .drop_nulls()
        .with_columns(value=pl.col("correlation") * pl.col("annotation").replace_strict(dirs, return_dtype=pl.Float64) * -1)
    )


# filter_covered and gene_trait_correlations are ported from ukbbgym
# (utils/variant_filtering.py: filter_covered, appv_of, build_gene_trait_tool_correlations),
# so the units are the ones ukbbgym's own analyses use.


def filter_covered(df, group_col, annotation_col="annotation", n_variants_col=None, min_variants=None):
    """Only the groups (gene-trait pairs, (gene, assay) units, ...) that every annotation in
    `df` has a row for, and (with `min_variants`) more than `min_variants` variants.
    Coverage is counted before the `min_variants` filter."""
    k = df[annotation_col].n_unique()
    covered = (
        df.group_by(group_col).agg(n=pl.col(annotation_col).n_unique()).filter(pl.col("n") == k).select(group_col)
    )
    if n_variants_col is not None and min_variants is not None:
        df = df.filter(pl.col(n_variants_col) > min_variants)
    return df.join(covered, on=group_col, how="semi")


def gene_trait_correlations(lf, mac, annos, anno_cfg, min_variants, extra_group_cols=(), constant_as_zero=False):
    """Per (gene, trait, score) Spearman rho between the score and the carrier mean
    phenotype over the variants with MAC <= `mac` (AF <= mac / (2 n_cases)), as `value`,
    corrected by the trait's direction (`loftee_corr_dir`) and the score's (higher = more
    deleterious); only gene-trait pairs every score rates, with more than `min_variants`
    variants (`filter_covered`). `extra_group_cols` (per-variant columns, e.g. whether the
    variant is in a structured region) split each gene-trait pair further. With
    `constant_as_zero`, a score constant over a group (e.g. its NA fill value on every
    variant of a gene it does not cover) gets rho 0 instead of leaving the pair out."""
    extra = list(extra_group_cols)
    melted = (
        lf.select("id", "region", *extra, *annos)
        .unpivot(index=["id", "region", *extra], on=annos, variable_name="annotation", value_name="annotation_score")
        .with_columns(pl.col("annotation_score").cast(pl.Float32), pl.col("region").cast(pl.Utf8))
    )
    carriers = (
        lf.filter(pl.col("mean_pheno_value").is_not_null(), pl.col("AF") <= mac / (2 * pl.col("n_cases")))
        .select("id", "region", "phenotype", "mean_pheno_value", "AF")
        .unique()
        .select("id", "region", "phenotype", "mean_pheno_value")
    )
    group = ["region", "phenotype", "annotation", *extra]
    corr = (
        carriers.join(melted, on=["id", "region"], how="inner")
        .with_columns(pl.col(c).rank("average").over(group).alias(f"{c}_rank") for c in ["annotation_score", "mean_pheno_value"])
        .group_by(group)
        .agg(
            n_variants=pl.col("id").count(),
            correlation=pl.when((pl.col("annotation_score_rank").n_unique() > 1) & (pl.col("mean_pheno_value_rank").n_unique() > 1))
            .then(pl.corr("annotation_score_rank", "mean_pheno_value_rank", propagate_nans=True))
            .when(pl.lit(constant_as_zero) & (pl.col("mean_pheno_value_rank").n_unique() > 1))
            .then(pl.lit(0.0))
            .otherwise(None),
        )
        .drop_nans()
        .drop_nulls()
        .collect(engine="streaming")
        .join(anno_cfg.select("annotation", "annotation_dir"), on="annotation")
        .join(
            lf.select("region", "phenotype", "loftee_corr", "loftee_corr_dir").unique().collect(engine="streaming"),
            on=["region", "phenotype"],
        )
        .with_columns(value=pl.col("correlation") * pl.col("loftee_corr_dir") * pl.col("annotation_dir"))
    )
    return filter_covered(corr, ["region", "phenotype"], n_variants_col="n_variants", min_variants=min_variants)


def summarize(per_unit, ci_width=1.96):
    """Mean, s.e.m., median and CI (mean +- ci_width s.e.m.) of `value` over units, per
    score, best first."""
    return (
        per_unit
        .group_by("annotation", "label", "color")
        .agg(
            mean=pl.col("value").mean(),
            sem=pl.col("value").std() / pl.len().sqrt(),
            median=pl.col("value").median(),
            n=pl.len(),
        )
        .with_columns(ci_low=pl.col("mean") - ci_width * pl.col("sem"), ci_high=pl.col("mean") + ci_width * pl.col("sem"))
        .sort("mean", descending=True)
    )


def pairwise_order(per_unit, unit_cols, alpha=0.05):
    """Paired head-to-head comparison of all scores on their shared units, and an order of
    the scores (best first) in which no score significantly beats one ranked above it.

    diff[(a, b)] = mean(value_a - value_b) over the units a and b share; pval[{a, b}] =
    two-sided Wilcoxon signed-rank p-value. a beats b if pval < alpha and diff > 0. The
    order is a topological sort of "beats"; ties among the unbeaten scores break on fewest
    losses, then most wins, then largest cumulative margin (cycles are force-broken the
    same way). Returns (ordered, diff, pval)."""
    tools = sorted(per_unit["annotation"].unique().to_list())
    vals = {a: per_unit.filter(pl.col("annotation") == a).select(*unit_cols, "value") for a in tools}
    diff, pval = {}, {}
    for a, b in itertools.combinations(tools, 2):
        paired = vals[a].join(vals[b], on=unit_cols, suffix="_b")
        ca, cb = paired["value"].to_numpy(), paired["value_b"].to_numpy()
        d = float(ca.mean() - cb.mean()) if len(ca) else 0.0
        if len(ca) >= 10 and not np.allclose(ca, cb):
            pv = stats.wilcoxon(ca, cb, alternative="two-sided").pvalue
        else:
            pv = 1.0
        diff[(a, b)], diff[(b, a)] = d, -d
        pval[frozenset((a, b))] = pv

    def beats(a, b):
        return pval[frozenset((a, b))] < alpha and diff[(a, b)] > 0

    wins = {t: sum(beats(t, u) for u in tools if u != t) for t in tools}
    losses = {t: sum(beats(u, t) for u in tools if u != t) for t in tools}
    adv = {t: sum(diff[(t, u)] for u in tools if u != t) for t in tools}

    def key(t):
        return (losses[t], -wins[t], -adv[t], t)  # trailing `t` = deterministic tiebreak

    succ = {t: [u for u in tools if u != t and beats(t, u)] for t in tools}
    indeg = dict(losses)  # in-degree in the full graph == total losses
    heap = [(key(t), t) for t in tools if indeg[t] == 0]
    heapq.heapify(heap)
    ordered, placed = [], set()
    while len(ordered) < len(tools):
        if heap:
            _, t = heapq.heappop(heap)
            if t in placed:
                continue
        else:  # residual cycle -> force-break
            t = min((x for x in tools if x not in placed), key=key)
        ordered.append(t)
        placed.add(t)
        for u in succ[t]:
            if u in placed:
                continue
            indeg[u] -= 1
            if indeg[u] == 0:
                heapq.heappush(heap, (key(u), u))
    return ordered, diff, pval


# ── Benchmarks ────────────────────────────────────────────────────────────


def _finish(per_unit, anno_cfg, name, stratum, min_units):
    """`per_unit` with the scores' label and color (labels two scores share get the column
    name added), or None if it has fewer than `min_units` units."""
    unit_cols = UNITS[name]
    n_units = per_unit.select(unit_cols).n_unique() if per_unit.height else 0
    if n_units < min_units:
        print(f"{name} / {stratum}: {n_units} units, skipped")
        return None
    info = (
        anno_cfg.filter(pl.col("annotation").is_in(per_unit["annotation"].unique().implode()))
        .with_columns(
            pl.when(pl.col("label").is_duplicated()).then(pl.format("{} [{}]", "label", "annotation")).otherwise("label").alias("label")
        )
        .select("annotation", "label", "color")
    )
    per_unit = per_unit.join(info, on="annotation", how="left")
    genes = f", {per_unit['region'].n_unique()} genes" if name in UNIT_NAMES else ""
    print(f"{name} / {stratum}: {n_units} {UNIT_NAMES.get(name, 'genes')}{genes}, {per_unit['annotation'].n_unique()} scores")
    return per_unit


def ukbbgym_benchmark(cfg, models, genebass_scores, strata=DEFAULT_STRATA, anno_cfg=None, master=None):
    """{stratum: per (gene, trait, score) direction-corrected Spearman rho (`value`)}
    (`gene_trait_correlations`: MAC <= mac, gene-trait pairs with more than min_variants
    variants that every score rates; with constant_score_as_zero, a score constant over a pair
    gets rho 0 there). `strata`: STRATA names or {name: filter}. `anno_cfg`
    (default: the shared scores of each stratum, `benchmark_anno_config`) and `master` (default:
    paths.genebass_master) override the scores compared and the table they come from."""
    s, given = cfg["ukbbgym"], anno_cfg
    lf = (
        pl.scan_parquet(master or cfg["paths"]["genebass_master"])
        .join(genebass_scores.lazy(), on=["id", "region"], how="left")
        .filter(SNP if s["only_snps"] else pl.lit(True))
    )
    names = lf.collect_schema().names()
    strata, out = _strata(strata), {}
    for st in strata:
        anno_cfg = benchmark_anno_config(cfg, models, "ukbbgym", st) if given is None else given
        annos = sorted(a for a in anno_cfg["annotation"] if a in names)
        corr = gene_trait_correlations(lf.filter(strata[st]), s["mac"], annos, anno_cfg, s["min_variants"],
                                       constant_as_zero=s.get("constant_score_as_zero", False))
        corr = corr.drop_nans().drop_nulls(subset=["value"]).select("region", "phenotype", "annotation", "value")
        out[st] = _finish(corr, anno_cfg, "ukbbgym", st, cfg["min_units"])
    return out


def ukbbgym_plddt_benchmark(cfg, models, genebass_scores):
    """Per (gene, trait, score) direction-corrected Spearman rho over the missense variants
    in structured regions (`inside`, AlphaFold pLDDT >= plddt_threshold) and over those
    outside (`outside`), as in ukbbgym's genebass/analysis/protein_domains_correlations.ipynb
    (DOMAIN_TYPE plddt_structured). Variants without a pLDDT are left out; only gene-trait
    pairs with more than min_variants variants on both sides, for every score, are kept. The
    scores are those of ukbbgym_plddt.selected_categories (no splicing scores); with
    ukbbgym_plddt.constant_score_as_zero, a score constant on one side gets rho 0 there."""
    s, p = cfg["ukbbgym"], cfg["ukbbgym_plddt"]
    anno_cfg = benchmark_anno_config(cfg, models, "ukbbgym_plddt")
    lf = (
        pl.scan_parquet(cfg["paths"]["genebass_master"])
        .join(genebass_scores.lazy(), on=["id", "region"], how="left")
        .filter(SNP if s["only_snps"] else pl.lit(True), pl.col("consequence_missense_variant") == 1,
                pl.col("plddt").is_not_null())
        .with_columns(inside=pl.col("plddt") >= p["plddt_threshold"])
    )
    names = lf.collect_schema().names()
    annos = sorted(a for a in anno_cfg["annotation"] if a in names)
    corr = gene_trait_correlations(lf, s["mac"], annos, anno_cfg, p["min_variants"], extra_group_cols=["inside"],
                                   constant_as_zero=p.get("constant_score_as_zero", False))
    per_unit = _inside_vs_outside(
        corr.drop_nans().drop_nulls(subset=["value"]).select("region", "phenotype", "annotation", "inside", "value"),
        ["region", "phenotype"],
    )
    # the same gene-trait pairs for every score: those all scores rate on both sides
    per_unit = filter_covered(per_unit, ["region", "phenotype"])
    return _finish(per_unit, anno_cfg, "ukbbgym_plddt", "missense", cfg["min_units"])


def plddt_summary(per_unit, ci_width=1.96):
    """Per score: mean and CI of rho inside and outside structured regions, and of their
    paired difference (inside - outside)."""
    def mean_ci(col):
        sem = pl.col(col).std() / pl.len().sqrt()
        return [pl.col(col).mean().alias(f"{col}_mean"),
                (pl.col(col).mean() - ci_width * sem).alias(f"{col}_ci_low"),
                (pl.col(col).mean() + ci_width * sem).alias(f"{col}_ci_high")]
    return (
        per_unit.group_by("annotation", "label", "color")
        .agg(*mean_ci("inside"), *mean_ci("outside"), *mean_ci("value"), n=pl.len())
        .sort("value_mean", descending=True)
    )


# Variance explained: ukbbgym genebass/analysis/noise_ceiling/noise_ceiling_one_region.ipynb
# (analysis/benchmarks/ukbbgym/ukbbgym_variance_explained.ipynb), with the noise estimated per trait.


def trait_noise(cfg):
    """Per trait, the sampling noise of a singleton's carrier mean phenotype: its variance
    (`sigma2`) over the AC = 1 synonymous variants of the unassociated panel (Genebass
    associations of traits unrelated to the gene, so they carry no signal). AC and the
    consequence come from the master table by `id`."""
    p = cfg["paths"]
    annot = (
        pl.scan_parquet(p["genebass_master"])
        .select("id", "AC", "consequence_synonymous_variant")
        .unique(subset=["id"], keep="first", maintain_order=True)
    )
    return (
        pl.scan_parquet(p["genebass_unassociated"])
        .select("id", "phenotype", pl.col("mean_pheno_value").alias("beta"))
        .filter(pl.col("beta").is_not_null(), pl.col("beta").is_finite())
        .join(annot, on="id", how="inner")
        .filter(pl.col("AC") == 1, pl.col("consequence_synonymous_variant") == 1)
        .group_by("phenotype")
        .agg(sigma2=pl.col("beta").var(ddof=1), n=pl.len())
        .collect()
    )


def _variance_components(df, tools):
    """Per gene-trait unit of `df` (region, phenotype, beta, sigma2, tools): w = n - 1,
    the detectable sum of squares SS_total - SS_noise (SS_noise = (1 - 1/n) sum sigma2),
    and per tool the captured one: the regression sum of squares of beta on the score
    (fitted within the unit) minus the noise that fit captures by chance (sum h_v sigma2_v
    with the leverages h_v). Returns (w [units], SS_detect [units], SS_captured [units x
    tools])."""
    w, detect, captured = [], [], []
    for d in df.partition_by(["region", "phenotype"], maintain_order=True):
        y = d["beta"].to_numpy().astype(float)
        sigma2 = d["sigma2"].to_numpy().astype(float)
        x = d.select(tools).to_numpy().astype(float)
        n = len(y)
        yc, xc = y - y.mean(), x - x.mean(axis=0)
        sum_x2 = (xc**2).sum(axis=0)
        ok = sum_x2 > 0  # a score constant within the unit captures nothing
        safe = np.where(ok, sum_x2, 1.0)
        ss_reg = np.where(ok, (xc.T @ yc) ** 2 / safe, 0.0)
        ss_cap_noise = np.where(ok, (xc**2 * sigma2[:, None]).sum(axis=0) / safe, 0.0)
        w.append(n - 1.0)
        detect.append(yc @ yc - (1.0 - 1.0 / n) * sigma2.sum())
        captured.append(ss_reg - ss_cap_noise)
    return np.array(w), np.array(detect), np.array(captured)


def _unit_bootstrap(w, ss, n_boot, seed):
    """Pooled variance sum(ss) / sum(w) and its 95% CI over `n_boot` resamples of the
    gene-trait units: (point, low, high)."""
    idx = np.random.default_rng(seed).integers(0, len(w), size=(n_boot, len(w)))
    boot = ss[idx].sum(axis=1) / w[idx].sum(axis=1)
    return ss.sum() / w.sum(), *np.quantile(boot, [0.025, 0.975])


def _paired_unit_bootstrap(w, detect, captured, reference, n_boot, seed):
    """As `_unit_bootstrap`, with the same `n_boot` resamples of the gene-trait units for the
    detectable variance and every tool (columns of `captured`). Per tool: the pooled captured
    variance and its share of the detectable one (V_captured / V_detect, both from the same
    resample), and the paired difference of column `reference` minus the tool, each with a 95%
    CI. Returns ((V_detect, low, high), {column: [point, low, high] per tool})."""
    n = len(w)
    rng = np.random.default_rng(seed)
    # how often each unit is drawn in each resample
    counts = np.stack([np.bincount(rng.integers(0, n, size=n), minlength=n) for _ in range(n_boot)]).astype(float)
    w_boot = counts @ w
    detect_boot = counts @ detect / w_boot
    captured_boot = counts @ captured / w_boot[:, None]
    share_boot = captured_boot / detect_boot[:, None]
    v_detect = detect.sum() / w.sum()
    v_captured = captured.sum(axis=0) / w.sum()
    share = v_captured / v_detect

    def with_ci(point, boot):
        return [point, *np.quantile(boot, [0.025, 0.975], axis=0)]

    return (v_detect, *np.quantile(detect_boot, [0.025, 0.975])), {
        "V_captured": with_ci(v_captured, captured_boot),
        "F_captured": with_ci(share, share_boot),
        "V_diff": with_ci(v_captured[reference] - v_captured, captured_boot[:, [reference]] - captured_boot),
        "F_diff": with_ci(share[reference] - share, share_boot[:, [reference]] - share_boot),
    }


def _not_applicable(a, names):
    """True where score `a` has no value of its own for the variant: null or not finite, or
    flagged as imputed (`<a>_is_na` = 1, if the table has that column)."""
    value = pl.col(a).cast(pl.Float64)
    missing = value.is_null() | ~value.is_finite()
    return missing | (pl.col(f"{a}_is_na") == 1) if f"{a}_is_na" in names else missing


VARIANT_CLASS = (
    pl.when(pl.col("loftee_hc").fill_null(0) == 1).then(pl.lit("LOFTEE HC"))
    .when(MISSENSE).then(pl.lit("missense"))
    .when(pl.col("consequence_synonymous_variant").fill_null(0) == 1).then(pl.lit("synonymous"))
    .otherwise(pl.lit("other"))
)


def ukbbgym_variance_missing_values(cfg, models, genebass_scores, stratum="coding"):
    """How the master table holds a score that does not apply to a variant: per score and variant
    class (LOFTEE HC, missense, synonymous) of the singletons of `stratum`, the number of
    variants, of nulls / non-finite values, of values flagged as imputed (`<score>_is_na`, null
    if the table has no such column), of distinct values, the range, and the most frequent value
    with its share (a share near 1 = filled with a constant)."""
    s = cfg["ukbbgym_variance"]
    lf = (
        pl.scan_parquet(cfg["paths"]["genebass_master"])
        .join(genebass_scores.lazy(), on=["id", "region"], how="left")
        .filter(SNP if s["only_snps"] else pl.lit(True), STRATA[stratum], pl.col("AC") == 1)
    )
    names = lf.collect_schema().names()
    anno_cfg = benchmark_anno_config(cfg, models, "ukbbgym_variance", stratum)
    tools = sorted(a for a in anno_cfg["annotation"] if a in names)
    flags = [f"{a}_is_na" for a in tools if f"{a}_is_na" in names]
    df = lf.select("id", "region", VARIANT_CLASS.alias("variant_class"), *tools, *flags).unique(["id", "region"]).collect()
    rows = []
    for a in tools:
        value = pl.col(a).cast(pl.Float64)
        rows.append(
            df.group_by("variant_class")
            .agg(
                n_variants=pl.len(),
                n_null=(value.is_null() | ~value.is_finite()).sum(),
                n_flagged_is_na=(pl.col(f"{a}_is_na") == 1).sum().cast(pl.Int64) if f"{a}_is_na" in flags else pl.lit(None, pl.Int64),
                n_distinct=value.n_unique(),
                min=value.min(),
                max=value.max(),
                most_frequent=value.drop_nulls().mode().first(),
                most_frequent_share=(value == value.drop_nulls().mode().first()).mean(),
            )
            .with_columns(annotation=pl.lit(a))
        )
    return (
        pl.concat(rows, how="vertical_relaxed")
        .join(anno_cfg.select("annotation", "label", "category"), on="annotation")
        .select("category", "label", "annotation", "variant_class", pl.exclude("category", "label", "annotation", "variant_class"))
        .sort("category", "label", "variant_class")
    )


AM_PLUS_LOFTEE = "am_plus_loftee"  # baseline of `ukbbgym_variance_benchmark`
AM_PLUS_LOFTEE_LABEL = "AlphaMissense + LOFTEE"


def ukbbgym_variance_benchmark(
    cfg, models, genebass_scores, strata=("coding",), missing="drop", baselines=False, paired=False, reference=None
):
    """{stratum: per score the variance of the singleton (AC = 1) carrier mean phenotypes it
    captures within gene-trait units, pooled over units (`V_captured`, with a 95% CI from a
    bootstrap over units), next to the detectable variance `V_detect` (total minus sampling
    noise, the ceiling for any score; same for every score) and `F_captured` = V_captured /
    V_detect}. All scores are fitted on the same variants, in the units with at least min_n_pair
    of them. `strata`: STRATA names or {name: filter}.

    `missing`: "drop" fits the variants every score has a (possibly imputed) value for;
    "penalize" keeps all variants, and a score that does not apply to a variant (`_not_applicable`)
    gets its least deleterious value in the stratum, as in the ClinVar benchmark.
    `baselines`: adds, on the coding stratum, LOFTEE HC (0/1) and AlphaMissense + LOFTEE (1 for
    LOFTEE HC, AlphaMissense for missense, 0 otherwise).
    `paired`: the same resamples of the gene-trait units for every score (`_paired_unit_bootstrap`),
    which adds the CI of F_captured (`F_low`, `F_high`) and the paired difference of `reference`
    (a score, default the first of `models`) minus each score, as captured variance (`V_diff`) and
    as share of the detectable variance (`F_diff`), with CIs (`*_low`, `*_high`)."""
    if missing not in ("drop", "penalize"):
        raise ValueError(f"missing must be 'drop' or 'penalize', not {missing!r}")
    s = cfg["ukbbgym_variance"]
    lf = (
        pl.scan_parquet(cfg["paths"]["genebass_master"])
        .join(genebass_scores.lazy(), on=["id", "region"], how="left")
        .filter(SNP if s["only_snps"] else pl.lit(True))
    )
    names = lf.collect_schema().names()
    noise = trait_noise(cfg).select("phenotype", "sigma2")
    strata, out = _strata(strata), {}
    for st in strata:
        anno_cfg = benchmark_anno_config(cfg, models, "ukbbgym_variance", st)
        tools = sorted(a for a in anno_cfg["annotation"] if a in names)
        info = anno_cfg.select("annotation", "label", "color")
        with_baselines = baselines and st == "coding"
        baseline_cols = ["loftee_hc", "consequence_missense_variant"] if with_baselines else []
        has_value = [pl.col(a).is_not_null() & pl.col(a).cast(pl.Float64).is_finite() for a in tools]
        df = (
            lf.filter(
                strata[st], pl.col("AC") == 1,
                pl.col("mean_pheno_value").is_not_null(), pl.col("mean_pheno_value").is_finite(),
                *(has_value if missing == "drop" else []),
            )
            .select("region", "phenotype", pl.col("mean_pheno_value").cast(pl.Float64).alias("beta"),
                    *[
                        pl.col(a).cast(pl.Float64) if missing == "drop"
                        else pl.when(~_not_applicable(a, names)).then(pl.col(a).cast(pl.Float64)).alias(a)
                        for a in tools
                    ],
                    *[pl.col(c).fill_null(0).alias(f"is_{c}") for c in baseline_cols])
            .collect()
        )
        if missing == "penalize":
            n_filled = df.select(pl.col(tools).null_count()).row(0, named=True)
            assert all(n_filled[m] == 0 for m in models), "singletons without a PERLoF score"
            tools = [a for a in tools if n_filled[a] < df.height]  # a score that rates no variant is left out
            df = orient_and_penalize(df, tools, directions(anno_cfg))
            print(f"ukbbgym_variance / {st}: penalized values per score: "
                  + ", ".join(f"{a} {n_filled[a] / df.height:.1%}" for a in tools if n_filled[a]))
        if with_baselines:
            plof_info = anno_config(cfg["scores_config"], {"plof"}, []).filter(pl.col("annotation") == "loftee_hc")
            df = df.with_columns(loftee_hc=(pl.col("is_loftee_hc") == 1).cast(pl.Float64))
            added = ["loftee_hc"]
            if "am_pathogenicity" in tools:
                df = df.with_columns(
                    pl.when(pl.col("is_loftee_hc") == 1).then(1.0)
                    .when(pl.col("is_consequence_missense_variant") == 1).then(pl.col("am_pathogenicity"))
                    .otherwise(0.0).alias(AM_PLUS_LOFTEE)
                )
                added.append(AM_PLUS_LOFTEE)
            else:
                print(f"ukbbgym_variance / {st}: no am_pathogenicity among the scores, {AM_PLUS_LOFTEE} left out")
            tools = [*tools, *added]
            info = pl.concat([
                info,
                plof_info.select("annotation", "label", "color"),
                # no color of its own in configs/benchmarks.yaml: the one of LOFTEE HC
                plof_info.select(pl.lit(AM_PLUS_LOFTEE).alias("annotation"), pl.lit(AM_PLUS_LOFTEE_LABEL).alias("label"), "color"),
            ]).filter(pl.col("annotation").is_in(tools))
        df = (
            df.join(noise, on="phenotype", how="inner")
            .filter(pl.len().over("region", "phenotype") >= s["min_n_pair"])
            .sort("region", "phenotype")
        )
        n_units = df.select("region", "phenotype").n_unique()
        if n_units < cfg["min_units"]:
            print(f"ukbbgym_variance / {st}: {n_units} units, skipped")
            out[st] = None
            continue
        w, detect, captured = _variance_components(df, tools)
        if paired:
            reference_tool = reference or list(models)[0]
            (v_detect, detect_low, detect_high), boot = _paired_unit_bootstrap(
                w, detect, captured, tools.index(reference_tool), s["n_boot"], s["seed"]
            )
            rows = [
                {"annotation": a, "V_captured": boot["V_captured"][0][i], "ci_low": boot["V_captured"][1][i],
                 "ci_high": boot["V_captured"][2][i], "F_captured": boot["F_captured"][0][i],
                 "F_low": boot["F_captured"][1][i], "F_high": boot["F_captured"][2][i],
                 "V_diff": boot["V_diff"][0][i], "V_diff_low": boot["V_diff"][1][i], "V_diff_high": boot["V_diff"][2][i],
                 "F_diff": boot["F_diff"][0][i], "F_diff_low": boot["F_diff"][1][i], "F_diff_high": boot["F_diff"][2][i],
                 "reference": reference_tool}
                for i, a in enumerate(tools)
            ]
        else:
            v_detect, detect_low, detect_high = _unit_bootstrap(w, detect, s["n_boot"], s["seed"])
            rows = []
            for i, a in enumerate(tools):
                v, low, high = _unit_bootstrap(w, captured[:, i], s["n_boot"], s["seed"] + 1 + i)
                rows.append({"annotation": a, "V_captured": v, "ci_low": low, "ci_high": high, "F_captured": v / v_detect})
        out[st] = (
            pl.DataFrame(rows)
            .join(info, on="annotation", how="left")
            .with_columns(V_detect=pl.lit(v_detect), V_detect_low=pl.lit(detect_low), V_detect_high=pl.lit(detect_high),
                          n_units=pl.lit(n_units), n_variants=pl.lit(df.height))
            .sort("V_captured", descending=True)
        )
        print(f"ukbbgym_variance / {st}: {n_units} gene-trait pairs, {df.height} singletons, {len(tools)} scores; "
              f"detectable variance {v_detect:.4f} [{detect_low:.4f}, {detect_high:.4f}]")
    return out


def proteingym_benchmark(cfg, models, proteingym_scores, strata=DEFAULT_STRATA):
    """{stratum: per (gene, assay, score) Spearman rho with the DMS score (`value`)}, on the
    (gene, assay) units with more than min_variants variants that every score rates
    (`filter_covered`)."""
    s = cfg["proteingym"]
    # the scores were computed on `chr`-prefixed ids (see score_all)
    pg = (
        pl.read_parquet(cfg["paths"]["proteingym"])
        .with_columns(id_chr=pl.concat_str(pl.lit("chr"), pl.col("id")))
        .join(proteingym_scores.rename({"id": "id_chr"}), on=["id_chr", "region"], how="left")
    )
    index = ["file_name", "exp_readout", "id", "region", "dms_score"]
    strata, out = _strata(strata), {}
    for st in strata:
        anno_cfg = benchmark_anno_config(cfg, models, "proteingym", st)
        tools = [a for a in anno_cfg["annotation"] if a in pg.columns]
        long = pg.filter(strata[st]).select(*index, *tools).unpivot(
            index=index, on=tools, variable_name="annotation", value_name="annotation_score"
        )
        corr = proteingym_unit_correlations(long, directions(anno_cfg), s["constant_score_as_zero"])
        corr = filter_covered(corr, group_col=["region", "file_name", "exp_readout"],
                              n_variants_col="n_variants", min_variants=s["min_variants"])
        out[st] = _finish(corr.select("region", "file_name", "annotation", "value"), anno_cfg, "proteingym", st, cfg["min_units"])
    return out


def _tools_in(path, scores_config, models):
    """The scores of configs/benchmarks.yaml (all categories) that are columns of `path`."""
    names = pl.scan_parquet(path).collect_schema().names()
    all_scores = anno_config(scores_config, set(yaml.safe_load(open(scores_config))["variant_scores"]), models)
    return [a for a in all_scores["annotation"] if a in names and a not in models]


def _stratum_cols(tools):
    """STRATUM_COLS not already among the scores (loftee_hc is both)."""
    return [c for c in STRATUM_COLS if c not in tools]


def load_clinvar(cfg, models, clinvar_scores):
    """ClinVar SNPs (id, region) that are P/LP (label True) or B/LB (label False), with
    STRATUM_COLS, PLDDT_COLS, every configs/benchmarks.yaml score in the file and the
    PERLoF scores."""
    s, path = cfg["clinvar"], cfg["paths"]["clinvar"]
    tools = _tools_in(path, cfg["scores_config"], models)
    sig = pl.col("clinical_significance").fill_null("")
    df = (
        pl.scan_parquet(path)
        .filter(SNP if s["only_snps"] else pl.lit(True))
        .with_columns(label=sig.str.contains_any(s["patho_labels"]), benign=sig.str.contains_any(s["benign_labels"]))
        .filter(pl.col("label") | pl.col("benign"))
        .select("id", "region", "label", *_stratum_cols(tools), *PLDDT_COLS,
                *[pl.col(a).cast(pl.Float64) for a in tools])
        .join(clinvar_scores.lazy(), on=["id", "region"], how="left")
        .collect()
    )
    assert df.select(pl.col(list(models)).null_count()).sum_horizontal().item() == 0, "ClinVar variants without a PERLoF score"
    return df


def load_omim(cfg, models, omim_scores):
    """The songlab/omim variants (label True: OMIM pathogenic, False: gnomAD common) with
    their (id, region) rows in the annotation of the songlab sets (only rows in a gene): STRATUM_COLS, every
    configs/benchmarks.yaml score in the annotation and the PERLoF scores."""
    path = cfg["paths"]["gpn_star_anno"]
    tools = _tools_in(path, cfg["scores_config"], models)
    bench = load_benchmark(cfg["paths"]["gpn_msa_data_dir"], "omim", "chr")[0].select("id", "label")
    df = (
        pl.scan_parquet(path)
        .filter(pl.col("region").is_not_null())
        .select("id", "region", *_stratum_cols(tools), *[pl.col(a).cast(pl.Float64) for a in tools])
        .join(bench.lazy(), on="id", how="inner")
        .join(omim_scores.lazy(), on=["id", "region"], how="left")
        .collect()
    )
    n_pos = bench["label"].sum()
    print(f"OMIM: {df.filter('label')['id'].n_unique()} of {n_pos} pathogenic and "
          f"{df.filter(~pl.col('label'))['id'].n_unique()} of {bench.height - n_pos} common variants are in a gene")
    assert df.select(pl.col(list(models)).null_count()).sum_horizontal().item() == 0, "OMIM variants without a PERLoF score"
    return df


def load_cosmic(cfg, models, cosmic_scores):
    """The COSMIC variants (label True) with their (id, region) rows (`_cosmic_rows`):
    STRATUM_COLS, every configs/benchmarks.yaml score in the annotation and the PERLoF
    scores."""
    return _load_rows(cfg, models, _cosmic_rows(cfg), cfg["paths"]["cosmic_anno"], cosmic_scores, True, "COSMIC")


def load_gnomad_common(cfg, models, gnomad_scores):
    """The gnomAD common variants (label False) in the genes with a COSMIC variant
    (`_gnomad_common_rows`), with STRATUM_COLS, the scores and the PERLoF scores."""
    return _load_rows(cfg, models, _gnomad_common_rows(cfg), cfg["paths"]["gpn_star_anno"], gnomad_scores, False, "gnomAD common")


def _load_rows(cfg, models, rows, path, scores, label, name):
    tools = _tools_in(path, cfg["scores_config"], models)
    df = (
        rows.select("id", "region", *_stratum_cols(tools), *[pl.col(a).cast(pl.Float64) for a in tools])
        .with_columns(label=pl.lit(label))
        .join(scores.lazy(), on=["id", "region"], how="left")
        .collect()
    )
    print(f"{name}: {df['id'].n_unique()} variants, {df.height} (id, region) rows, {df['region'].n_unique()} genes")
    assert df.select(pl.col(list(models)).null_count()).sum_horizontal().item() == 0, f"{name} variants without a PERLoF score"
    return df


def _pos_vs_neg(pos, neg):
    """Positives and negatives in one table, on the columns both have; negatives that are
    also positives are dropped."""
    neg = neg.filter(~pl.col("id").is_in(pos["id"].implode()))
    cols = [c for c in pos.columns if c in neg.columns]
    return pl.concat([pos.select(cols), neg.select(cols)], how="vertical_relaxed")


def _inside_vs_outside(per_side, unit_cols):
    """One row per (unit, annotation) with `value` of both sides of `per_side` (unit_cols,
    annotation, inside [bool], value) as `inside` and `outside`, and `value` = inside -
    outside; only those with a value on both sides."""
    return (
        per_side.with_columns(side=pl.when("inside").then(pl.lit("inside")).otherwise(pl.lit("outside")))
        .pivot(on="side", index=[*unit_cols, "annotation"], values="value")
        .drop_nulls(["inside", "outside"])
        .with_columns(value=pl.col("inside") - pl.col("outside"))
    )


def proteingym_plddt_benchmark(cfg, models, proteingym_scores):
    """Per (gene, assay, score) Spearman rho with the DMS score over the missense variants
    in structured regions (`inside`, AlphaFold pLDDT > 70) and over those outside
    (`outside`); `value` = inside - outside. Variants without a pLDDT are left out; only
    (gene, assay) units with more than proteingym_plddt.min_variants variants on both sides,
    for every score."""
    s = cfg["proteingym"]
    anno_cfg = benchmark_anno_config(cfg, models, "proteingym")
    pg = (
        pl.read_parquet(cfg["paths"]["proteingym"])
        .filter(pl.col("consequence_missense_variant") == 1, HAS_PLDDT)
        .with_columns(id_chr=pl.concat_str(pl.lit("chr"), pl.col("id")), inside=STRUCTURED)
        .join(proteingym_scores.rename({"id": "id_chr"}), on=["id_chr", "region"], how="left")
    )
    tools = [a for a in anno_cfg["annotation"] if a in pg.columns]
    index = ["file_name", "exp_readout", "id", "region", "dms_score", "inside"]
    long = pg.select(*index, *tools).unpivot(index=index, on=tools, variable_name="annotation", value_name="annotation_score")
    corr = proteingym_unit_correlations(long, directions(anno_cfg), s["constant_score_as_zero"], extra_group_cols=["inside"])
    corr = corr.filter(pl.col("n_variants") > cfg["proteingym_plddt"]["min_variants"])
    per_unit = filter_covered(_inside_vs_outside(corr, ["region", "file_name"]), ["region", "file_name"])
    return _finish(per_unit, anno_cfg, "proteingym_plddt", "missense", cfg["min_units"])


def clinvar_plddt_benchmark(cfg, models, clinvar):
    """Per (gene, score) auROC of ClinVar P/LP vs. B/LB over the missense variants in
    structured regions (`inside`, AlphaFold pLDDT > 70) and over those outside (`outside`);
    `value` = inside - outside. Variants without a pLDDT are left out; only genes with at
    least clinvar_plddt.min_pos P/LP and min_neg B/LB variants on both sides. `clinvar`:
    `load_clinvar`."""
    s = cfg["clinvar_plddt"]
    anno_cfg = benchmark_anno_config(cfg, models, "clinvar_plddt")
    tools = [a for a in anno_cfg["annotation"] if a in clinvar.columns]
    df = clinvar.filter(pl.col("consequence_missense_variant") == 1, HAS_PLDDT)
    sides = []
    for inside in (True, False):
        d = df.filter(STRUCTURED == inside)
        kept = [a for a in tools if d[a].is_not_null().any()]
        long = orient_and_penalize(d, kept, directions(anno_cfg)).unpivot(
            index=["id", "region", "label"], on=kept, variable_name="annotation", value_name="score"
        )
        sides.append(per_gene_auroc(long, s["min_pos"], s["min_neg"]).with_columns(inside=pl.lit(inside)))
    per_unit = _inside_vs_outside(pl.concat(sides).select("region", "annotation", "inside", "value"), ["region"])
    return _finish(per_unit, anno_cfg, "clinvar_plddt", "missense", cfg["min_units"])


def _auroc_benchmark(cfg, models, name, section, df, strata):
    """{stratum: per_gene_auroc of `df`} with the thresholds of cfg[section] and the scores
    of the stratum (`benchmark_anno_config`)."""
    s, out = cfg[section], {}
    for st, flt in _strata(strata).items():
        anno_cfg = benchmark_anno_config(cfg, models, section, st)
        tools = [a for a in anno_cfg["annotation"] if a in df.columns]
        per_gene = _auroc_by_stratum(df, tools, directions(anno_cfg), {st: flt}, s["min_pos"], s["min_neg"])[st]
        out[st] = _finish(per_gene, anno_cfg, name, st, cfg["min_units"])
    return out


def clinvar_benchmark(cfg, models, clinvar, strata=DEFAULT_STRATA):
    """{stratum: per (gene, score) auROC of ClinVar P/LP vs. B/LB (`value`)}."""
    return _auroc_benchmark(cfg, models, "clinvar", "clinvar", clinvar, strata)


def omim_vs_clinvar_benign_benchmark(cfg, models, omim, clinvar, strata=DEFAULT_STRATA):
    """{stratum: per (gene, score) auROC of OMIM pathogenic vs. ClinVar B/LB (`value`)}, on
    the scores both tables have. ClinVar B/LB variants that are OMIM pathogenic are dropped."""
    df = _pos_vs_neg(omim.filter("label"), clinvar.filter(~pl.col("label")))
    return _auroc_benchmark(cfg, models, "omim_vs_clinvar_benign", "omim", df, strata)


def omim_vs_gnomad_benchmark(cfg, models, omim, strata=DEFAULT_STRATA):
    """{stratum: per (gene, score) auROC of OMIM pathogenic vs. gnomAD common (`value`)}."""
    return _auroc_benchmark(cfg, models, "omim_vs_gnomad", "omim", omim, strata)


def cosmic_vs_clinvar_benign_benchmark(cfg, models, cosmic, clinvar, strata=DEFAULT_STRATA):
    """{stratum: per (gene, score) auROC of frequent COSMIC variants vs. ClinVar B/LB
    (`value`)}, on the scores both tables have."""
    df = _pos_vs_neg(cosmic, clinvar.filter(~pl.col("label")))
    return _auroc_benchmark(cfg, models, "cosmic_vs_clinvar_benign", "cosmic", df, strata)


def cosmic_vs_gnomad_benchmark(cfg, models, cosmic, gnomad_common, strata=DEFAULT_STRATA):
    """{stratum: per (gene, score) auROC of frequent COSMIC variants vs. gnomAD common
    (`value`)}, on the scores both tables have."""
    df = _pos_vs_neg(cosmic, gnomad_common)
    return _auroc_benchmark(cfg, models, "cosmic_vs_gnomad", "cosmic", df, strata)


def load_traitgym(cfg, models, traitgym_scores):
    """{benchmark: one row per TraitGym variant (id, label, scores, PERLoF versions)}.
    Each score is oriented (higher = more deleterious) and takes its most deleterious
    value over the variant's genes. A variant in no gene has no PERLoF score (null)."""
    anno_cfg = benchmark_anno_config(cfg, models, "traitgym")
    dirs = directions(anno_cfg)
    tools = [a for a in anno_cfg["annotation"] if a not in models]
    rows = _traitgym_rows(cfg).select("id", *tools).collect()
    per_variant = collapse_regions(rows, tools, dirs).join(
        collapse_regions(traitgym_scores, list(models), dirs), on="id", how="left"
    )
    return {name: t.join(per_variant, on="id", how="left") for name, t in _traitgym_tables(cfg).items()}


def traitgym_benchmark(cfg, models, traitgym):
    """{benchmark: per score the AUPRC over all variants (`mean`) with a 95% CI from
    class-stratified bootstrap resamples (`ci_low`, `ci_high`), best first}, as in GPN-Star
    Fig. 2e, 2g. A score without a value for a variant gets its least deleterious value
    (penalized), so every score is rated on all variants."""
    anno_cfg = benchmark_anno_config(cfg, models, "traitgym")
    info = anno_cfg.select("annotation", "label", "color")
    out = {}
    for name, df in traitgym.items():
        scores = [a for a in anno_cfg["annotation"] if a in df.columns]
        res = evaluate(df, scores, "AUPRC", mode="penalized", n_boot=cfg["traitgym"]["n_boot"])
        out[name] = (
            res.select(pl.col("score").alias("annotation"), pl.col("value").alias("mean"), "ci_low", "ci_high", "n_pos", "n_neg")
            .join(info, on="annotation", how="left")
            .sort("mean", descending=True)
        )
        print(f"{name}: {res['n_pos'][0]} vs. {res['n_neg'][0]} variants, {out[name].height} scores; "
              f"without a PERLoF score: {df.select(pl.col(list(models)[0]).is_null().mean()).item():.1%}")
    return out


# ── Plots ─────────────────────────────────────────────────────────────────

THEME = theme_minimal() + theme(
    axis_title=element_text(size=12),
    axis_text=element_text(size=11),
    plot_background=element_rect(fill="white", color="white"),
)


def _ordered(df, summary):
    """`df` as pandas with `label` a categorical in the order of `summary` (best on top
    after coord_flip)."""
    df = df.to_pandas()
    df["label"] = pd.Categorical(df["label"], categories=summary["label"].to_list()[::-1], ordered=True)
    return df


def heatmap_plot(per_unit, unit_cols, alpha=0.05, title=""):
    """Pairwise head-to-head heatmap: mean(Y) - mean(X) on the shared units, stars for the
    Wilcoxon p-value, scores in `pairwise_order`. Returns (plot, order)."""
    ordered, diff, pval = pairwise_order(per_unit, unit_cols, alpha)
    to_label = dict(per_unit.select("annotation", "label").unique().iter_rows())
    labels = [to_label[t] for t in ordered]

    def stars(p):
        return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""

    heat = pd.DataFrame([
        {
            "x": to_label[x],
            "y": to_label[y],
            "mean_diff": 0.0 if x == y else diff[(y, x)],
            "sig": "" if x == y else stars(pval[frozenset((x, y))]),
        }
        for x, y in itertools.product(ordered, repeat=2)
    ])
    heat["x"] = pd.Categorical(heat["x"], categories=labels, ordered=True)
    heat["y"] = pd.Categorical(heat["y"], categories=labels[::-1], ordered=True)
    n = len(ordered)
    p = (
        ggplot(heat, aes(x="x", y="y", fill="mean_diff"))
        + geom_tile(color="#FFFFFF", size=0.5)
        + geom_text(aes(label="sig"), color="black", size=10, va="center")
        + scale_fill_gradient2(low="#2C7BB6", mid="#FFFFFF", high="#D7191C", midpoint=0)
        + labs(subtitle=title, x="Tool X", y="Tool Y", fill="Tool Y − X\n(avg Spearman ρ)")
        + THEME
        + theme(
            figure_size=(n * 0.4 + 1.5, n * 0.4 + 2.5),
            aspect_ratio=1,
            axis_text_x=element_text(rotation=45, hjust=1),
            panel_grid=element_blank(),
            legend_position="bottom",
            legend_text=element_text(size=10),
        )
    )
    return p, ordered


def point_ci_plot(summary, xlab, title="", order=None, ref=None):
    """Mean +- CI per score as points, best on top (or in `order`, best first); a dashed
    line at `ref` (e.g. 0.5 for auROC)."""
    if order is not None:
        summary = summary.with_columns(pl.col("annotation").cast(pl.Enum(order))).sort("annotation")
    df = _ordered(summary, summary)
    p = (
        ggplot(df, aes(x="label", y="mean"))
        + geom_errorbar(aes(ymin="ci_low", ymax="ci_high"), width=0.0001, color="black")
        + geom_point(aes(fill="color"), color="black", size=4, stroke=0.5)
        + scale_fill_identity()
        + coord_flip()
        + labs(x="", y=xlab, title=title)
        + THEME
        + theme(figure_size=(7, summary.height * 0.35 + 1))
    )
    if ref is not None:
        p += geom_hline(yintercept=ref, linetype="dashed", color="grey")
    return p


def box_plot(per_unit, summary, xlab, title="", ref=None):
    """Per-unit values per score, best mean on top; the mean as a white diamond and a
    dashed line at `ref` (e.g. 0.5 for auROC)."""
    p = (
        ggplot(_ordered(per_unit, summary), aes(x="label", y="value"))
        + geom_boxplot(aes(fill="color"), outlier_size=0.5, outlier_alpha=0.4, width=0.7)
        + geom_point(aes(y="mean"), data=_ordered(summary, summary), shape="D", fill="white", color="black", size=2)
        + scale_fill_identity()
        + coord_flip()
        + labs(x="", y=xlab, title=title)
        + THEME
        + theme(figure_size=(7, summary.height * 0.35 + 1.5))
    )
    if ref is not None:
        p += geom_hline(yintercept=ref, linetype="dashed", color="grey")
    return p


def bar_ci_plot(summary, xlab, title="", ylim=None):
    """Mean +- CI per score as bars, best on top; `ylim` crops the value axis."""
    return (
        ggplot(_ordered(summary, summary), aes(x="label", y="mean", fill="color"))
        + geom_col()
        + geom_errorbar(aes(ymin="ci_low", ymax="ci_high"), width=0.3)
        + scale_fill_identity()
        + coord_flip(ylim=ylim)
        + labs(x="", y=xlab, title=title)
        + THEME
        + theme(figure_size=(7, summary.height * 0.3 + 1.5))
    )


def scatter_ci_plot(x_summary, y_summary, xlab, ylab, title=""):
    """One point per score in both summaries: x mean vs. y mean, with both CIs."""
    df = x_summary.select("annotation", "label", "color", *[pl.col(c).alias(f"x_{c}") for c in ["mean", "ci_low", "ci_high"]]).join(
        y_summary.select("annotation", *[pl.col(c).alias(f"y_{c}") for c in ["mean", "ci_low", "ci_high"]]), on="annotation"
    ).to_pandas()
    return (
        ggplot(df, aes(x="x_mean", y="y_mean"))
        + geom_errorbar(aes(ymin="y_ci_low", ymax="y_ci_high"), width=0.0001, color="grey")
        + geom_errorbarh(aes(xmin="x_ci_low", xmax="x_ci_high"), height=0.0001, color="grey")
        + geom_point(aes(fill="color"), color="black", size=3.5, stroke=0.5)
        + geom_text(aes(label="label"), size=8, ha="left", va="bottom", nudge_x=0.004, nudge_y=0.002)
        + scale_fill_identity()
        + labs(x=xlab, y=ylab, title=title)
        + THEME
        + theme(figure_size=(7, 6))
    )


def proteingym_vs_clinvar_plot(cfg, proteingym, clinvar, title=""):
    """One point per score in both benchmarks: ClinVar mean per-gene auROC (x) vs. ProteinGym
    mean Spearman rho (y), with both CIs. `proteingym`, `clinvar`: the per-unit values of one
    stratum each (e.g. proteingym_benchmark(...)["missense"], clinvar_benchmark(...)["coding"]);
    None if either was skipped."""
    if proteingym is None or clinvar is None:
        return None
    ci = cfg["ci_width"]
    return scatter_ci_plot(
        summarize(clinvar, ci), summarize(proteingym, ci),
        f"ClinVar mean per-gene auROC (± {ci} s.e.m.)",
        f"ProteinGym mean Spearman ρ (± {ci} s.e.m.)", title,
    )


AUROC_REF = 0.5


def _auroc_ylim(summary):
    return (min(AUROC_REF, summary["ci_low"].min() - 0.02), 1)


PLOT_KINDS = ("barplot", "boxplot", "pointplot")  # the per-unit benchmarks
UKBBGYM_PLOTS = ("heatmap", "pointplot")           # UKBBGym


def figure(cfg, results, name, stratum, kind="barplot"):
    """One plot of one benchmark and stratum, from `results` ({benchmark: {stratum:
    per_unit or None}}); None if the stratum was skipped. `kind`: for UKBBGym "heatmap"
    (pairwise comparison) or "pointplot" (mean +- CI, best mean on top); for the
    other per-unit benchmarks "barplot" (mean +- CI as bars), "boxplot" (per-unit values)
    or "pointplot" (mean +- CI as points). ProteinGym vs. ClinVar is always a scatter
    (`proteingym_vs_clinvar_plot`, ClinVar of `stratum`)."""
    allowed = UKBBGYM_PLOTS if name == "ukbbgym" else PLOT_KINDS
    if name != "pg_vs_clinvar" and kind not in allowed:
        raise ValueError(f"{name}: kind must be one of {allowed}, not {kind!r}")
    ci, title = cfg["ci_width"], f"{TITLES[name]}\n{STRATUM_LABELS.get(stratum, stratum)}"
    if name == "pg_vs_clinvar":
        # ProteinGym is missense only: its missense stratum (or coding, if that was computed)
        pg = results["proteingym"].get("missense")
        pg = results["proteingym"].get("coding") if pg is None else pg
        return proteingym_vs_clinvar_plot(cfg, pg, results["clinvar"].get(stratum), title)
    per_unit = results[name].get(stratum)
    if per_unit is None:
        return None
    summary = summarize(per_unit, ci)
    n = per_unit.select(UNITS[name]).n_unique()
    units = f"{n} {UNIT_NAMES.get(name, 'genes')}"
    if name == "ukbbgym":
        if kind == "heatmap":
            return heatmap_plot(per_unit, UNITS[name], cfg["ukbbgym"]["alpha"], f"{title} — {units}")[0]
        return point_ci_plot(summary, f"Mean Spearman ρ with variant effect (± {ci} s.e.m.)\n({units})", title)
    if name == "proteingym":
        xlab, ref, ylim = "Spearman ρ with DMS score", 0, None
    else:
        xlab, ref, ylim = "per-gene auROC", AUROC_REF, _auroc_ylim(summary)
    if kind == "boxplot":
        return box_plot(per_unit, summary, f"{xlab} ({units})", title, ref=ref)
    if kind == "pointplot":
        return point_ci_plot(summary, f"Mean {xlab} (± {ci} s.e.m.)\n({units})", title, ref=ref)
    return bar_ci_plot(summary, f"Mean {xlab} (± {ci} s.e.m.)\n({units})", title, ylim=ylim)


def figures(cfg, results, name, strata=DEFAULT_STRATA, kind="barplot"):
    """{stratum: plot} of one benchmark (`figure`) for every stratum in `strata` (names)
    that has one."""
    plots = {st: figure(cfg, results, name, st, kind) for st in strata}
    for st in [st for st, p in plots.items() if p is None]:
        print(f"{name} / {st}: no plot (stratum skipped)")
    return {st: p for st, p in plots.items() if p is not None}


# the multi-panel figure (`grid_figure`): rows of benchmarks, lettered a, b, ...
GRID = [["clinvar", "proteingym", "pg_vs_clinvar"], ["omim_vs_gnomad", "cosmic_vs_gnomad"]]


def grid_figure(cfg, results, stratum="coding", kind="barplot", grid=GRID, figure_size=(20, 12)):
    """The panels of `grid` for one stratum in one figure (a plotnine composition), each
    titled with its letter and benchmark; `kind` as in `figure` (the scatter stays a
    scatter). A panel whose benchmark was skipped (or not computed) is left empty."""
    letters = iter("abcdefghijklmnopqrstuvwxyz")
    ncol = max(len(row) for row in grid)
    rows = []
    for row in grid:
        panels = []
        for name in row:
            letter = next(letters)
            needs = ["proteingym", "clinvar"] if name == "pg_vs_clinvar" else [name]
            p = figure(cfg, results, name, stratum, kind) if all(b in results for b in needs) else None
            if p is None:
                print(f"{letter} ({name}): nothing for stratum {stratum!r}, left empty")
                panels.append(plot_spacer())
                continue
            panels.append(
                p
                + labs(title=f"{letter}   {TITLES[name]}")
                + theme(plot_title=element_text(ha="left", weight="bold", size=13))
            )
        rows.append(Beside(panels + [plot_spacer()] * (ncol - len(panels))))
    # a composition takes its size from its last plot
    return Stack(rows) + theme(figure_size=figure_size)


DETECTABLE_COLOR = "#4D4D4D"


def variance_explained_plot(res, title="", show_detectable=True):
    """Pooled variance per score of `ukbbgym_variance_benchmark` (one stratum): each
    score's captured variance with its bootstrap CI, after a first bar for the detectable
    variance (the ceiling; not with `show_detectable=False`); the right axis gives them as
    % of the detectable variance. Returns a matplotlib figure (plotnine has no secondary
    axis)."""
    v_detect = res["V_detect"][0]
    detectable = pd.DataFrame([{"label": "Detectable", "V": v_detect, "low": res["V_detect_low"][0],
                                "high": res["V_detect_high"][0], "color": DETECTABLE_COLOR}])
    df = pd.concat([
        *([detectable] if show_detectable else []),
        res.select("label", pl.col("V_captured").alias("V"), pl.col("ci_low").alias("low"),
                   pl.col("ci_high").alias("high"), "color").to_pandas(),
    ])
    df["label"] = pd.Categorical(df["label"], categories=df["label"].tolist(), ordered=True)
    p = (
        ggplot(df, aes(x="label", y="V", fill="color"))
        + geom_col()
        + geom_errorbar(aes(ymin="low", ymax="high"), width=0.3)
        + geom_hline(yintercept=0, linetype="dotted")
        + scale_fill_identity()
        + labs(x="", y=f"Variance of singleton effects ({res['n_units'][0]} gene-trait pairs)", title=title)
        + THEME
        + theme(figure_size=(0.32 * len(df) + 1.5, 6), axis_text_x=element_text(rotation=45, ha="right"))
    )
    fig = p.draw()
    sec = fig.axes[0].secondary_yaxis(
        "right", color="gray", functions=(lambda v: v / v_detect * 100, lambda pct: pct / 100 * v_detect)
    )
    sec.set_ylabel("% of detectable variance")
    return fig


def variance_explained_pointplot(res, title="", show_detectable=False):
    """The captured variance per score of `ukbbgym_variance_benchmark` (one stratum) with
    its bootstrap CI as points, best on top (as the UKBBGym correlation point plot). The
    detectable variance (the ceiling) is given in the axis label; `show_detectable` also
    draws it as the top row (it is several times larger than what any score captures, so
    the scores then sit close together)."""
    summary = res.select("annotation", "label", "color", pl.col("V_captured").alias("mean"), "ci_low", "ci_high")
    if show_detectable:
        detectable = pl.DataFrame({
            "annotation": ["detectable"], "label": ["Detectable"], "color": [DETECTABLE_COLOR],
            "mean": [res["V_detect"][0]], "ci_low": [res["V_detect_low"][0]], "ci_high": [res["V_detect_high"][0]],
        })
        summary = pl.concat([detectable, summary])
    xlab = (f"Captured variance of singleton effects (95% bootstrap CI)\n"
            f"detectable: {res['V_detect'][0]:.3f} [{res['V_detect_low'][0]:.3f}, {res['V_detect_high'][0]:.3f}], "
            f"{res['n_units'][0]} gene-trait pairs")
    return point_ci_plot(summary, xlab, title, ref=0)


def traitgym_plot(summary, name, kind="barplot"):
    """AUPRC with bootstrap CI per score of one TraitGym benchmark (`traitgym_benchmark`),
    as "barplot" or "pointplot" (there is no per-unit distribution for a box plot)."""
    if kind not in ("barplot", "pointplot"):
        raise ValueError(f"{name}: kind must be 'barplot' or 'pointplot', not {kind!r}")
    n_pos, n_neg = summary["n_pos"][0], summary["n_neg"][0]
    xlab = f"AUPRC (95% bootstrap CI)\n({n_pos} vs. {n_neg} variants)"
    title = TITLES[name].replace(": ", "\n", 1)
    if kind == "pointplot":
        return point_ci_plot(summary, xlab, title, ref=n_pos / (n_pos + n_neg))  # ref: a random score
    return bar_ci_plot(summary, xlab, title)


def plddt_scatter_plot(summary, threshold=70, title="", metric="Mean Spearman ρ", inside="≥", outside="<"):
    """Per score: mean of `metric` inside structured regions (x) vs. outside (y). `inside`
    / `outside`: the comparison signs of the axis labels (pLDDT `inside` threshold)."""
    df = summary.to_pandas()
    return (
        ggplot(df, aes(x="inside_mean", y="outside_mean"))
        # + geom_errorbar(aes(ymin="outside_ci_low", ymax="outside_ci_high"), width=0, color="grey")
        # + geom_errorbarh(aes(xmin="inside_ci_low", xmax="inside_ci_high"), height=0, color="grey")
        + geom_point(aes(fill="color"), color="black", size=3.5, stroke=0.5)
        + geom_text(aes(label="label"), size=8, ha="left", va="bottom", nudge_x=0.0001, nudge_y=0.0001)
        + scale_fill_identity()
        + labs(x=f"{metric}, pLDDT {inside} {threshold}", y=f"{metric}, pLDDT {outside} {threshold}", title=title)
        + THEME
        + theme(figure_size=(7, 6))
    )


def plddt_diff_plot(summary, ci_width=1.96, title="", metric="Mean Spearman ρ"):
    """Per score: mean paired difference of `metric` inside - outside structured regions +- CI."""
    s = summary.rename({"value_mean": "mean", "value_ci_low": "ci_low", "value_ci_high": "ci_high"})
    return point_ci_plot(s, f"{metric}, inside − outside structured regions (± {ci_width} s.e.m.)",
                         title, ref=0)


PLDDT_METRICS = {"ukbbgym_plddt": "Mean Spearman ρ with variant effect",
                 "proteingym_plddt": "Mean Spearman ρ with DMS score", "clinvar_plddt": "Mean per-gene auROC"}


def plddt_figure(cfg, per_unit, name, plot="scatter"):
    """The inside vs. outside structured regions plot of `ukbbgym_plddt_benchmark`,
    `proteingym_plddt_benchmark` or `clinvar_plddt_benchmark` (`name`: "ukbbgym_plddt" /
    "proteingym_plddt" / "clinvar_plddt"): "scatter"
    (mean inside vs. outside per score) or "diff" (mean paired difference +- CI). None if
    the benchmark had too few units."""
    if plot not in ("scatter", "diff"):
        raise ValueError(f"plot must be 'scatter' or 'diff', not {plot!r}")
    if per_unit is None:
        print(f"{name}: no plot (too few units)")
        return None
    ci = cfg["ci_width"]
    n = per_unit.select(UNITS[name]).n_unique()
    title = TITLES[name].replace(": ", "\n", 1) + f" — {n} {UNIT_NAMES.get(name, 'genes')}"
    summary = plddt_summary(per_unit, ci)
    if plot == "diff":
        return plddt_diff_plot(summary, ci, title, PLDDT_METRICS[name])
    if name == "ukbbgym_plddt":  # the master table's pLDDT, structured: >= threshold
        return plddt_scatter_plot(summary, cfg["ukbbgym_plddt"]["plddt_threshold"], title, PLDDT_METRICS[name])
    return plddt_scatter_plot(summary, 70, title, PLDDT_METRICS[name], inside=">", outside="≤")


PLDDT_PLOTS = ("scatter", "diff")


def ukbbgym_figure(cfg, ukbbgym, plddt, stratum="coding", plddt_plot="scatter", figure_size=(20, 9)):
    """a: the UKBBGym pairwise heatmap of `stratum` (`ukbbgym`: {stratum: per_unit});
    b: the scores inside vs. outside structured regions (`plddt`: ukbbgym_plddt_benchmark),
    as a scatter of the two means ("scatter") or their difference ("diff")."""
    if plddt_plot not in PLDDT_PLOTS:
        raise ValueError(f"plddt_plot must be one of {PLDDT_PLOTS}, not {plddt_plot!r}")
    title_theme = theme(plot_title=element_text(ha="left", weight="bold", size=13))
    panels = []
    per_unit = ukbbgym.get(stratum)
    if per_unit is None:
        print(f"a (ukbbgym): nothing for stratum {stratum!r}, left empty")
        panels.append(plot_spacer())
    else:
        n = per_unit.select(UNITS["ukbbgym"]).n_unique()
        heat, _ = heatmap_plot(per_unit, UNITS["ukbbgym"], cfg["ukbbgym"]["alpha"],
                               f"{STRATUM_LABELS[stratum]} — {n} gene-trait pairs")
        panels.append(heat + labs(title="a   UKBBGym") + title_theme)
    if plddt is None:
        print("b (ukbbgym_plddt): too few gene-trait pairs, left empty")
        panels.append(plot_spacer())
    else:
        ci, thr = cfg["ci_width"], cfg["ukbbgym_plddt"]["plddt_threshold"]
        summary = plddt_summary(plddt, ci)
        n = plddt.select(UNITS["ukbbgym_plddt"]).n_unique()
        p = plddt_scatter_plot(summary, thr) if plddt_plot == "scatter" else plddt_diff_plot(summary, ci)
        panels.append(
            p + labs(title=f"b   UKBBGym missense: pLDDT ≥ {thr} vs. < {thr}", subtitle=f"{n} gene-trait pairs")
            + title_theme
        )
    return Beside(panels) + theme(figure_size=figure_size)


# ── Run ───────────────────────────────────────────────────────────────────


def run(cfg, models=None, rerun=True, benchmarks=BENCHMARKS, strata=DEFAULT_STRATA, out_dir=None, kind="barplot"):
    """Score the PERLoF versions `models` (default: the config's) on every variant set
    `benchmarks` need, compute each benchmark for each stratum, and make the figures
    (`kind`: "boxplot" or "barplot" for the per-unit benchmarks, see `figures`).
    Returns (results {benchmark: {stratum: per_unit or None}}, figures {(benchmark, kind):
    {stratum: plot}}). With `out_dir`, writes <benchmark>_<stratum>.parquet (per unit) and
    <benchmark>_<kind>_<stratum>.svg."""
    models = models or cfg["deeprvat_models"]
    names = list(models)
    strata = {st: STRATA[st] for st in strata}
    benchmarks = list(benchmarks)
    if "pg_vs_clinvar" in benchmarks:  # needs both
        benchmarks = list(dict.fromkeys(["proteingym", "clinvar", *benchmarks]))
    sets = list(dict.fromkeys(s for b in benchmarks for s in NEEDS[b]))
    scores = score_all(cfg, models, rerun, sets)
    print(routing_table(models, sets))

    clinvar = load_clinvar(cfg, names, scores["clinvar"]) if "clinvar" in scores else None
    omim = load_omim(cfg, names, scores["omim"]) if "omim" in scores else None
    cosmic = load_cosmic(cfg, names, scores["cosmic"]) if "cosmic" in scores else None
    gnomad_common = load_gnomad_common(cfg, names, scores["gnomad_common"]) if "gnomad_common" in scores else None
    compute = {
        "ukbbgym": lambda: ukbbgym_benchmark(cfg, names, scores.get("genebass"), strata),
        # scatter x axis: ProteinGym coding (all of it), whatever the strata
        "proteingym": lambda: proteingym_benchmark(cfg, names, scores.get("proteingym"), {**strata, "coding": STRATA["coding"]}),
        "clinvar": lambda: clinvar_benchmark(cfg, names, clinvar, strata),
        "omim_vs_clinvar_benign": lambda: omim_vs_clinvar_benign_benchmark(cfg, names, omim, clinvar, strata),
        "omim_vs_gnomad": lambda: omim_vs_gnomad_benchmark(cfg, names, omim, strata),
        "cosmic_vs_clinvar_benign": lambda: cosmic_vs_clinvar_benign_benchmark(cfg, names, cosmic, clinvar, strata),
        "cosmic_vs_gnomad": lambda: cosmic_vs_gnomad_benchmark(cfg, names, cosmic, gnomad_common, strata),
    }
    results = {b: compute[b]() for b in benchmarks if b in compute}
    figs = {
        (b, k): figures(cfg, results, b, strata, k)
        for b in benchmarks
        for k in (UKBBGYM_PLOTS if b == "ukbbgym" else ["scatter"] if b == "pg_vs_clinvar" else [kind])
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for b, per_stratum in results.items():
            for st, per_unit in per_stratum.items():
                if per_unit is not None:
                    per_unit.write_parquet(out_dir / f"{b}_{st}.parquet")
        for (b, k), plots in figs.items():
            for st, p in plots.items():
                p.save(out_dir / f"{b}_{k}_{st}.svg", dpi=200, verbose=False)
        print(f"tables and figures in {out_dir}")
    return results, figs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--models", nargs="+", metavar="NAME=EXP_DIR",
                        help="PERLoF versions to benchmark instead of the config's deeprvat_models")
    parser.add_argument("--no-rerun", action="store_true", help="reuse the PERLoF scores in <exp_dir>/benchmark_scores")
    parser.add_argument("--rerun", nargs="+", metavar="NAME", help="re-score only these models (the others: as --no-rerun)")
    parser.add_argument("--benchmarks", nargs="+", default=BENCHMARKS, choices=BENCHMARKS)
    parser.add_argument("--strata", nargs="+", default=list(DEFAULT_STRATA), choices=list(STRATA))
    parser.add_argument("--kind", default="barplot", choices=PLOT_KINDS,
                        help="bar, box or point plots for ProteinGym, ClinVar, OMIM and COSMIC")
    args = parser.parse_args()
    models = dict(m.split("=", 1) for m in args.models) if args.models else None
    run(load_config(args.config), models, args.rerun or not args.no_rerun, args.benchmarks, args.strata, args.out_dir, args.kind)


if __name__ == "__main__":
    main()
