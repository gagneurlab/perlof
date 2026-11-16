"""The human variant effect benchmarks of GPN-MSA (Benegas et al., Nat. Biotechnol. 2025,
Fig. 2) and GPN-Star (Ye, Benegas et al., Nature 2026, Figs. 2 and 4), for any variant
score.

A port of the metrics in ``analysis/gpn-msa_human/workflow/notebooks/vep.ipynb``,
``notebooks/other/gnomad.ipynb`` and ``scripts/gene_essentiality_analysis.py`` of
songlab-cal/gpn (last present in commit d0e9aeb^):

* ClinVar / COSMIC / OMIM / UKB fine-mapped: AUROC or AUPRC of the positive vs. the
  negative set, with class-stratified bootstrap CIs as in GPN-Star.
* gnomAD: odds ratio of rare vs. common variants above the score threshold that lets
  through ``n_fd`` common ones (the "30 false discoveries"), one-sided Fisher test.
* gnomAD: mean MAF per bin of score quantile (Fig. 2b).
* DepMap: per gene the most deleterious q-quantile of the scores of all possible SNVs,
  in two groups (exon +/- 2 bp, the rest), q picked on chr17-22, the groups combined
  by rank-normalized sum, AUPRC of essential vs. non-essential genes on chr1-16.

Everything here expects scores oriented so that **higher = more deleterious**; the
songlab files have the opposite sign (GPN-MSA LLRs, negated CADD / phyloP), so their
scores are negated on loading. Nothing here reads data by itself.
"""

import gzip
import io
import logging
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import fisher_exact
from sklearn.metrics import average_precision_score, roc_auc_score

# a row (variant x gene) is coding if one of these is set: a consequence in the coding sequence of
# the annotated transcript, or a LOFTEE call (which includes the essential splice sites)
CODING_COLUMNS = [
    "consequence_missense_variant", "consequence_synonymous_variant",
    "consequence_start_lost", "consequence_stop_lost", "consequence_stop_gained",
    "consequence_stop_retained_variant", "consequence_start_retained_variant",
    "consequence_incomplete_terminal_codon_variant", "consequence_coding_sequence_variant",
    "consequence_frameshift_variant", "consequence_inframe_insertion", "consequence_inframe_deletion",
    "consequence_protein_altering_variant",
    "loftee_hc", "loftee_lc",
]

logger = logging.getLogger(__name__)

COORDS = ["chrom", "pos", "ref", "alt"]

# Ensembl consequences grouped as in the paper's gnomAD panels (Methods, "gnomAD")
CONSEQUENCE_BUNDLES = {
    "splice_region": [
        "splice_donor",
        "splice_acceptor",
        "splice_donor_5th_base",
        "splice_donor_region",
        "splice_region",
        "splice_polypyrimidine_tract",
    ],
    "start_or_stop": ["start_lost", "stop_gained", "stop_lost"],
}

# GPN-Star Fig. 2h: variants within this distance of a TSS. Reproduces the paper's
# positives (OMIM 225, GWAS 121 vs. 119); it has a few more negatives (1,972 vs. 1,918
# for OMIM), presumably because the paper also dropped variants its promoter models
# could not score.
PROMOTER_TSS_DIST = 500
PROMOTER = pl.when(pl.col("tss_dist").abs() <= PROMOTER_TSS_DIST).then(
    pl.lit(f"promoter (TSS +/- {PROMOTER_TSS_DIST} bp)")
)

# Positive vs. negative set of each benchmark. `panel` names the paper figure(s),
# `metrics` what is computed, `label` turns the songlab `label` column into a boolean
# (True = positive), `keep` filters rows, `group` (an expression on the raw columns)
# gives the per-category breakdowns and `subsets` the categories shown (GPN-MSA
# Extended Data Figs. 2 and 3, GPN-Star Fig. 2h), `orient` how each precomputed score
# is turned into higher = more deleterious (`default_orient` for the others; see
# ORIENT), `main_figure` the precomputed scores the papers' main figures show (None:
# all), `test_scores` says the float columns of test.parquet are baseline scores
# (GPN-MSA-era sets; the newer ones keep scores in predictions/ and have float metadata
# such as pip or maf), and `bootstrap` whether CIs are computed (off for the sets with
# millions of variants).
#
# The orientations and main-figure lists are those of GPN-Star's analysis notebook
# (gpn analysis/gpn-star/train_and_eval/workflow/notebooks/analysis_hg38.ipynb, removed
# in commit d0e9aeb): the files mostly store lower = more deleterious, but AlphaMissense
# is raw pathogenicity, gnomad_balanced stores all but GPN-Star already flipped, and on
# the UKB fine-mapped sets GPN-MSA, Evo2 and NT are scored by their absolute value.
_UKB_ABS = {m: "abs" for m in ["GPN-MSA", "Evo2_40B", "Evo2_7B", "NT_2.5B_MS"]}
_STAR_MAIN = ["GPN-MSA", "CADD", "Evo2_40B", "NT_2.5B_MS"]  # in every GPN-Star panel
_SEQ2FUN = ["Enformer", "Borzoi", "AlphaGenome"]
_PROMOTER_MODELS = ["GPN-Promoter", "SpeciesLM_Metazoa"]  # GPN-Star 2h
BENCHMARKS = {
    "clinvar_vs_common": {
        "panel": "GPN-MSA 2c",
        "repo": "songlab/clinvar",
        "title": "ClinVar pathogenic vs. gnomAD common (missense)",
        "metrics": ["AUROC"],
        "label": pl.col("label"),
        "test_scores": True,
        "bootstrap": True,
        "main_figure": [
            "GPN-MSA",
            "CADD",
            "ESM-1b",
            "phyloP-100v",
            "phyloP-241m",
            "phastCons-100v",
            "NT",
            "HyenaDNA",
        ],
    },
    "clinvar_vs_benign": {
        "panel": "GPN-MSA 2d, GPN-Star 2a",
        "repo": "songlab/clinvar_vs_benign",
        "title": "ClinVar pathogenic vs. benign (missense)",
        "metrics": ["AUROC", "AUPRC"],
        "label": pl.col("label") == "Pathogenic",
        "keep": pl.col("consequence").str.contains("missense_variant"),
        "bootstrap": True,
        "orient": {"AlphaMissense": "pos", "GPN-Star-V100_AF_adjusted": "pos"},
        "main_figure": _STAR_MAIN
        + ["GPN-Star-V100", "PhyloP-V100", "PhastCons-P43", "PhastCons-V100", "ESM-1b"],
    },
    "cosmic": {
        "panel": "GPN-MSA 2e, GPN-Star 2b",
        "repo": "songlab/cosmic",
        "title": "COSMIC frequent vs. gnomAD common (missense)",
        "metrics": ["AUPRC"],
        "label": pl.col("label"),
        "test_scores": True,
        "bootstrap": True,
        # GPN-MSA 2e (test.parquet columns) and GPN-Star 2b; PhyloP-V100 is the same
        # score as phyloP-100v
        "main_figure": [
            "GPN-MSA",
            "CADD",
            "ESM-1b",
            "phyloP-100v",
            "phyloP-241m",
            "phastCons-100v",
            "Evo2_40B",
            "NT_2.5B_MS",
            "GPN-Star-V100",
            "PhastCons-P43",
        ],
    },
    "ukb_finemapped_coding": {
        "panel": "GPN-Star 2c",
        "repo": "songlab/ukb_finemapped_coding",
        "title": "UKB GWAS fine-mapped PIP > 0.9 vs. < 0.01 (missense)",
        "metrics": ["AUPRC"],
        "label": pl.col("label"),
        "bootstrap": True,
        "orient": {**_UKB_ABS, "AlphaMissense": "pos"},
        "main_figure": _STAR_MAIN
        + ["GPN-Star-M447", "PhyloP-M447", "PhastCons-M470", "ESM-1b", "AlphaMissense"],
    },
    "omim": {
        "panel": "GPN-MSA 2f",
        "repo": "songlab/omim",
        "title": "OMIM pathogenic vs. gnomAD common (regulatory)",
        "metrics": ["AUPRC"],
        "label": pl.col("label"),
        "group": pl.col("consequence"),
        "subsets": ["Promoter", "Enhancer", "5' UTR", "3' UTR", "ncRNA"],
        "test_scores": True,
        "bootstrap": False,
        "main_figure": [
            "GPN-MSA",
            "CADD",
            "phyloP-100v",
            "phyloP-241m",
            "phastCons-100v",
        ],
    },
    "omim_traitgym": {
        "panel": "GPN-Star 2e, 2h",
        "repo": "songlab/omim_traitgym",
        "title": "OMIM pathogenic vs. matched gnomAD common (non-coding)",
        "metrics": ["AUPRC"],
        "label": pl.col("label"),
        "group": PROMOTER,
        "subsets": [f"promoter (TSS +/- {PROMOTER_TSS_DIST} bp)"],
        "bootstrap": True,
        "main_figure": _STAR_MAIN
        + ["GPN-Star-M447", "PhyloP-M447", "PhastCons-V100"]
        + _SEQ2FUN
        + _PROMOTER_MODELS,
    },
    "ukb_finemapped_nc": {
        "panel": "GPN-Star 2g, 2h",
        "repo": "songlab/ukb_finemapped_nc_traitgym",
        "title": "UKB GWAS fine-mapped PIP > 0.9 vs. matched < 0.01 (non-coding)",
        "metrics": ["AUPRC"],
        "label": pl.col("label"),
        "group": PROMOTER,
        "subsets": [f"promoter (TSS +/- {PROMOTER_TSS_DIST} bp)"],
        "bootstrap": True,
        "orient": _UKB_ABS,
        "main_figure": _STAR_MAIN
        + ["GPN-Star-M447", "PhyloP-M447", "PhastCons-P43"]
        + _SEQ2FUN
        + _PROMOTER_MODELS,
    },
    "gnomad": {
        "panel": "GPN-MSA 2g, GPN-Star 4b,c",
        "repo": "songlab/gnomad_balanced",
        "title": "gnomAD rare vs. common (balanced per consequence)",
        "metrics": ["odds_ratio"],
        "label": pl.col("label"),
        "group": pl.col("consequence"),
        "bootstrap": False,
        # GPN-MSA Extended Data Fig. 3; the other classes are too small for 30 false
        # discoveries
        "subsets": [
            "missense",
            "synonymous",
            "5_prime_UTR",
            "3_prime_UTR",
            "upstream_gene",
            "downstream_gene",
            "intron",
            "intergenic",
            "non_coding_transcript_exon",
            "splice_region",
            "start_or_stop",
        ],
        # these predictions are already higher = more deleterious (GPN-MSA is minus
        # the LLR of the other sets, CADD is raw), except GPN-Star's
        "default_orient": "pos",
        "orient": {
            m: "neg" for m in ["GPN-Star-V100", "GPN-Star-M447", "GPN-Star-P243"]
        },
        "main_figure": None,  # GPN-Star 4b shows all of them
    },
}

ORIENT = {
    "neg": lambda e: -e,  # lower = more deleterious in the file
    "pos": lambda e: e,  # higher = more deleterious in the file
    "abs": lambda e: e.abs(),  # either tail
}

# Precomputed score -> the same method in our annotation (configs/benchmarks.yaml
# names). Mammalian / primate phyloP are left out: their alignments differ (447 vs.
# 241 mammals, 243 vs. 30 primates).
ANNOTATION_EQUIVALENTS = {
    "GPN-MSA": "gpn_score",
    "CADD": "cadd_raw",
    "GPN-Star-V100": "gpn-star-hg38-v100-200m",
    "GPN-Star-M447": "gpn-star-hg38-m447-200m",
    "GPN-Star-P243": "gpn-star-hg38-p243-200m",
    "AlphaMissense": "am_pathogenicity",
    "phyloP-100v": "verphylop",
    "PhyloP-V100": "verphylop",
}

# the non-coding sets of BENCHMARKS (GPN-MSA 2f; GPN-Star 2e, 2g, 2h): not benchmarked in this repo,
# whose PERLoF scores mean nothing outside the coding variants
NON_CODING_BENCHMARKS = ("omim", "omim_traitgym", "ukb_finemapped_nc")

# Fig. 2 values, for checking the pipeline on the songlab baseline scores. Panel g is
# not here: the paper's 103.7 is on all of gnomAD, `gnomad_balanced` is the ablation
# set of Extended Data Table 1 (GPN-MSA: 41.4 mean / 43.1 max over three seeds).
PAPER_FIG2 = {
    "clinvar_vs_common": {
        "GPN-MSA": 0.969,
        "CADD": 0.963,
        "ESM-1b": 0.944,
        "phyloP-100v": 0.923,
        "phyloP-241m": 0.905,
        "phastCons-100v": 0.874,
        "NT": 0.597,
        "HyenaDNA": 0.501,
    },
    "clinvar_vs_benign": {
        "ESM-1b": 0.914,
        "CADD": 0.914,
        "GPN-MSA": 0.907,
        "PhyloP-V100": 0.856,
        "PhastCons-V100": 0.775,
    },
    "cosmic": {
        "GPN-MSA": 0.355,
        "ESM-1b": 0.214,
        "CADD": 0.167,
        "PhyloP-V100": 0.141,
        "PhastCons-V100": 0.029,
    },
    "omim": {
        "GPN-MSA": 0.127,
        "CADD": 0.048,
        "phyloP-100v": 0.038,
        "phyloP-241m": 0.028,
        "phastCons-100v": 0.006,
    },
}

# DepMap: candidate quantiles (Methods; gene_essentiality_analysis.py `percentiles`)
DEPMAP_QUANTILES = [0.5, 0.25, 0.1, 0.05, 0.01, 0.005, 0.001, 5e-4, 1e-4, 5e-5, 1e-5]
DEPMAP_SELECTION_CHROMS = [str(c) for c in range(17, 23)]
DEPMAP_TEST_CHROMS = [str(c) for c in range(1, 17)]


# ── Variant tables ────────────────────────────────────────────────────────


def variant_id(chrom_prefix="chr"):
    """`id` = `chrom:pos:ref:alt` with `chrom_prefix` on the chromosome, as the
    annotation pipeline builds it (whether or not `chrom` already has the prefix)."""
    chrom = pl.col("chrom").cast(pl.String).str.strip_prefix("chr")
    return pl.concat_str(
        [pl.lit(chrom_prefix) + chrom, pl.col("pos").cast(pl.String), "ref", "alt"],
        separator=":",
    ).alias("id")


def bundle_consequences(col="consequence"):
    """Column `col` without the `_variant` suffix and with the small consequence
    classes merged as in the paper (`splice_region`, `start_or_stop`)."""
    c = pl.col(col).str.replace("_variant$", "")
    for bundle, members in CONSEQUENCE_BUNDLES.items():
        c = pl.when(c.is_in(members)).then(pl.lit(bundle)).otherwise(c)
    return c.alias(col)


def load_benchmark(data_dir, name, chrom_prefix="chr"):
    """One benchmark variant set as downloaded from Hugging Face (`download.py`):
    COORDS, `id`, boolean `label`, `consequence` if there is one, `group` if the
    benchmark has breakdowns, and every songlab baseline score, oriented with the
    benchmark's `orient` / `default_orient` (higher = more deleterious).

    Baselines are the float columns of `test.parquet` (only with `test_scores`,
    GPN-MSA-era sets) and the row-aligned `predictions/<model>.parquet` files
    (GPN-Star-era sets; skipped where `test.parquet` already has a column of that
    name). As in the paper, a variant listed twice with different labels is dropped."""
    spec = BENCHMARKS[name]
    d = Path(data_dir) / spec["repo"].split("/")[1]
    df = pl.read_parquet(d / "test.parquet")
    if name == "gnomad":
        df = df.with_columns(bundle_consequences())
    if "group" in spec:
        df = df.with_columns(spec["group"].alias("group"))
    meta = [c for c in [*COORDS, "label", "consequence", "group"] if c in df.columns]
    scores = (
        [c for c in df.columns if c not in meta and df[c].dtype.is_float()]
        if spec.get("test_scores", False)
        else []
    )
    df = df.select(*meta, *scores)
    for f in sorted((d / "predictions").glob("*.parquet")):
        if f.stem in scores:  # COSMIC has both; test.parquet holds the paper's
            continue
        pred = pl.read_parquet(f, columns=["score"])
        assert pred.height == df.height, f"{f} is not row-aligned with test.parquet"
        df = df.with_columns(pred["score"].alias(f.stem))
        scores.append(f.stem)
    if "keep" in spec:
        df = df.filter(spec["keep"])
    df = (
        df.with_columns(
            spec["label"].alias("label"),
            *[
                ORIENT[
                    spec.get("orient", {}).get(s, spec.get("default_orient", "neg"))
                ](pl.col(s).cast(pl.Float64).fill_nan(None)).alias(s)
                for s in scores
            ],
        )
        .unique(COORDS, keep="none", maintain_order=True)
        .with_columns(variant_id(chrom_prefix))
    )
    logger.info(
        "%s: %d positives, %d negatives, baselines %s",
        name,
        df["label"].sum(),
        (~df["label"]).sum(),
        scores,
    )
    return df, scores


def collapse_regions(df, scores, directions=None, key="id"):
    """Per-(variant, gene) scores -> one per variant: each score oriented with
    `directions` (default 1) and its most deleterious value over the variant's genes."""
    directions = directions or {}
    return df.group_by(key).agg(
        (pl.col(s).cast(pl.Float64).fill_nan(None) * directions.get(s, 1))
        .max()
        .alias(s)
        for s in scores
    )


def score_matrix(df, scores, mode, min_coverage=0.5, required=(), verbose=False):
    """Handle variants a score has no value for; returns ``(df, scores kept)``.

    * ``restricted`` (the paper's `drop_nulls`): only variants every `required` score
      rates; of the other scores, those rating fewer than `min_coverage` of these are
      left out; then every variant missing one of the remaining scores is dropped, so
      all scores are compared on the same variants.
    * ``penalized``: a missing value becomes the score's least deleterious value in
      `df`, i.e. a score that cannot rate a variant is ranked as if it called it benign.
    """
    if mode == "restricted":
        required = [s for s in required if s in scores]
        df = df.drop_nulls(required)
        if df.is_empty():
            return df, []
        coverage = df.select(pl.col(scores).is_not_null().mean()).row(0, named=True)
        kept = [s for s in scores if s in required or coverage[s] >= min_coverage]
        dropped = sorted(set(scores) - set(kept))
        if dropped:
            logger.info("coverage < %s, left out: %s", min_coverage, dropped)
        return df.drop_nulls(kept), kept
    if mode == "penalized":
        kept = [s for s in scores if df[s].is_not_null().any()]
        return df.with_columns(pl.col(s).fill_null(pl.col(s).min()) for s in kept), kept
    raise ValueError(f"unknown mode {mode!r}")


# ── Metrics ───────────────────────────────────────────────────────────────


def auroc(label, score):
    return {"value": roc_auc_score(label, score)}


def auprc(label, score):
    return {"value": average_precision_score(label, score)}


def odds_ratio_at_fd(label, score, n_fd=30):
    """Enrichment of positives among variants scoring at least as deleterious as the
    negative of rank `n_fd` (0-based, so ties aside ``n_fd + 1`` negatives pass).

    Same as `get_odds_ratio` in the gpn notebook, with the sign flipped: 2x2 table
    rows = negative/positive, columns = below/above the threshold, one-sided
    ("greater") Fisher's exact test."""
    label = np.asarray(label, dtype=bool)
    score = np.asarray(score, dtype=float)
    neg = np.sort(score[~label])[::-1]
    if len(neg) <= n_fd:
        raise ValueError(f"{len(neg)} negatives, need more than n_fd={n_fd}")
    threshold = neg[n_fd]
    hit = score >= threshold
    table = np.array(
        [
            [np.sum(~label & ~hit), np.sum(~label & hit)],
            [np.sum(label & ~hit), np.sum(label & hit)],
        ]
    )
    odds_ratio, p_value = fisher_exact(table, alternative="greater")
    return {
        "value": odds_ratio,
        "p_value": p_value,
        "threshold": threshold,
        "n_pos_hit": int(table[1, 1]),
        "n_neg_hit": int(table[0, 1]),
    }


METRICS = {"AUROC": auroc, "AUPRC": auprc, "odds_ratio": odds_ratio_at_fd}


def _auc_from_counts(pos, neg, metric):
    """AUROC or AUPRC from the numbers of positives / negatives at each distinct score,
    most deleterious first; ties form one threshold, as in sklearn."""
    tp, fp = np.cumsum(pos, axis=-1), np.cumsum(neg, axis=-1)
    n_pos, n_neg = tp[..., -1:], fp[..., -1:]
    if metric == "AUPRC":
        precision = tp / np.maximum(tp + fp, 1)
        return (pos * precision).sum(axis=-1) / n_pos[..., 0]
    tpr = np.concatenate([np.zeros_like(tp[..., :1]), tp / n_pos], axis=-1)
    fpr = np.concatenate([np.zeros_like(fp[..., :1]), fp / n_neg], axis=-1)
    return np.trapezoid(tpr, fpr, axis=-1)


def bootstrap_ci(label, score, metric, n_boot=1000, seed=0, level=0.95):
    """Percentile CI of AUROC / AUPRC over `n_boot` class-stratified bootstrap
    resamples (positives and negatives resampled separately, as in GPN-Star Fig. 2).
    Each resample only reweights the distinct score values, so it costs a bincount."""
    label = np.asarray(label, dtype=bool)
    score = np.asarray(score, dtype=float)
    values, inv = np.unique(-score, return_inverse=True)  # most deleterious first
    rng = np.random.default_rng(seed)
    idx = {cls: inv[label == cls] for cls in (True, False)}
    stats = []
    for start in range(0, n_boot, 100):  # chunks bound the (resamples x values) arrays
        counts = {
            cls: np.stack(
                [
                    np.bincount(
                        i[rng.integers(0, len(i), len(i))], minlength=len(values)
                    )
                    for _ in range(min(100, n_boot - start))
                ]
            )
            for cls, i in idx.items()
        }
        stats.append(_auc_from_counts(counts[True], counts[False], metric))
    stats = np.concatenate(stats)
    alpha = (1 - level) / 2
    return tuple(np.quantile(stats, [alpha, 1 - alpha]))


def evaluate(
    df,
    scores,
    metric,
    label="label",
    by=None,
    mode="restricted",
    min_coverage=0.5,
    required=(),
    subsets=None,
    n_boot=0,
    seed=0,
    **metric_kwargs,
):
    """`metric` of every score, on all of `df` (subset "all") and within each value of
    `by` (only those in `subsets`, if given, in that order). Missing values are handled
    per subset (`score_matrix`, which `mode`, `min_coverage` and `required` go to).
    Subsets without both classes, or with too few negatives for the odds ratio, are
    skipped. With `n_boot` > 0, AUROC / AUPRC get a 95% CI from as many
    class-stratified bootstrap resamples (`bootstrap_ci`).

    Returns one row per (subset, score): value, ci_low, ci_high, p_value, threshold,
    n_pos_hit, n_neg_hit (null where the metric has none), n_pos, n_neg."""
    fn = METRICS[metric]
    if by is not None:
        groups = [(str(k[0]), d) for k, d in df.group_by(by, maintain_order=True)]
        if subsets is not None:
            groups = sorted(
                ((k, d) for k, d in groups if k in subsets),
                key=lambda kd: subsets.index(kd[0]),
            )
        groups = [("all", df)] + groups
    else:
        groups = [("all", df)]
    rows = []
    for subset, d in groups:
        d, kept = score_matrix(d, scores, mode, min_coverage, required)
        y = d[label].cast(pl.Boolean).to_numpy()
        n_pos, n_neg = int(y.sum()), int((~y).sum())
        if n_pos == 0 or n_neg == 0:
            logger.warning(
                "%s: %d positives, %d negatives, skipped", subset, n_pos, n_neg
            )
            continue
        for s in kept:
            try:
                res = fn(y, d[s].to_numpy(), **metric_kwargs)
            except ValueError as e:
                logger.warning("%s / %s: %s, skipped", subset, s, e)
                continue
            ci = (None, None)
            if n_boot and metric in ("AUROC", "AUPRC"):
                ci = bootstrap_ci(y, d[s].to_numpy(), metric, n_boot, seed)
            rows.append(
                {
                    "subset": subset,
                    "score": s,
                    "metric": metric,
                    "value": float(res["value"]),
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                    "p_value": res.get("p_value"),
                    "threshold": res.get("threshold"),
                    "n_pos_hit": res.get("n_pos_hit"),
                    "n_neg_hit": res.get("n_neg_hit"),
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "mode": mode,
                }
            )
    schema = {
        "subset": pl.String,
        "score": pl.String,
        "metric": pl.String,
        "value": pl.Float64,
        "ci_low": pl.Float64,
        "ci_high": pl.Float64,
        "p_value": pl.Float64,
        "threshold": pl.Float64,
        "n_pos_hit": pl.Int64,
        "n_neg_hit": pl.Int64,
        "n_pos": pl.Int64,
        "n_neg": pl.Int64,
        "mode": pl.String,
    }
    return pl.DataFrame(rows, schema=schema)


def compare_equivalents(df, pairs, metric, label="label", **metric_kwargs):
    """Precomputed vs. our score of the same method: on the variants both rate, their
    Spearman correlation and `metric` of each. `pairs`: (precomputed, ours) columns.
    -> precomputed, ours, n, n_pos, spearman, value_precomputed, value_ours, delta
    (ours - precomputed)."""
    rows = []
    for pre, ours in pairs:
        d = df.drop_nulls([pre, ours])
        y = d[label].cast(pl.Boolean).to_numpy()
        if d.is_empty() or y.all() or not y.any():
            continue
        vals = {}
        for s in (pre, ours):
            try:
                vals[s] = float(
                    METRICS[metric](y, d[s].to_numpy(), **metric_kwargs)["value"]
                )
            except ValueError as e:
                logger.warning("%s: %s, skipped", s, e)
                vals[s] = None
        rho = d.select(pl.corr(pre, ours, method="spearman")).item()
        rows.append(
            {
                "precomputed": pre,
                "ours": ours,
                "n": d.height,
                "n_pos": int(y.sum()),
                "spearman": rho,
                "value_precomputed": vals[pre],
                "value_ours": vals[ours],
            }
        )
    schema = {
        "precomputed": pl.String,
        "ours": pl.String,
        "n": pl.Int64,
        "n_pos": pl.Int64,
        "spearman": pl.Float64,
        "value_precomputed": pl.Float64,
        "value_ours": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema).with_columns(
        delta=pl.col("value_ours") - pl.col("value_precomputed")
    )


def mean_maf_by_quantile(score, maf, quantiles=None, seed=42):
    """Mean MAF per bin of score quantile, most deleterious first (Fig. 2b): bins
    [0, 1e-6], (1e-6, 1e-5], ..., (0.1, 1], each labelled by its upper edge. Ties
    are broken at random, as the paper's tiny noise does."""
    if quantiles is None:
        quantiles = np.logspace(-6, 0, 7)
    quantiles = np.asarray(quantiles, dtype=float)
    score = np.asarray(score, dtype=float)
    n = len(score)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(n), -score))  # most deleterious first
    q = np.empty(n)
    q[order] = (np.arange(n) + 1) / n
    bins = quantiles[np.searchsorted(quantiles, q, side="left")]
    return (
        pl.DataFrame({"quantile": bins, "maf": np.asarray(maf, dtype=float)})
        .group_by("quantile")
        .agg(mean_maf=pl.col("maf").mean(), n=pl.len())
        .sort("quantile")
    )


# ── DepMap gene essentiality ──────────────────────────────────────────────


def read_constraint(path):
    """gnomAD v2.1.1 `lof_metrics.by_gene.txt.bgz` (bgzip = multi-member gzip, which
    the gzip module reads but polars might not): symbol, transcript, chrom, pLI."""
    with gzip.open(path, "rb") as f:
        df = pl.read_csv(
            io.BytesIO(f.read()),
            separator="\t",
            null_values=["NA"],
            schema_overrides={"chromosome": pl.String},
        )
    return df.select(
        pl.col("gene").alias("symbol"),
        "transcript",
        pl.col("chromosome").alias("chrom"),
        pl.col("pLI").cast(pl.Float64),
    )


def depmap_n_dependent(dep, prob=0.5):
    """DepMap `CRISPRGeneDependency.csv` (cell lines x "SYMBOL (ENTREZ)") -> symbol,
    number of cell lines with dependency probability > `prob`."""
    gene_cols = [c for c in dep.columns if c.endswith(")")]
    counts = dep.select((pl.col(c) > prob).sum() for c in gene_cols).row(0)
    return pl.DataFrame(
        {"symbol": [c.split(" ")[0] for c in gene_cols], "n_dependent": counts},
        schema={"symbol": pl.String, "n_dependent": pl.Int64},
    ).unique("symbol", keep="none")


def depmap_gene_table(gpn_gene_scores, constraint, n_dependent, essential_min=1000):
    """The paper's gene set: the gnomAD v2 genes in songlab's GPN-MSA gene-score file
    (gene, transcript, is_overlapped, GPN-MSA_gene_score), with symbol, chrom and pLI
    from the constraint table, `split` (`depmap_split`) and `essential` = 1 if more
    than `essential_min` cell lines depend on the gene, 0 if none does, null
    otherwise."""
    return (
        gpn_gene_scores.select(
            "gene", "transcript", "is_overlapped", "GPN-MSA_gene_score"
        )
        .join(constraint, on="transcript", how="left")
        .join(n_dependent, on="symbol", how="left")
        .with_columns(
            split=depmap_split(pl.col("chrom")),
            essential=pl.when(pl.col("n_dependent") > essential_min)
            .then(1)
            .when(pl.col("n_dependent") == 0)
            .then(0)
            .otherwise(None)
            .cast(pl.Int8),
        )
    )


def depmap_split(chrom):
    """chr17-22 genes pick the quantile, chr1-16 genes are the test set, others null."""
    c = chrom.cast(pl.String).str.strip_prefix("chr")
    return (
        pl.when(c.is_in(DEPMAP_SELECTION_CHROMS))
        .then(pl.lit("selection"))
        .when(c.is_in(DEPMAP_TEST_CHROMS))
        .then(pl.lit("test"))
        .otherwise(None)
    )


def gene_quantile_scores(variants, scores, quantiles=DEPMAP_QUANTILES):
    """`variants` (gene, group, one column per score, higher = more deleterious;
    Data- or LazyFrame) -> gene, group, score, q, value: each score's most deleterious
    q-quantile per gene and group, i.e. its (1 - q) quantile."""
    sep = "|"
    wide = (
        variants.lazy()
        .group_by("gene", "group")
        .agg(
            pl.col(s).quantile(1 - q, interpolation="linear").alias(f"{s}{sep}{q!r}")
            for s in scores
            for q in quantiles
        )
        .collect()
    )
    return (
        wide.unpivot(index=["gene", "group"], variable_name="key", value_name="value")
        .with_columns(
            pl.col("key").str.split(sep).list.to_struct(fields=["score", "q"])
        )
        .unnest("key")
        .with_columns(pl.col("q").cast(pl.Float64))
    )


def select_quantiles(gq, genes):
    """Per score and group, the quantile with the best AUPRC on the labelled
    `split == "selection"` genes: score, group, q, selection_auprc."""
    sel = gq.drop_nulls("value").join(
        genes.filter(pl.col("split") == "selection")
        .drop_nulls("essential")
        .select("gene", "essential"),
        on="gene",
    )
    rows = []
    for (s, g, q), d in sel.group_by("score", "group", "q"):
        y = d["essential"].to_numpy()
        if 0 < y.sum() < len(y):
            rows.append(
                {
                    "score": s,
                    "group": g,
                    "q": q,
                    "selection_auprc": average_precision_score(y, d["value"]),
                }
            )
    return (
        pl.DataFrame(rows)
        .sort("selection_auprc", descending=True)
        .unique(["score", "group"], keep="first")
        .sort("score", "group")
    )


def combine_gene_scores(gq, chosen, genes):
    """The gene score: the chosen quantile of each group, rank-normalized over the
    labelled genes, summed over the groups. Genes lacking a group are dropped (the
    paper keeps only genes every method could score). -> gene, score, value."""
    n_groups = chosen.group_by("score").agg(n_groups=pl.len())
    return (
        gq.join(chosen.select("score", "group", "q"), on=["score", "group", "q"])
        .join(genes.drop_nulls("essential").select("gene"), on="gene", how="semi")
        .drop_nulls("value")
        .with_columns(
            (
                pl.col("value").rank("average").over("score", "group")
                / pl.len().over("score", "group")
            ).alias("value")
        )
        .group_by("gene", "score")
        .agg(pl.col("value").sum(), n=pl.len())
        .join(n_groups, on="score")
        .filter(pl.col("n") == pl.col("n_groups"))
        .select("gene", "score", "value")
    )


# ── DepMap: all possible SNVs of a transcript ─────────────────────────────

BASES = np.array(list("ACGT"))
_BASE_CODE = np.full(256, -1, dtype=np.int8)
_BASE_CODE[np.frombuffer(b"ACGT", dtype=np.uint8)] = np.arange(4)

GTF_SCHEMA = {
    "chrom": pl.String,
    "source": pl.String,
    "feature": pl.String,
    "start": pl.Int64,
    "end": pl.Int64,
    "score": pl.String,
    "strand": pl.String,
    "frame": pl.String,
    "attributes": pl.String,
}


def read_gtf(gtf_path, transcripts):
    """transcript / exon / CDS lines of `transcripts` (unversioned ENST ids) from a
    GENCODE GTF: chrom, feature, start, end, transcript (1-based, inclusive). The chrY
    copies of PAR transcripts are dropped."""
    return (
        pl.read_csv(
            gtf_path,
            separator="\t",
            comment_prefix="#",
            has_header=False,
            quote_char=None,
            schema=GTF_SCHEMA,
        )
        .filter(
            pl.col("feature").is_in(["transcript", "exon", "CDS"]),
            pl.col("chrom") != "chrY",
        )
        .with_columns(
            transcript=pl.col("attributes").str.extract(r'transcript_id "(ENST\d+)', 1)
        )
        .filter(pl.col("transcript").is_in(list(transcripts)))
        .select("chrom", "feature", "start", "end", "transcript")
    )


def interval_mask(start, end, intervals, pad=2):
    """Boolean mask over positions start..end (1-based, inclusive) that lie within
    `pad` bp of one of `intervals` ((start, end) pairs, 1-based inclusive); the paper's
    "exonic and splice donor or acceptor" is exons with pad=2."""
    mask = np.zeros(end - start + 1, dtype=bool)
    for s, e in intervals:
        lo, hi = max(s - pad, start), min(e + pad, end)
        if lo <= hi:
            mask[lo - start : hi - start + 1] = True
    return mask


def enumerate_snvs(seq, start, keep=None):
    """The three alternate alleles at each position of the reference `seq` (whose first
    base is at 1-based `start`) where `keep` is True; non-ACGT bases are skipped.
    -> pos, ref, alt"""
    codes = _BASE_CODE[np.frombuffer(seq.upper().encode(), dtype=np.uint8)]
    pos = np.arange(start, start + len(codes))
    ok = codes >= 0
    if keep is not None:
        ok &= keep
    codes, pos = codes[ok], pos[ok]
    alts = np.stack([(codes + k) % 4 for k in (1, 2, 3)], axis=1).ravel()
    return pl.DataFrame(
        {
            "pos": np.repeat(pos, 3),
            "ref": BASES[np.repeat(codes, 3)],
            "alt": BASES[alts],
        }
    )
