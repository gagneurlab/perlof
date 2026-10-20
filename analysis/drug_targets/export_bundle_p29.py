"""Step A2 of the PerLoF drug-target analysis: the data bundle for the final model.

Model: p29_permask_balanced_hcz3_ens4 (PerLoF). Nothing is scored: the p29 scores are those
`utils/precompute_exonic_scores/score_perlof.py` computed for the coding SNVs
(`coding_subset.py`), and ProteinGym and ClinVar get theirs by joining onto them. The
quantitative and binary tables follow analysis/calibration/plof_scaling_effect_calibration.ipynb (the
sumstats and annotation of its cell 5, trait_sd of cell 12, the binary rows of cell 11);
the anchors are computed locally. Writes export/drugtarget_bundle_p29/ (repo root);
see analysis/drug_targets/perlof_drugtarget_A2_remote_export.md.

    python analysis/drug_targets/export_bundle_p29.py --check \\
        --coding-scores SCORES.parquet --coding-annotation CODING.parquet \\
        --binary-sumstats .../genebass_binary_variant_effects_drugtarget.parquet \\
        --binary-gene-results .../genebass_binary_gene_trait_pairs_drugtarget.parquet

`--check` reads everything and prints the checks, without writing. Then the same command
without `--check` writes the bundle (and the checks into it).
"""

import argparse
import contextlib
import datetime
import io
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import polars as pl
import yaml

HERE = Path(__file__).resolve().parent
BENCHMARKS = HERE.parent
REPO = BENCHMARKS.parent
OUT_DIR = REPO / "export" / "drugtarget_bundle_p29"

MODEL = "p29_permask_balanced_hcz3_ens4"
EXP_DIR = Path("${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/perlof_search") / MODEL
SCORE_COL = "PerLoF"  # the score column, as MAIN_MODEL of the notebook
# what the notebook reads (cell 3): the consistency check compares the coding scores with it
NOTEBOOK_SCORES = EXP_DIR / "variant_scores_ens4.parquet"
# plof_scaling_effect_calibration.ipynb, cell 5
ANNOTATION_FILE = "${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/annotation/genebass_more_vars/vep_annotations_processed_cadd_fill_na.parquet"
SUMSTATS_FILE = "${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/genebass/genebass_variant_effects_genebass_more_genes_pairs_processed.parquet"
CALIBRATION_NOTEBOOK = BENCHMARKS / "calibration" / "plof_scaling_effect_calibration.ipynb"
BENCHMARK_CONFIG = REPO / "configs" / "deeprvat_benchmarks.yaml"  # paths.proteingym, paths.clinvar, clinvar labels

FOCUS_GENES = {
    "ENSG00000106633": "GCK",
    "ENSG00000166603": "MC4R",
    "ENSG00000132170": "PPARG",
    "ENSG00000036828": "CASR",
    "ENSG00000167397": "VKORC1",
    "ENSG00000113161": "HMGCR",
    "ENSG00000183873": "SCN5A",
}
GENE_PVAL_THRESHOLD = 1e-4  # notebook cell 6: the pairs, and the pairs trait_sd is estimated on
MAX_AC = 100
# the notebook's random half of the HC variants (computed here: polars' hash differs between versions)
IN_ANCHOR_HALF = (pl.col("id").hash(seed=0) % 2 == 0).alias("in_anchor_half")

INDIVIDUAL_ID_COLUMNS = {
    "eid", "n_eid", "f.eid", "sample", "samples", "s", "iid", "fid", "sample_id", "sampleid",
    "individual", "individual_id", "participant", "participant_id", "subject", "subject_id", "person_id",
}
FOCUS = pl.col("region").is_in(list(FOCUS_GENES))
GENE = pl.col("region").replace_strict(FOCUS_GENES, default=None).alias("gene")


def stop(message):
    print(f"STOP: {message}")
    sys.exit(1)


def progress(message):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {message}", flush=True)


def collect_big(lf):
    """`lf` collected with the streaming engine: the coding scores have ~460M rows (all exonic SNVs),
    too many to hold in memory at once."""
    try:
        return lf.collect(engine="streaming")
    except TypeError:  # polars < 1.0
        return lf.collect(streaming=True)


# ── Inputs ────────────────────────────────────────────────────────────────


def coding_annotation(path):
    """The coding rows of `path`: a coding_subset.py output as it is, or a full processed
    annotation (e.g. of all exonic SNVs) with `cls` computed and filtered as coding_subset.py does."""
    lf = pl.scan_parquet(path)
    present = set(lf.collect_schema().names())
    if "cls" in present:
        return lf
    sys.path.insert(0, str(REPO / "utils" / "precompute_exonic_scores"))
    import coding_subset  # noqa: E402

    return lf.with_columns(coding_subset.consequence_class(present).alias("cls")).filter(
        pl.col("cls").is_in(coding_subset.CLASSES)
    )


def coding_snvs(args):
    """The focus genes' coding SNVs: the coding annotation (cls, model inputs, comparators) with
    the p29 score and its routing."""
    scores = pl.scan_parquet(args.coding_scores).filter(FOCUS).select(
        "id", "region", pl.col("score").alias(SCORE_COL), pl.col("model").cast(pl.String).alias("scored_by"),
        "is_training_row", "in_training_gene",
    )
    annotation = coding_annotation(args.coding_annotation).filter(FOCUS)
    return collect_big(annotation.join(scores, on=["id", "region"], how="left").with_columns(GENE))


def all_coding_scores(args):
    """(id, region, PerLoF, scored_by, in_training_gene) of every scored SNV, without the annotation:
    ProteinGym (missense SNVs) and the per-gene routing need nothing else."""
    return pl.scan_parquet(args.coding_scores).select(
        "id", "region", pl.col("score").alias(SCORE_COL), pl.col("model").cast(pl.String).alias("scored_by"),
        "in_training_gene",
    )


def quantitative(config, coding):
    """Notebook cells 6, 8, 12 and the quantitative branch of `scored_variants`: the rows of the
    focus genes' pairs (gene p <= GENE_PVAL_THRESHOLD) and of the training pairs, AC <= MAX_AC, β̂
    and SE in trait SD, coding SNVs only."""
    kw = config["sumstats"]
    sumstats = pl.scan_parquet(SUMSTATS_FILE)
    training = (
        pl.read_parquet(EXP_DIR / "crossfit" / "training_variant_scores.parquet", columns=["region", "phenotype", "beta1"])
        .unique().select("region", "phenotype", beta1_training="beta1", is_training_pair=pl.lit(True))
    )
    pairs = (
        sumstats.group_by("region", pl.col(kw["pheno_col"]).alias("phenotype"))
        .agg(gene_pval=pl.col(kw["gene_pval_col"]).min())
        .pipe(collect_big)
        .join(training, on=["region", "phenotype"], how="left", validate="1:1")
        .with_columns(pl.col("is_training_pair").fill_null(False))
        .filter((FOCUS & (pl.col("gene_pval") <= GENE_PVAL_THRESHOLD)) | pl.col("is_training_pair"))
    )
    trait_sd = (
        sumstats.join(pl.scan_parquet(ANNOTATION_FILE).select("id", "region"), on=["id", "region"], how="semi")
        .filter(
            (pl.col(kw["gene_pval_col"]) <= GENE_PVAL_THRESHOLD)
            & (pl.col(kw["variant_threshold_col"]).round() <= kw["variant_threshold"])
            & (pl.col(kw["se_col"]) > 0)
            & pl.col(kw["target_col"]).is_not_null()
            & pl.col(kw["target_col"]).is_finite()
        )
        .group_by(pl.col(kw["pheno_col"]).alias("phenotype"))
        .agg(trait_sd=(pl.col("AC_proxy") * pl.col(kw["se_col"]) ** 2).median().sqrt()
             if kw["standardize_targets_per_trait"] else pl.lit(1.0))
        .pipe(collect_big)
    )
    variants = (
        sumstats.select(
            "id", "region",
            pl.col(kw["pheno_col"]).alias("phenotype"),
            pl.col(kw["target_col"]).alias("beta_raw"),
            pl.col(kw["se_col"]).alias("SE_raw"),
            pl.col(kw["variant_threshold_col"]).round().alias("ac"),
        )
        .join(pairs.lazy(), on=["region", "phenotype"], how="inner")
        .filter((pl.col("ac") <= MAX_AC) & (pl.col("SE_raw") > 0) & pl.col("beta_raw").is_not_null() & pl.col("beta_raw").is_finite())
        .unique(["id", "region", "phenotype"], keep="first")
        .join(trait_sd.lazy(), on="phenotype", how="left")
        .with_columns(beta=pl.col("beta_raw") / pl.col("trait_sd"), SE=pl.col("SE_raw") / pl.col("trait_sd"))
        .with_columns(weight_beta=1 / pl.col("SE") ** 2)
        .join(coding.lazy(), on=["id", "region"], how="inner")  # coding SNVs only
        .with_columns(IN_ANCHOR_HALF, GENE)
        .pipe(collect_big)
    )
    return variants, trait_sd.join(variants.select("phenotype").unique(), on="phenotype", how="semi")


def binary(args, coding):
    """Step-1 single variants (all binary traits of the focus genes) as the notebook's
    `disease_variant_rows`, one row per variant and pair, with the pLoF-mask burden P and the
    allele counts; AC <= MAX_AC, coding SNVs only."""
    gene_results = pl.scan_parquet(args.binary_gene_results)
    plof = gene_results.filter(pl.col("annotation") == "pLoF").select(
        "region", "pheno_key", Pvalue_Burden_pLoF="Pvalue_Burden", Pvalue_SKATO_pLoF="Pvalue")
    variants = (
        pl.scan_parquet(args.binary_sumstats)
        .drop("Pvalue_Burden", "BETA_Burden", "SE_Burden")
        # the file repeats a row once per mask its pair was extracted for
        .unique(subset=["id", "region", "pheno_key"])
        .join(plof, on=["region", "pheno_key"], how="left")
        .filter(pl.col("AC").is_between(1, MAX_AC))
        .with_columns(
            alleles_cases=(2 * pl.col("n_cases") * pl.col("AF_cases")).round(),
            alleles_controls=(2 * pl.col("n_controls") * pl.col("AF_controls")).round(),
        )
        .join(coding.lazy(), on=["id", "region"], how="inner")  # coding SNVs only
        .with_columns(IN_ANCHOR_HALF, GENE)
        .collect()
    )
    return variants, gene_results.with_columns(GENE).collect()


def score_id(frame, chr_prefixed):
    """`id_scores`: the frame's `id` in the id format of the coding scores (with or without `chr`)."""
    bare = pl.col("id").str.strip_prefix("chr")
    return frame.with_columns(id_scores=pl.concat_str(pl.lit("chr"), bare) if chr_prefixed else bare)


def proteingym(bench_cfg, scores, chr_prefixed):
    """All ProteinGym SNVs with the p29 score."""
    pg = score_id(pl.read_parquet(bench_cfg["paths"]["proteingym"]), chr_prefixed)
    # only the scores of the ProteinGym variants are read into memory
    keys = pg.select(id="id_scores", region="region").unique()
    pg_scores = collect_big(scores.join(keys.lazy(), on=["id", "region"], how="semi")).rename({"id": "id_scores"})
    out = (
        pg.join(pg_scores, on=["id_scores", "region"], how="left", validate="m:1")
        .with_columns(dms_score_orientation=pl.lit("higher = fitter (less damaging)"))
    )
    assert out.height == pg.height
    return out.drop("id_scores")


def clinvar(bench_cfg, coding, chr_prefixed):
    """ClinVar P/LP vs B/LB coding SNVs of the focus genes (labels of db.load_clinvar), with the
    coding annotation and the p29 score."""
    c = bench_cfg["clinvar"]
    sig = pl.col("clinical_significance").fill_null("")
    lf = pl.scan_parquet(bench_cfg["paths"]["clinvar"])
    names = lf.collect_schema().names()
    extra = [x for x in ["gene_name", "gene_symbol", "review_status", "clinvar_review_status", "clnrevstat", "CLNREVSTAT",
                         "gold_stars", "stars"] if x in names]
    rows = (
        lf.filter(FOCUS)
        .with_columns(label=sig.str.contains_any(c["patho_labels"]), benign=sig.str.contains_any(c["benign_labels"]))
        .filter(pl.col("label") | pl.col("benign"))
        .select("id", "region", "clinical_significance", "label", *extra)
        .unique(["id", "region"])
        .collect()
    )
    return score_id(rows, chr_prefixed).join(
        coding.drop("gene").rename({"id": "id_scores"}), on=["id_scores", "region"], how="inner"  # coding SNVs only
    ).with_columns(GENE)


def routing_genes(coding_scores_lf):
    """Per gene of the coding scores: training gene, training trait(s), the models that scored it."""
    genes = collect_big(
        coding_scores_lf.filter(pl.col("region").is_not_null())
        .group_by("region", "scored_by")
        .agg(in_training_gene=pl.col("in_training_gene").any(), n=pl.len())
    ).group_by("region").agg(
        in_training_gene=pl.col("in_training_gene").any(), n_scored_snvs=pl.col("n").sum(), scored_by=pl.col("scored_by").sort()
    )
    training_file = EXP_DIR / "crossfit" / "training_variant_scores.parquet"
    cols = [c for c in ["region", "phenotype", "beta1", "fold"] if c in pl.scan_parquet(training_file).collect_schema().names()]
    training = (
        pl.read_parquet(training_file, columns=cols).unique().group_by("region")
        .agg(training_trait=pl.col("phenotype").unique().sort(), training_beta1=pl.col("beta1").unique().sort(),
             *([pl.col("fold").unique().sort()] if "fold" in cols else []))
    )
    return (
        genes.join(training, on="region", how="full", coalesce=True)
        .with_columns(is_training_gene=pl.col("training_trait").is_not_null(), is_focus_gene=FOCUS, gene=GENE)
        .sort("region")
    )


# ── Checks ────────────────────────────────────────────────────────────────


def score_consistency(scores_lf):
    """The coding scores against the notebook's Genebass scores, where both have a variant."""
    if not NOTEBOOK_SCORES.exists():
        return None
    return collect_big(
        pl.scan_parquet(NOTEBOOK_SCORES).select("id", "region", notebook="score")
        .join(scores_lf.select("id", "region", SCORE_COL), on=["id", "region"], how="inner")
        .select(n_common=pl.len(), max_abs_diff=(pl.col(SCORE_COL) - pl.col("notebook")).abs().max(),
                n_diff_gt_1e5=((pl.col(SCORE_COL) - pl.col("notebook")).abs() > 1e-5).sum())
    )


def checks(coding, consistency, quant, bin_variants, bin_genes, pg, clin, chr_prefixed):
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, fmt_str_lengths=60):
        print(f"\n== ids of the coding scores are {'chr-prefixed' if chr_prefixed else 'without chr'}")

        print("\n== genes: coding SNVs of the focus genes, per class")
        print(coding.group_by("gene", "cls").agg(n=pl.len(), scored=pl.col(SCORE_COL).is_not_null().sum())
              .pivot(on="cls", index="gene", values="n").sort("gene"))
        print(coding.group_by("gene").agg(n=pl.len(), without_score=pl.col(SCORE_COL).is_null().sum(),
                                          scored_by=pl.col("scored_by").unique().sort().str.join(", "),
                                          in_training_gene=pl.col("in_training_gene").any()).sort("gene"))
        missing = set(FOCUS_GENES.values()) - set(coding["gene"].drop_nulls())
        if missing:
            print(f"!! focus genes without coding SNVs: {sorted(missing)}")

        print("\n== score consistency with the notebook's Genebass scores")
        if consistency is not None:
            print(f"{NOTEBOOK_SCORES}:")
            print(consistency)
        else:
            print(f"not found: {NOTEBOOK_SCORES} (not an error; which file did the notebook use?)")

        print("\n== quantitative pairs of the focus genes (gene p <= 1e-4)")
        print(quant.filter(FOCUS).group_by("gene", "phenotype").agg(n=pl.len(), gene_pval=pl.col("gene_pval").first(),
                                                                    n_hc=(pl.col("cls") == "LOFTEE HC").sum())
              .sort("gene", "gene_pval"))
        print(f"training pairs: {quant.filter('is_training_pair').select('region', 'phenotype').n_unique()}, "
              f"{quant.filter('is_training_pair').height:,} rows")

        print("\n== binary pairs per gene (gene-level results, pLoF mask)")
        plof = bin_genes.filter(pl.col("annotation") == "pLoF")
        print(plof.group_by("gene").agg(n_traits=pl.col("pheno_key").n_unique(),
                                        min_Pvalue_Burden=pl.col("Pvalue_Burden").min(),
                                        n_burden_p_le_1e4=(pl.col("Pvalue_Burden") <= 1e-4).sum()).sort("gene"))
        print(bin_variants.group_by("gene").agg(rows=pl.len(), variants=pl.col("id").n_unique(), traits=pl.col("pheno_key").n_unique(),
                                                AF_cases_null=pl.col("AF_cases").is_null().sum()).sort("gene"))
        print("MC4R obesity traits:")
        print(plof.filter((pl.col("gene") == "MC4R") & (pl.col("description").str.to_lowercase().str.contains("obes")
                                                         | pl.col("phenocode").str.starts_with("E66")))
              .select("pheno_key", "description", "n_cases", "Pvalue_Burden", "Pvalue"))
        allele_check = bin_variants.with_columns(d=pl.col("alleles_cases") + pl.col("alleles_controls") - pl.col("AC"))
        print("allele counts from AF_cases / AF_controls vs AC:",
              allele_check.select(exact=(pl.col("d") == 0).mean(), within_1=(pl.col("d").abs() <= 1).mean()).row(0, named=True))

        print("\n== proteingym rows without a coding score")
        print(pg.select(rows=pl.len(), without_score=pl.col(SCORE_COL).is_null().sum(),
                        assays=pl.col("file_name").n_unique(), genes=pl.col("region").n_unique()))
        print(pg.filter(FOCUS).group_by("region", "file_name").agg(n=pl.len(), scored=pl.col(SCORE_COL).is_not_null().sum())
              .with_columns(GENE).sort("gene"))

        print("\n== clinvar P/LP vs B/LB coding SNVs of the focus genes")
        print(clin.group_by("gene").agg(n_plp=pl.col("label").sum(), n_blb=(~pl.col("label")).sum()).sort("gene"))


def assert_summary_level(tables):
    offending = {name: hits for name, frame in tables.items()
                 if (hits := [c for c in frame.columns if c.lower() in INDIVIDUAL_ID_COLUMNS])}
    if offending:
        stop(f"tables with individual-level ID columns (nothing written): {offending}")


# ── Main ──────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="read everything and print the checks, write nothing")
    parser.add_argument("--coding-scores", type=Path, required=True, help="score_perlof.py output (p29)")
    parser.add_argument("--coding-annotation", type=Path, required=True, help="the annotation the scores were computed on: a coding_subset.py output, or the full "
                             "processed annotation (cls is then computed as coding_subset.py does)")
    parser.add_argument("--binary-sumstats", type=Path, required=True)
    parser.add_argument("--binary-gene-results", type=Path, required=True)
    args = parser.parse_args()

    bench_cfg = yaml.safe_load(BENCHMARK_CONFIG.read_text())
    required = {
        "--coding-scores": args.coding_scores, "--coding-annotation": args.coding_annotation,
        "--binary-sumstats": args.binary_sumstats, "--binary-gene-results": args.binary_gene_results,
        "experiment config": EXP_DIR / "config.yaml",
        "training pairs": EXP_DIR / "crossfit" / "training_variant_scores.parquet",
        "sumstats (notebook cell 5)": Path(SUMSTATS_FILE), "annotation (notebook cell 5)": Path(ANNOTATION_FILE),
        "proteingym": Path(bench_cfg["paths"]["proteingym"]), "clinvar": Path(bench_cfg["paths"]["clinvar"]),
    }
    missing = {k: str(p) for k, p in required.items() if not p.exists()}
    if missing:
        stop("missing inputs: " + "; ".join(f"{k}: {p}" for k, p in missing.items()))
    if not args.check and OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        stop(f"{OUT_DIR} is not empty; move it away first")
    config = yaml.safe_load((EXP_DIR / "config.yaml").read_text())
    n_rows = pl.scan_parquet(args.coding_scores).select(pl.len()).collect().item()
    n_anno = pl.scan_parquet(args.coding_annotation).select(pl.len()).collect().item()
    if n_rows != n_anno:
        print(f"!! the coding scores ({n_rows:,} rows) and the coding annotation ({n_anno:,}) differ in length")

    chr_prefixed = pl.scan_parquet(args.coding_scores).select(pl.col("id").first()).collect().item().startswith("chr")
    progress("coding SNVs of the focus genes")
    coding = coding_snvs(args)
    scores_lf = all_coding_scores(args)
    coding_keys = coding.select("id", "region", SCORE_COL, "scored_by", "is_training_row", "in_training_gene", "cls")
    progress("quantitative traits")
    quant, trait_sd = quantitative(config, coding_keys)
    progress("binary traits")
    bin_variants, bin_genes = binary(args, coding_keys)
    progress("ProteinGym")
    pg = proteingym(bench_cfg, scores_lf, chr_prefixed)
    progress("ClinVar")
    clin = clinvar(bench_cfg, coding, chr_prefixed)
    progress("routing per gene")
    routing = routing_genes(scores_lf)
    progress("score consistency")
    consistency = score_consistency(scores_lf)
    progress("done reading")

    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        checks(coding, consistency, quant, bin_variants, bin_genes, pg, clin, chr_prefixed)
    print(log.getvalue())

    tables = {
        "coding_scores_focus_genes.parquet": coding,
        "genebass_quant_sumstats_scored.parquet": quant,
        "trait_sd.parquet": trait_sd,
        "genebass_binary_scored.parquet": bin_variants,
        "genebass_binary_gene_results.parquet": bin_genes,
        "proteingym_scored.parquet": pg,
        "clinvar_scored.parquet": clin,
        "routing_genes.parquet": routing,
    }
    assert_summary_level(tables)
    if args.check:
        print("--check: nothing written. Rows:", {k: v.height for k, v in tables.items()})
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.write_parquet(OUT_DIR / name)
    snapshot = OUT_DIR / "snapshot"
    snapshot.mkdir()
    shutil.copy(EXP_DIR / "config.yaml", snapshot / f"experiment_config_{MODEL}.yaml")
    shutil.copy(CALIBRATION_NOTEBOOK, snapshot / CALIBRATION_NOTEBOOK.name)
    shutil.copy(REPO / "configs" / "benchmarks.yaml", snapshot / "benchmarks.yaml")
    shutil.copy(Path(__file__), snapshot / Path(__file__).name)
    (snapshot / "checks.txt").write_text(log.getvalue())

    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    sources = {
        "coding_scores_focus_genes.parquet": f"{args.coding_annotation} + {args.coding_scores}, focus genes",
        "genebass_quant_sumstats_scored.parquet": f"{SUMSTATS_FILE}: focus-gene pairs with gene p <= {GENE_PVAL_THRESHOLD:g} "
                                                  f"and the training pairs, AC <= {MAX_AC}, beta / SE in trait SD, coding SNVs",
        "trait_sd.parquet": f"notebook cell 12 over all pairs with gene p <= {GENE_PVAL_THRESHOLD:g}, semi-joined to {ANNOTATION_FILE}",
        "genebass_binary_scored.parquet": f"{args.binary_sumstats}: one row per variant and pair, AC <= {MAX_AC}, coding SNVs, "
                                          "pLoF-mask burden P from the gene results; beta = SAIGE BETA (log OR), w = 1/SE^2 locally",
        "genebass_binary_gene_results.parquet": f"{args.binary_gene_results} (all traits and masks)",
        "proteingym_scored.parquet": f"{bench_cfg['paths']['proteingym']} + p29 coding scores",
        "clinvar_scored.parquet": f"{bench_cfg['paths']['clinvar']} P/LP vs B/LB, focus genes, + coding annotation and scores",
        "routing_genes.parquet": f"{args.coding_scores} + {EXP_DIR}/crossfit/training_variant_scores.parquet",
    }
    lines = [
        "# PerLoF drug-target bundle (p29)", "",
        f"- date: {datetime.datetime.now().isoformat(timespec='seconds')}, host: {socket.getfqdn()}",
        f"- repo commit: {commit}",
        f"- model: `{MODEL}` ({EXP_DIR}); score column `{SCORE_COL}`; `scored_by` fold<k> = held out, full = not a training gene",
        "- `cls`: the classes of coding_subset.py (LOFTEE HC, LOFTEE LC, missense / inframe, synonymous)",
        "- `in_anchor_half`: `id.hash(seed=0) % 2 == 0`, computed on the remote",
        "- summary-level only: no individual ID columns", "",
    ]
    total = 0
    for name, source in sources.items():
        size = (OUT_DIR / name).stat().st_size
        total += size
        lines += [f"## `{name}`", "", f"- source: {source}", f"- rows: {tables[name].height:,}", f"- size: {size / 1e6:.1f} MB",
                  f"- columns: {', '.join(f'`{c}`' for c in tables[name].columns)}", ""]
    (OUT_DIR / "MANIFEST.md").write_text("\n".join(lines))
    total = sum(p.stat().st_size for p in OUT_DIR.rglob("*") if p.is_file())
    print(f"\nbundle: {OUT_DIR}, {total / 1e6:.1f} MB")
    print(f"rsync -avP {socket.getfqdn()}:{OUT_DIR}/ <local repo>/analysis/export/drugtarget_bundle_p29/")


if __name__ == "__main__":
    main()
