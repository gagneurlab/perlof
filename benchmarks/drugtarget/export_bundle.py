"""Step A of the PerLoF drug-target analysis: export a self-contained, summary-level data bundle.

Writes export/drugtarget_bundle/ (repo root): the scored ProteinGym, Genebass (quantitative and
binary) and ClinVar tables, the Genebass gene-level results and phenotype manifest, the crossfit
routing, the pLoF calibration anchors, and snapshots of the configs and the code whose
conventions the local analysis reuses. MANIFEST.md lists every file. No analysis, no plots.

The PerLoF scores are never recomputed: the cached benchmark scores
(<exp_dir>/benchmark_scores/<set>.parquet) and the crossfit held-out scores
(<exp_dir>/crossfit/variant_scores.parquet) are read as they are; the script stops if one is
missing. Nothing outside the bundle folder is written (`db.score_all` builds its variant files
in a temporary directory).

    python benchmarks/drugtarget/export_bundle.py
    python benchmarks/drugtarget/export_bundle.py --proteingym-reference <path>/DMS_substitutions.csv
"""

import argparse
import datetime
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
sys.path.insert(0, str(BENCHMARKS))
import deeprvat_benchmarks as db  # noqa: E402

OUT_DIR = REPO / "export" / "drugtarget_bundle"
SETS = ("genebass", "proteingym", "clinvar")
# PerLoF = p16_rawema_ens8, PerLoF+ = p19_feat_ens8 (paper_style.PERLOF, PERLOF_PLUS); the
# quantitative calibration (plof_scaling_slimv2.ipynb) and the routing use MAIN_MODEL's crossfit
MAIN_MODEL = "p16_rawema_ens8"
EXPECTED_MODELS = {"p16_rawema_ens8": "PerLoF", "p19_feat_ens8": "PerLoF+"}

GENEBASS_DIR = Path("${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/genebass")
# disease_calibration_genebass.ipynb
BINARY_SUMSTATS_FILE = GENEBASS_DIR / "genebass_binary_variant_effects.parquet"
BINARY_GENE_TRAIT_PAIRS_FILE = GENEBASS_DIR / "genebass_binary_gene_trait_pairs_pLoF_missense_P0.0001.parquet"
# utils/genebass/01_read_hail_sumstats.ipynb: continuous traits, pLoF and missense masks, P < 0.05
QUANT_GENE_TRAIT_PAIRS_FILE = GENEBASS_DIR / "genebass_gene_trait_pairs_pLoF_missense_P0.05_20missingness.parquet"
# the ProteinGym reference file is not referenced in the repo: the first of these that exists,
# unless --proteingym-reference is given
PROTEINGYM_REFERENCE_CANDIDATES = [
    Path("${PERLOF_DATA}/project/deeprvat/ukb_gym/experimental_assays/protein_gym/DMS_substitutions.csv"),
    Path("${PERLOF_DATA}/project/deeprvat/ukb_gym/experimental_assays/protein_gym/DMS_ProteinGym_substitutions/DMS_substitutions.csv"),
    Path("${PERLOF_DATA}/project/ukbbgym/annotation_files/proteingym/DMS_substitutions.csv"),
    Path("${PERLOF_DATA}/project/ukbbgym/data/other_benchmarks/DMS_substitutions.csv"),
]

MAX_AC = 100  # rare variants, as in both calibration notebooks
# quantitative traits: the pairs exported (plof_scaling_slimv2.ipynb, EXPORT_GENE_PVAL_THRESHOLD)
QUANT_GENE_PVAL_THRESHOLD = 1e-4
# binary traits (disease_calibration_genebass.ipynb): the pairs of Fig 2b, and the anchor filter
BINARY_GENE_PVAL_THRESHOLD = 2.5e-6
MIN_ANCHOR_ALLELES = 10
# above this many rows the binary table is restricted to the ProteinGym genes
BINARY_MAX_ROWS = 50_000_000

# column names that would identify individuals (compared case-insensitively)
INDIVIDUAL_ID_COLUMNS = {
    "eid", "n_eid", "f.eid", "sample", "samples", "s", "iid", "fid", "sample_id", "sampleid",
    "individual", "individual_id", "participant", "participant_id", "subject", "subject_id", "person_id",
}

CODE_FILES = [
    BENCHMARKS / "deeprvat_benchmarks.py",
    BENCHMARKS / "calibration_plots.py",
    BENCHMARKS / "paper_style.py",
    BENCHMARKS / "paper_panels.py",
    REPO / "src" / "deeprvat2_sumstats" / "sumstats_data.py",
]
CONFIG_FILES = [REPO / "configs" / "deeprvat_benchmarks.yaml", REPO / "configs" / "benchmarks.yaml"]


# ── Variant classes (plof_scaling_slimv2.ipynb, disease_calibration_genebass.ipynb) ──


def has(*cols):
    return pl.any_horizontal(pl.col(c).cast(pl.Float64).fill_null(0) == 1 for c in cols)


# first match wins
CLASS_ORDER = ["LOFTEE HC", "LOFTEE LC", "PTV, not LOFTEE", "missense / inframe", "splice region", "synonymous", "other"]


def consequence_class(plof_col):
    return (
        pl.when(has(plof_col)).then(pl.lit("LOFTEE HC"))
        .when(has("loftee_lc")).then(pl.lit("LOFTEE LC"))
        .when(has("consequence_stop_gained", "consequence_frameshift_variant",
                  "consequence_splice_acceptor_variant", "consequence_splice_donor_variant"))
        .then(pl.lit("PTV, not LOFTEE"))
        .when(has("consequence_missense_variant", "consequence_inframe_deletion", "consequence_inframe_insertion",
                  "consequence_protein_altering_variant", "consequence_start_lost", "consequence_stop_lost"))
        .then(pl.lit("missense / inframe"))
        .when(has("consequence_splice_region_variant", "consequence_splice_donor_region_variant"))
        .then(pl.lit("splice region"))
        .when(has("consequence_synonymous_variant")).then(pl.lit("synonymous"))
        .otherwise(pl.lit("other"))
        .cast(pl.Enum(CLASS_ORDER))
        .alias("cls")
    )


# ── Checks ────────────────────────────────────────────────────────────────


def preflight(cfg, models, main_config, proteingym_reference):
    """Every input exists, in particular the score caches (nothing is re-scored)."""
    required = {f"paths.{k}": Path(cfg["paths"][k]) for k in ("genebass_master", "genebass_anno", "proteingym", "clinvar")}
    for name, exp_dir in models.items():
        exp_dir = Path(exp_dir)
        required[f"{name} config"] = exp_dir / "config.yaml"
        required[f"{name} crossfit scores"] = exp_dir / "crossfit" / "variant_scores.parquet"
        required[f"{name} crossfit training scores"] = exp_dir / "crossfit" / "training_variant_scores.parquet"
        for s in SETS:
            required[f"{name} cached {s} scores"] = exp_dir / db.SCORE_DIR / f"{s}.parquet"
    required["sumstats_file"] = Path(main_config["sumstats_file"])
    required["annotation_file"] = Path(main_config["annotation_file"])
    required["binary sumstats"] = BINARY_SUMSTATS_FILE
    required["binary gene-trait pairs"] = BINARY_GENE_TRAIT_PAIRS_FILE
    missing = {k: str(p) for k, p in required.items() if not p.exists()}
    if proteingym_reference is None:
        missing["ProteinGym reference"] = "none of " + ", ".join(map(str, PROTEINGYM_REFERENCE_CANDIDATES))
    if missing:
        print("STOP: missing inputs (nothing was written, nothing re-scored):")
        for k, p in missing.items():
            print(f"  {k}: {p}")
        sys.exit(1)


def assert_summary_level(tables):
    """No table has a column that identifies individuals."""
    offending = {
        name: hits
        for name, frame in tables.items()
        if (hits := [c for c in frame.collect_schema().names() if c.lower() in INDIVIDUAL_ID_COLUMNS])
    }
    if offending:
        print("STOP: tables with individual-level ID columns (nothing was written):")
        for name, hits in offending.items():
            print(f"  {name}: {hits}")
        sys.exit(1)


# ── Tables ────────────────────────────────────────────────────────────────


def proteingym_scored(cfg, scores):
    """All rows of the ProteinGym benchmark table with every score, the DMS score and the PerLoF
    scores, joined as in `db.proteingym_benchmark` (the scores are on `chr`-prefixed ids)."""
    pg = pl.read_parquet(cfg["paths"]["proteingym"])
    out = (
        pg.with_columns(id_chr=pl.concat_str(pl.lit("chr"), pl.col("id")))
        .join(scores.rename({"id": "id_chr"}), on=["id_chr", "region"], how="left", validate="m:1")
        .with_columns(
            # db.proteingym_unit_correlations: rho with dms_score times -1 x the score's direction
            dms_score_orientation=pl.lit("higher = fitter (less damaging)"),
        )
    )
    assert out.height == pg.height
    return out


def heldout_scores(models):
    """(id, region, <model>..., scored_by, in_training_gene): the crossfit held-out score of every
    version (each variant by a model that has not seen its gene) and the routing of MAIN_MODEL."""
    wide = None
    for name, exp_dir in models.items():
        cols = ["id", "region", "score"] + (["model", "in_training_gene"] if name == MAIN_MODEL else [])
        this = pl.read_parquet(Path(exp_dir) / "crossfit" / "variant_scores.parquet", columns=cols).rename({"score": name})
        if name == MAIN_MODEL:
            this = this.rename({"model": "scored_by"})
        # inner, as in disease_calibration_genebass.ipynb
        wide = this if wide is None else wide.join(this, on=["id", "region"], how="inner", validate="1:1")
    return wide


def quantitative_tables(main_config, models, scores_wide, classes):
    """plof_scaling_slimv2.ipynb up to the anchors, for every gene-trait pair with gene-level
    p <= QUANT_GENE_PVAL_THRESHOLD (not only the training pairs): the variant rows (AC <= MAX_AC,
    betas in trait SD) and the per-pair pLoF anchor."""
    kw = main_config["sumstats"]
    sumstats = pl.scan_parquet(main_config["sumstats_file"])
    train_pairs = (
        pl.read_parquet(Path(models[MAIN_MODEL]) / "crossfit" / "training_variant_scores.parquet",
                        columns=["region", "phenotype", "beta1"])
        .unique()
        .select("region", "phenotype", beta1_training="beta1", is_training_pair=pl.lit(True))
    )
    pairs = (
        sumstats.filter(pl.col(kw["gene_pval_col"]) <= QUANT_GENE_PVAL_THRESHOLD)
        .group_by("region", pl.col(kw["pheno_col"]).alias("phenotype"))
        .agg(gene_pval=pl.col(kw["gene_pval_col"]).min())
        .collect()
        .filter(~pl.col("region").is_in(kw.get("genes_to_exclude") or []))
        .join(train_pairs, on=["region", "phenotype"], how="left", validate="1:1")
        .with_columns(pl.col("is_training_pair").fill_null(False))
    )
    assert pairs["is_training_pair"].sum() == train_pairs.height, "training pairs missing from the exported pairs"
    trait_sd = (
        sumstats.join(pl.scan_parquet(main_config["annotation_file"]).select("id", "region"), on=["id", "region"], how="semi")
        .filter(
            (pl.col(kw["gene_pval_col"]) <= QUANT_GENE_PVAL_THRESHOLD)
            & (pl.col(kw["variant_threshold_col"]).round() <= kw["variant_threshold"])
            & (pl.col(kw["se_col"]) > 0)
            & pl.col(kw["target_col"]).is_not_null()
            & pl.col(kw["target_col"]).is_finite()
        )
        .group_by(pl.col(kw["pheno_col"]).alias("phenotype"))
        .agg(
            trait_sd=(pl.col("AC_proxy") * pl.col(kw["se_col"]) ** 2).median().sqrt()
            if kw["standardize_targets_per_trait"] else pl.lit(1.0)
        )
        .collect()
    )
    variants = (
        sumstats.select(
            "id", "region",
            pl.col(kw["pheno_col"]).alias("phenotype"),
            pl.col(kw["target_col"]).alias("beta_raw"),
            pl.col(kw["se_col"]).alias("SE_raw"),
            pl.col(kw["variant_threshold_col"]).round().alias("ac"),
        )
        .join(pairs.lazy().drop("beta1_training"), on=["region", "phenotype"], how="inner")
        .filter((pl.col("ac") <= MAX_AC) & (pl.col("SE_raw") > 0) & pl.col("beta_raw").is_not_null() & pl.col("beta_raw").is_finite())
        .join(trait_sd.lazy(), on="phenotype", how="left")
        .with_columns(beta=pl.col("beta_raw") / pl.col("trait_sd"), SE=pl.col("SE_raw") / pl.col("trait_sd"))
        .with_columns(weight_beta=1 / pl.col("SE") ** 2)
        .join(scores_wide.lazy(), on=["id", "region"], how="inner")  # variants without annotation have no score
        .join(classes, on=["id", "region"], how="left")
        .with_columns(is_anchor=(pl.col("ac") <= kw["variant_threshold"]) & (pl.col("cls") == "LOFTEE HC"))
        .collect()
    )
    assert variants["cls"].null_count() == 0
    anchor = (
        variants.filter("is_anchor")
        .group_by("region", "phenotype")
        .agg(
            beta1=(pl.col("weight_beta") * pl.col("beta")).sum() / pl.col("weight_beta").sum(),
            v1=1 / pl.col("weight_beta").sum(),
            n_hc=pl.len(),
        )
        .join(pairs, on=["region", "phenotype"], how="left", validate="1:1")
        .join(trait_sd, on="phenotype", how="left")
        .with_columns(
            trait_class=pl.lit("quantitative"),
            anchor_type=pl.lit(f"LOFTEE HC, AC <= {kw['variant_threshold']}, IVW of beta / trait_sd"),
            beta1_se=pl.col("v1").sqrt(),
            passes_anchor_filters=(pl.col("n_hc") >= kw["min_plof_variants"]) & (pl.col("beta1").abs() >= kw["min_abs_beta1"]),
        )
        # the pairs of Fig 1b (GENE_TRAIT_PAIRS = "training_pairs")
        .with_columns(used_in_paper_calibration=pl.col("is_training_pair") & pl.col("passes_anchor_filters"))
    )
    return variants, anchor


def binary_tables(main_config, scores_wide, classes):
    """disease_calibration_genebass.ipynb: the rare variants (AC 1..MAX_AC) of every binary gene-trait
    pair, one row per variant and pair with the pLoF-mask burden p-value, the held-out scores and the
    variant class; and the per-pair pLoF anchors."""
    kw = main_config["sumstats"]
    plof_burden = (
        pl.scan_parquet(BINARY_GENE_TRAIT_PAIRS_FILE).filter(pl.col("annotation") == "pLoF")
        .select("region", "pheno_key", "Pvalue_Burden", "BETA_Burden", "SE_Burden")
    )
    variants = (
        pl.scan_parquet(BINARY_SUMSTATS_FILE)
        .drop("Pvalue_Burden", "BETA_Burden", "SE_Burden")
        .unique(subset=["id", "region", "pheno_key"])
        .join(plof_burden, on=["region", "pheno_key"], how="left")
        .filter(pl.col("AC").is_between(1, MAX_AC) & pl.col("AF_cases").is_not_null() & pl.col("AF_controls").is_not_null())
        .with_columns(
            alleles_cases=(2 * pl.col("n_cases") * pl.col("AF_cases")).round(),
            alleles_controls=(2 * pl.col("n_controls") * pl.col("AF_controls")).round(),
        )
        .join(scores_wide.lazy(), on=["id", "region"], how="inner")  # variants without annotation have no score
        .join(classes, on=["id", "region"], how="left")
    )
    hc = (
        variants.filter((pl.col("cls") == "LOFTEE HC") & (pl.col("SE") > 0) & pl.col("BETA").is_finite())
        .select("region", "pheno_key", "AC", "BETA", "SE", "n_cases", "n_controls", "alleles_cases", "alleles_controls")
        .collect()
    )
    alleles = pl.col("alleles_cases") + pl.col("alleles_controls")
    prevalence = pl.col("n_cases") / (pl.col("n_cases") + pl.col("n_controls"))

    def anchor(rows, weight, anchor_type, passes):
        return (
            rows.with_columns(w=weight)
            .group_by("region", "pheno_key")
            .agg(beta1=(pl.col("w") * pl.col("BETA")).sum() / pl.col("w").sum(), v1=1 / pl.col("w").sum(),
                 n_hc=pl.len(), n_alleles=alleles.sum())
            .with_columns(anchor_type=pl.lit(anchor_type), beta1_se=pl.col("v1").sqrt(), passes_anchor_filters=passes)
        )

    anchors = pl.concat([
        # Fig 2b: all HC variants up to MAX_AC, score-test weights AC p (1 - p)
        anchor(hc, pl.col("AC") * prevalence * (1 - prevalence), f"LOFTEE HC, AC <= {MAX_AC}, weight AC p(1-p) (Fig 2b)",
               pl.col("n_alleles") >= MIN_ANCHOR_ALLELES),
        # the reference AC window of training, SAIGE SE weights
        anchor(hc.filter(pl.col("AC") <= kw["variant_threshold"]), 1 / pl.col("SE") ** 2,
               f"LOFTEE HC, AC <= {kw['variant_threshold']}, weight 1 / SE^2", pl.col("n_hc") >= kw["min_plof_variants"]),
    ])
    pair_info = (
        pl.scan_parquet(BINARY_SUMSTATS_FILE).select("region", "pheno_key", "description", "n_cases", "n_controls")
        .unique(["region", "pheno_key"]).join(plof_burden.select("region", "pheno_key", gene_pval="Pvalue_Burden"),
                                              on=["region", "pheno_key"], how="left")
        .collect()
    )
    # the pairs of Fig 2b: pLoF burden p <= BINARY_GENE_PVAL_THRESHOLD, the most significant trait per gene
    fig2b_pairs = (
        pair_info.filter(pl.col("gene_pval") <= BINARY_GENE_PVAL_THRESHOLD).sort("gene_pval", "pheno_key")
        .unique(subset=["region"], keep="first", maintain_order=True).select("region", "pheno_key", fig2b_pair=pl.lit(True))
    )
    anchors = (
        anchors.join(pair_info, on=["region", "pheno_key"], how="left")
        .join(fig2b_pairs, on=["region", "pheno_key"], how="left")
        .with_columns(
            trait_class=pl.lit("binary"),
            used_in_paper_calibration=pl.col("fig2b_pair").fill_null(False) & pl.col("passes_anchor_filters")
            & pl.col("anchor_type").str.contains("Fig 2b"),
        )
        .drop("fig2b_pair")
    )
    return variants, anchors


def routing_genes(models):
    """Per version and gene of its crossfit scores: training gene or not, its training trait(s),
    the fold that held it out and the anchor β₁ of training."""
    out = []
    for name, exp_dir in models.items():
        crossfit = Path(exp_dir) / "crossfit"
        genes = (
            pl.scan_parquet(crossfit / "variant_scores.parquet")
            .filter(pl.col("region").is_not_null())
            .group_by("region")
            .agg(in_training_gene=pl.col("in_training_gene").any(), n_variants=pl.len(),
                 scored_by=pl.col("model").cast(pl.String).unique().sort())
            .collect()
        )
        training = (
            pl.read_parquet(crossfit / "training_variant_scores.parquet", columns=["region", "phenotype", "beta1", "fold"])
            .unique()
            .group_by("region")
            .agg(training_trait=pl.col("phenotype").unique().sort(), fold=pl.col("fold").unique().sort(),
                 training_beta1=pl.col("beta1").unique().sort())
        )
        out.append(
            genes.join(training, on="region", how="full", coalesce=True)
            .with_columns(version=pl.lit(name), is_training_gene=pl.col("training_trait").is_not_null())
        )
    return pl.concat(out, how="diagonal_relaxed").sort("version", "region")


def gene_results():
    """The Genebass gene-level burden results extracted on the remote (thresholded extractions of
    results.mt, not the full table), quantitative and binary, in one table."""
    tables = []
    if QUANT_GENE_TRAIT_PAIRS_FILE.exists():
        tables.append(pl.scan_parquet(QUANT_GENE_TRAIT_PAIRS_FILE).with_columns(
            trait_class=pl.lit("quantitative"), source_file=pl.lit(QUANT_GENE_TRAIT_PAIRS_FILE.name)))
    tables.append(pl.scan_parquet(BINARY_GENE_TRAIT_PAIRS_FILE).with_columns(
        trait_class=pl.lit("binary"), source_file=pl.lit(BINARY_GENE_TRAIT_PAIRS_FILE.name)))
    return pl.concat(tables, how="diagonal_relaxed")


MANIFEST_COLUMNS = ["pheno_key", "trait_type", "phenocode", "pheno_sex", "coding", "modifier", "description",
                    "coding_description", "category", "n_cases", "n_controls", "trait_class"]


def phenotype_manifest(gene_results_lf):
    names = gene_results_lf.collect_schema().names()
    cols = [c for c in MANIFEST_COLUMNS if c in names]
    key = [c for c in ["trait_type", "phenocode", "pheno_sex", "coding", "modifier"] if c in names]
    return gene_results_lf.select(cols).unique(key or None).sort(key or cols)


# ── Main ──────────────────────────────────────────────────────────────────


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()


def describe(path):
    """rows, columns and size of a written file (parquet / csv), or of a folder."""
    if path.is_dir():
        files = [p for p in path.rglob("*") if p.is_file()]
        return None, [str(p.relative_to(path)) for p in files], sum(p.stat().st_size for p in files)
    if path.suffix == ".parquet":
        lf = pl.scan_parquet(path)
        return lf.select(pl.len()).collect().item(), lf.collect_schema().names(), path.stat().st_size
    if path.suffix == ".csv":
        df = pl.read_csv(path, infer_schema_length=0)
        return df.height, df.columns, path.stat().st_size
    return None, [], path.stat().st_size


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--proteingym-reference", type=Path, default=None, help="DMS_substitutions.csv")
    parser.add_argument("--binary-max-rows", type=int, default=BINARY_MAX_ROWS)
    args = parser.parse_args()

    cfg = db.load_config()
    models = dict(cfg["deeprvat_models"])
    assert set(models) == set(EXPECTED_MODELS), f"deeprvat_models are {sorted(models)}, expected {sorted(EXPECTED_MODELS)}"
    main_config = yaml.safe_load(open(Path(models[MAIN_MODEL]) / "config.yaml"))
    reference = args.proteingym_reference or next((p for p in PROTEINGYM_REFERENCE_CANDIDATES if p.exists()), None)
    if reference is not None and not reference.exists():
        reference = None
    preflight(cfg, models, main_config, reference)
    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        print(f"STOP: {OUT_DIR} is not empty; move it away first")
        sys.exit(1)

    # ── build every table (lazy where large) ──
    scores = db.score_all(cfg, models, rerun=False, sets=SETS)
    routing = db.routing_table(models, SETS)
    scores_wide = heldout_scores(models)
    plof_col = main_config["sumstats"]["plof_col"]
    classes = pl.scan_parquet(main_config["annotation_file"]).select("id", "region", consequence_class(plof_col))

    pg = proteingym_scored(cfg, scores["proteingym"])
    genebass = pl.scan_parquet(cfg["paths"]["genebass_master"]).join(scores["genebass"].lazy(), on=["id", "region"], how="left")
    clinvar_rows = db.load_clinvar(cfg, list(models), scores["clinvar"])
    clinvar_schema = pl.scan_parquet(cfg["paths"]["clinvar"]).collect_schema().names()
    clinvar_extra = [c for c in ["clinical_significance", "gene_name", "gene_symbol", "gene", "review_status",
                                 "clinvar_review_status", "clnrevstat", "CLNREVSTAT", "gold_stars", "stars"]
                     if c in clinvar_schema and c not in clinvar_rows.columns]
    clinvar = clinvar_rows.join(
        pl.scan_parquet(cfg["paths"]["clinvar"]).select("id", "region", *clinvar_extra).unique(["id", "region"]).collect(),
        on=["id", "region"], how="left", validate="m:1",
    )
    quant_variants, quant_anchor = quantitative_tables(main_config, models, scores_wide, classes)
    binary_variants, binary_anchor = binary_tables(main_config, scores_wide, classes)
    n_binary = binary_variants.select(pl.len()).collect().item()
    binary_note = f"all {n_binary:,} rows"
    if n_binary > args.binary_max_rows:
        pg_genes = pg.select("region").drop_nulls().unique()
        binary_variants = binary_variants.join(pg_genes.lazy(), on="region", how="semi")
        binary_note = (f"RESTRICTED to the {pg_genes.height} ProteinGym genes (`region` of {cfg['paths']['proteingym']}): "
                       f"the full table has {n_binary:,} rows > {args.binary_max_rows:,}")
    anchors = pl.concat([quant_anchor, binary_anchor.rename({"pheno_key": "phenotype"})], how="diagonal_relaxed")
    gene_results_lf = gene_results()
    manifest = phenotype_manifest(gene_results_lf)
    score_config = db.anno_config(cfg["scores_config"], set(yaml.safe_load(open(cfg["scores_config"]))["variant_scores"]), list(models))
    routing_genes_df = routing_genes(models)

    # name -> (frame, source on the remote)
    tables = {
        "proteingym_scored.parquet": (pg, f"{cfg['paths']['proteingym']} + db.score_all(...)['proteingym'] "
                                          "(joined on chr-prefixed id, region as in db.proteingym_benchmark)"),
        "genebass_scored.parquet": (genebass, f"{cfg['paths']['genebass_master']} + db.score_all(...)['genebass']"),
        "genebass_quant_sumstats_scored.parquet": (
            quant_variants,
            f"{main_config['sumstats_file']} (pairs with gene p <= {QUANT_GENE_PVAL_THRESHOLD:g}, AC <= {MAX_AC}; beta, SE in "
            "trait SD) + crossfit held-out scores + class from annotation_file, as plof_scaling_slimv2.ipynb"),
        "genebass_binary_scored.parquet": (
            binary_variants,
            f"{BINARY_SUMSTATS_FILE} (AC 1..{MAX_AC}, one row per variant and pair, pLoF-mask burden from "
            f"{BINARY_GENE_TRAIT_PAIRS_FILE.name}) + crossfit held-out scores + class, as "
            f"disease_calibration_genebass.ipynb; {binary_note}"),
        "genebass_gene_results.parquet": (
            gene_results_lf,
            f"{QUANT_GENE_TRAIT_PAIRS_FILE if QUANT_GENE_TRAIT_PAIRS_FILE.exists() else '(quantitative file missing)'} "
            f"and {BINARY_GENE_TRAIT_PAIRS_FILE}: thresholded extractions of Genebass results.mt (continuous: P < 0.05, "
            "pLoF + missense masks; binary: P <= 1e-4), not the full gene-level results"),
        "phenotype_manifest.parquet": (manifest, "the phenotype columns of genebass_gene_results.parquet (unique)"),
        "clinvar_scored.parquet": (clinvar, f"db.load_clinvar on {cfg['paths']['clinvar']} (P/LP vs B/LB SNVs) + {clinvar_extra}"),
        "routing.parquet": (routing, "db.routing_table(models, ('genebass', 'proteingym', 'clinvar'))"),
        "routing_genes.parquet": (routing_genes_df, "<exp_dir>/crossfit/variant_scores.parquet + training_variant_scores.parquet"),
        "calibration_anchor.parquet": (
            anchors,
            "pLoF anchors beta1, v1 = Var(beta1), beta1_se: quantitative as plof_scaling_slimv2.ipynb (all pairs with gene p <= "
            f"{QUANT_GENE_PVAL_THRESHOLD:g}), binary as disease_calibration_genebass.ipynb (all pairs); "
            "used_in_paper_calibration marks the pairs of Fig 1b / 2b"),
        "score_config.parquet": (score_config, f"db.anno_config of {cfg['scores_config']}: label, color, direction of every score"),
    }
    reference_columns = pl.read_csv(reference, n_rows=1, infer_schema_length=0)
    assert_summary_level({name: frame.lazy() for name, (frame, _) in tables.items()} | {"proteingym_reference.csv": reference_columns.lazy()})

    # ── write ──
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name, (frame, source) in tables.items():
        print(f"writing {name}")
        if isinstance(frame, pl.LazyFrame):
            frame.sink_parquet(OUT_DIR / name)
        else:
            frame.write_parquet(OUT_DIR / name)
        sources[name] = source
    shutil.copy(reference, OUT_DIR / "proteingym_reference.csv")
    sources["proteingym_reference.csv"] = f"{reference} (copied as is)"

    config_dir = OUT_DIR / "config_snapshot"
    config_dir.mkdir()
    for f in CONFIG_FILES:
        shutil.copy(f, config_dir / f.name)
    (config_dir / "deeprvat_models.yaml").write_text(yaml.safe_dump({"deeprvat_models": models}, sort_keys=False))
    for name, exp_dir in models.items():
        shutil.copy(Path(exp_dir) / "config.yaml", config_dir / f"experiment_config_{name}.yaml")
    sources["config_snapshot"] = (f"{', '.join(str(f.relative_to(REPO)) for f in CONFIG_FILES)}, the deeprvat_models mapping, "
                                  "and each experiment's config.yaml")
    code_dir = OUT_DIR / "code_snapshot"
    code_dir.mkdir()
    for f in CODE_FILES:
        shutil.copy(f, code_dir / f.name)
    sources["code_snapshot"] = ", ".join(str(f.relative_to(REPO)) for f in CODE_FILES)

    # ── MANIFEST.md ──
    commit, dirty = git("rev-parse", "HEAD"), git("status", "--porcelain")
    labels = yaml.safe_load(open(cfg["scores_config"]))["variant_scores"]["deeprvat"]
    lines = [
        "# PerLoF drug-target bundle", "",
        f"- date: {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"- host: {socket.getfqdn()}",
        f"- repo: {REPO}, commit {commit}" + (" (working tree has uncommitted changes)" if dirty else ""),
        "- PerLoF models (score column = model name; label from configs/benchmarks.yaml):",
        *[f"  - `{n}` = {labels.get(n, {}).get('label', n)}: {d}" for n, d in models.items()],
        f"- crossfit routing / quantitative calibration from `{MAIN_MODEL}`; held-out scores of both versions",
        "- ProteinGym `dms_score`: higher = fitter (less damaging); PerLoF and the scores of score_config.parquet are "
        "oriented by `annotation_dir` (higher x direction = more deleterious)",
        f"- binary table: {binary_note}",
        "- variant class `cls`: the first-match classes of plof_scaling_slimv2.ipynb, from the training annotation_file",
        "- summary-level only: checked that no table has an individual ID column "
        f"({', '.join(sorted(INDIVIDUAL_ID_COLUMNS))})", "",
    ]
    total = 0
    for name, source in sources.items():
        n_rows, columns, size = describe(OUT_DIR / name)
        total += size
        lines += [f"## `{name}`", "", f"- source: {source}", f"- rows: {n_rows:,}" if n_rows is not None else "- rows: -",
                  f"- size: {size / 1e6:.1f} MB", f"- columns ({len(columns)}): {', '.join(f'`{c}`' for c in columns)}", ""]
    (OUT_DIR / "MANIFEST.md").write_text("\n".join(lines))

    # ── summary ──
    print("\nbundle:", OUT_DIR)
    for name in sources:
        n_rows, columns, size = describe(OUT_DIR / name)
        print(f"  {size / 1e6:10.1f} MB  {'' if n_rows is None else f'{n_rows:>12,} rows'}  {name}")
    print(f"binary table: {binary_note}")
    print(f"total: {total / 1e9:.2f} GB")
    print(f"\nrsync -avP {socket.getfqdn()}:{OUT_DIR}/ ~/Documents/perlof_drugtarget/bundle/")


if __name__ == "__main__":
    main()
