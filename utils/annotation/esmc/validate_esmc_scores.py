"""
Sanity checks for precomputed ESM-C scores (output of precompute_esmc_scores.py).

  1. Integrity   19 substitutions per scored residue, no nulls / NaNs / duplicates.
  2. BLOSUM62    the mean LLR per (ref, alt) pair should follow BLOSUM62.
  3. ESM-1v      raw ESM-1v LLRs from the popEVE release (RefSeq proteins, matched
                 to our canonical proteins by gene name + reference-residue agreement).
  4. AlphaMissense  joined on ENST + protein variant (expect a negative correlation:
                 AM is a pathogenicity score, the LLR is a fitness score).
  5. ClinVar     AUROC for pathogenic vs benign missense on the variants all
                 scores cover (genomic -> protein mapping via the AlphaMissense table).

Usage:
    python validate_esmc_scores.py --esmc-dir $PERLOF_DATA/project/.../esmc \\
        --popeve-np-gene popeve_np_gene.tsv
where popeve_np_gene.tsv (NP id <TAB> gene) comes from the popEVE VCF:
    zcat grch38_popEVE_ukbb_*.vcf.gz | grep -v '^#' | cut -f8 | cut -d';' -f1,2 \\
        | uniq | sort -u | sed 's/protein=//; s/;gene=/\\t/'
"""

import argparse
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
# data root: $PERLOF_DATA, else data/ in the repository (README.md)
DATA_ROOT = os.environ.get("PERLOF_DATA") or str(Path(__file__).resolve().parents[3] / "data")
DEFAULT_AM = f"{DATA_ROOT}/databases/alphamissense/AlphaMissense_hg38.tsv.gz"
DEFAULT_CLINVAR = f"{DATA_ROOT}/raw/clinvar/vcf_GRCh38/clinvar_20230717.vcf.gz"
DEFAULT_POPEVE_ZIP = f"{DATA_ROOT}/raw/popEVE/popEVE_ukbb_20250312.zip"
DEFAULT_BLOSUM = (
    f"{DATA_ROOT}/project/g2p_shared_data_not_protected/annotation_data/blosum62.sij"
)

PATHOGENIC = {"Pathogenic", "Likely_pathogenic", "Pathogenic/Likely_pathogenic"}
BENIGN = {"Benign", "Likely_benign", "Benign/Likely_benign"}


def header(title):
    print(f"\n=== {title} ===")


def load_esmc(esmc_dir):
    return (
        pl.scan_parquet(f"{esmc_dir}/shard_*.parquet")
        .with_columns(pl.col(pl.Categorical).cast(pl.Utf8))
        .collect()
    )


def check_integrity(esmc):
    header("1. Integrity")
    n_prot = esmc["ensp_id"].n_unique()
    per_pos = esmc.group_by("ensp_id", "protein_position").len()
    dup = esmc.select("ensp_id", "protein_position", "alt_aa").is_duplicated().sum()
    print(f"rows {esmc.height:,}  proteins {n_prot:,}  genes {esmc['ensg_id'].n_unique():,}")
    print(f"rows per (protein, position): {sorted(per_pos['len'].unique().to_list())}")
    print(f"nulls {esmc['esmc_llr'].null_count()}  NaNs {esmc['esmc_llr'].is_nan().sum()}"
          f"  duplicate substitutions {dup}")
    print("esmc_llr quantiles:", {
        q: round(esmc["esmc_llr"].quantile(q), 2) for q in (0.01, 0.25, 0.5, 0.75, 0.99)
    })
    print(f"fraction LLR > 0 (alt more likely than ref): {(esmc['esmc_llr'] > 0).mean():.3f}")


def read_blosum(path):
    rows = [line.split() for line in open(path) if not line.startswith("#")]
    letters = rows[0]
    records = []
    for i, values in enumerate(rows[1:]):
        for j, v in enumerate(values):
            records += [(letters[i], letters[j], float(v)), (letters[j], letters[i], float(v))]
    return pl.DataFrame(records, schema=["ref_aa", "alt_aa", "blosum62"], orient="row").unique()


def check_blosum(esmc, blosum_path):
    header("2. Substitution matrix vs BLOSUM62")
    pair = esmc.group_by("ref_aa", "alt_aa").agg(mean_llr=pl.col("esmc_llr").mean())
    pair = pair.join(read_blosum(blosum_path), on=["ref_aa", "alt_aa"])
    rho = pair.select(pl.corr("mean_llr", "blosum62", method="spearman")).item()
    print(f"Spearman(mean LLR per pair, BLOSUM62) = {rho:.3f}  over {pair.height} pairs")
    print("least damaging pairs:", pair.sort("mean_llr", descending=True).head(6)
          .select(pl.format("{}>{} {}", "ref_aa", "alt_aa", pl.col("mean_llr").round(2)))
          .to_series().to_list())
    print("most damaging pairs: ", pair.sort("mean_llr").head(6)
          .select(pl.format("{}>{} {}", "ref_aa", "alt_aa", pl.col("mean_llr").round(2)))
          .to_series().to_list())
    by_alt = esmc.group_by("alt_aa").agg(pl.col("esmc_llr").mean()).sort("esmc_llr")
    print("mean LLR by alt aa:", dict(zip(by_alt["alt_aa"], by_alt["esmc_llr"].round(2))))


def load_popeve(zip_path, np_gene_path, esmc, n_proteins, seed):
    np_gene = pl.read_csv(np_gene_path, separator="\t", has_header=False,
                          new_columns=["np_id", "gene_name"])
    np_gene = np_gene.filter(pl.col("gene_name").is_in(esmc["gene_name"].unique().implode()))
    np_gene = np_gene.sample(min(n_proteins, np_gene.height), seed=seed)
    frames = []
    with zipfile.ZipFile(zip_path) as zf:
        names = {n.split("/")[-1].removesuffix(".csv"): n for n in zf.namelist()}
        for np_id, gene in np_gene.iter_rows():
            if np_id not in names:
                continue
            df = pl.read_csv(
                io.BytesIO(zf.read(names[np_id])),
                columns=["mutant", "ESM-1v"],
                schema_overrides={"ESM-1v": pl.Utf8},
            ).with_columns(pl.col("ESM-1v").cast(pl.Float64, strict=False))
            frames.append(df.with_columns(np_id=pl.lit(np_id), gene_name=pl.lit(gene)))
    return (
        pl.concat(frames)
        .rename({"ESM-1v": "esm1v"})
        .with_columns(
            ref_aa=pl.col("mutant").str.slice(0, 1),
            alt_aa=pl.col("mutant").str.slice(-1, 1),
            protein_position=pl.col("mutant").str.extract(r"(\d+)").cast(pl.Int32),
        )
        .drop("mutant")
        .filter(pl.col("esm1v").is_finite())
    )


def check_esm1v(esmc, args):
    header("3. ESM-1v (popEVE release)")
    pe = load_popeve(args.popeve_zip, args.popeve_np_gene, esmc, args.n_popeve_proteins, args.seed)
    # Same residue numbering only if the RefSeq protein matches our canonical one:
    # keep proteins whose reference residues agree at >= 99% of positions.
    esmc_ref = esmc.select("ensp_id", "gene_name", "protein_position", "ref_aa").unique()
    ref_check = (
        pe.select("np_id", "gene_name", "protein_position", "ref_aa").unique()
        .join(esmc_ref, on=["gene_name", "protein_position"], how="left", suffix="_esmc")
        .group_by("np_id", "ensp_id")
        .agg(agree=(pl.col("ref_aa") == pl.col("ref_aa_esmc")).mean(), n=pl.len())
        .filter(pl.col("agree") >= 0.99)
    )
    matched = (
        pe.join(ref_check.select("np_id", "ensp_id"), on="np_id")
        .join(esmc, on=["ensp_id", "protein_position", "ref_aa", "alt_aa"])
    )
    print(f"{pe['np_id'].n_unique()} popEVE proteins sampled, "
          f"{ref_check['np_id'].n_unique()} match a canonical ESM-C protein, "
          f"{matched.height:,} substitutions")
    rho = matched.select(pl.corr("esmc_llr", "esm1v", method="spearman")).item()
    r = matched.select(pl.corr("esmc_llr", "esm1v")).item()
    print(f"ESM-C vs ESM-1v: Spearman {rho:.3f}  Pearson {r:.3f}")
    per_prot = matched.group_by("ensp_id").agg(
        rho=pl.corr("esmc_llr", "esm1v", method="spearman")
    )
    print("per-protein Spearman quantiles:", {
        q: round(per_prot["rho"].quantile(q), 3) for q in (0.05, 0.25, 0.5, 0.75, 0.95)
    })
    return matched.select("ensp_id", "protein_position", "alt_aa", "esm1v")


def load_alphamissense(path):
    return (
        pl.read_csv(path, separator="\t", skip_rows=3,
                    columns=["#CHROM", "POS", "REF", "ALT", "transcript_id",
                             "protein_variant", "am_pathogenicity"],
                    schema_overrides={"POS": pl.Int64})
        .rename({"#CHROM": "chrom", "POS": "pos", "REF": "ref", "ALT": "alt"})
        .with_columns(
            enst_id=pl.col("transcript_id").str.split(".").list.first(),
            ref_aa=pl.col("protein_variant").str.slice(0, 1),
            alt_aa=pl.col("protein_variant").str.slice(-1, 1),
            protein_position=pl.col("protein_variant").str.extract(r"(\d+)").cast(pl.Int32),
        )
        .drop("transcript_id", "protein_variant")
    )


def check_alphamissense(esmc, am):
    header("4. AlphaMissense")
    # AM is per SNV; several SNVs can give the same substitution -> dedupe.
    am_sub = am.unique(["enst_id", "protein_position", "alt_aa"])
    joined = am_sub.join(esmc, on=["enst_id", "protein_position", "ref_aa", "alt_aa"])
    n_tx = am_sub.join(esmc.select("enst_id").unique(), on="enst_id")
    print(f"AM substitutions on our transcripts {n_tx.height:,}, "
          f"matched incl. ref aa {joined.height:,} ({joined.height / n_tx.height:.1%})")
    rho = joined.select(pl.corr("esmc_llr", "am_pathogenicity", method="spearman")).item()
    print(f"ESM-C LLR vs AM pathogenicity: Spearman {rho:.3f}  (expected negative)")
    joined = joined.with_columns(am_bin=pl.col("am_pathogenicity").cut([0.1, 0.34, 0.564, 0.9]))
    print(joined.group_by("am_bin").agg(n=pl.len(), median_llr=pl.col("esmc_llr").median())
          .sort("median_llr", descending=True))


def check_clinvar(esmc, am, esm1v, clinvar_path):
    header("5. ClinVar missense AUROC")
    cv = (
        pl.read_csv(clinvar_path, separator="\t", comment_prefix="##",
                    columns=["#CHROM", "POS", "REF", "ALT", "INFO"],
                    schema_overrides={"#CHROM": pl.Utf8, "POS": pl.Int64})
        .rename({"#CHROM": "chrom", "POS": "pos", "REF": "ref", "ALT": "alt"})
        .with_columns(
            chrom="chr" + pl.col("chrom"),
            clnsig=pl.col("INFO").str.extract(r"CLNSIG=([^;]+)"),
            revstat=pl.col("INFO").str.extract(r"CLNREVSTAT=([^;]+)"),
        )
        .filter(pl.col("clnsig").is_in(PATHOGENIC | BENIGN))
        .filter(~pl.col("revstat").str.contains("no_assertion"))
        .with_columns(label=pl.col("clnsig").is_in(PATHOGENIC).cast(pl.Int8))
        .select("chrom", "pos", "ref", "alt", "label")
    )
    df = cv.join(am, on=["chrom", "pos", "ref", "alt"]).join(
        esmc, on=["enst_id", "protein_position", "ref_aa", "alt_aa"]
    )
    print(f"ClinVar P/LP + B/LB missense on canonical transcripts: {df.height:,} "
          f"({df['label'].sum():,} pathogenic)")
    auc = lambda d, col, sign: roc_auc_score(d["label"], sign * d[col].to_numpy())  # noqa: E731
    print(f"  ESM-C (-LLR)        AUROC {auc(df, 'esmc_llr', -1):.3f}")
    print(f"  AlphaMissense       AUROC {auc(df, 'am_pathogenicity', 1):.3f}")
    sub = df.join(esm1v, on=["ensp_id", "protein_position", "alt_aa"])
    if sub.height and sub["label"].n_unique() == 2:
        print(f"  on the {sub.height:,} variants with ESM-1v ({sub['label'].sum():,} pathogenic):")
        print(f"    ESM-C (-LLR)      AUROC {auc(sub, 'esmc_llr', -1):.3f}")
        print(f"    ESM-1v (-LLR)     AUROC {auc(sub, 'esm1v', -1):.3f}")
        print(f"    AlphaMissense     AUROC {auc(sub, 'am_pathogenicity', 1):.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--esmc-dir", required=True)
    parser.add_argument("--popeve-np-gene", required=True)
    parser.add_argument("--popeve-zip", default=DEFAULT_POPEVE_ZIP)
    parser.add_argument("--alphamissense", default=DEFAULT_AM)
    parser.add_argument("--clinvar", default=DEFAULT_CLINVAR)
    parser.add_argument("--blosum", default=DEFAULT_BLOSUM)
    parser.add_argument("--n-popeve-proteins", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    pl.Config.set_tbl_rows(20)
    esmc = load_esmc(args.esmc_dir)
    check_integrity(esmc)
    check_blosum(esmc, args.blosum)
    esm1v = check_esm1v(esmc, args)
    am = load_alphamissense(args.alphamissense)
    check_alphamissense(esmc, am)
    check_clinvar(esmc, am, esm1v, args.clinvar)


if __name__ == "__main__":
    main()
