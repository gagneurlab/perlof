"""Build the AVI-objective training table: gnomAD v4.1 genome coding variants, AVI's labels, AVI's
trinucleotide-balanced resamples and chromosome split, with PERLoF's features.

PERLoF is the released model: its training table (--perlof-table) gives the features (its
annotation columns) and the training genes (the genes of its units).

Inputs:
- --faf-dir: the output of fetch_gnomad_faf.py (fafmax_faf95_max etc. per genome variant);
- --annotations: the processed gnomAD annotation table (one row per variant and gene);
- --fasta: the GRCh38 FASTA of the VEP runs (with .fai), for the trinucleotide context.

Steps (AVI's Methods, medRxiv 10.64898/2026.09.16.26363192; README.md):
1. Observed genome variants (AC > 0; PASS only unless --all-filters) inside cds_regions.bed (CDS and
   stop codons +-100 bp; only a prefilter, the region fetch_gnomad_faf.py downloads).
2. Label (FAF95_GRPMAX = fafmax_faf95_max): 1 rare if < 0.001 or missing (too few carriers for a FAF),
   0 common if in [0.001, 0.999); >= 0.999 dropped.
3. Join to the annotations, keeping only the coding rows (a coding consequence or a LOFTEE call,
   `perlof.release.is_coding`, PERLoF's coding definition); variants without one are dropped. One row
   per variant: among its coding rows, the one of the most severe consequence (VEP order), ties
   broken by gene id.
4. Stratum: SNVs by the 96 strand-invariant trinucleotide substitutions (ref C/T), indels with
   |len(alt) - len(ref)| <= 10 by signed length; longer indels dropped (as AVI).
5. Split by chromosome (AVI): train 1, 4, 7, 8, 10, 13, 15; val 2, 5, 11, 14, 17, 20, 22, X; test the rest.
6. Balanced resamples: within every stratum both classes downsampled to the minority.
   - a_d{k} (k = 0..9): arm A (all genes), training chromosomes, dataset seed k;
   - perlof_d{k}: arm B (PERLoF's training genes, in_perlof_genes), training chromosomes, dataset seed k;
   - val_balanced: the validation chromosomes, all genes, seed 0 (fixed across runs, so models of
     different resamples are selected on the same set).

Writes --out (parquet) and prints the counts per split, label, arm and consequence class.
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import polars as pl

from perlof.paths import DATA_ROOT
from perlof.release import CODING_COLUMNS, is_coding
from perlof.sumstats_data import annotation_columns

TRAIN = ["1", "4", "7", "8", "10", "13", "15"]
VAL = ["2", "5", "11", "14", "17", "20", "22", "X"]
CHROMS = [str(c) for c in range(1, 23)] + ["X", "Y"]
N_DATASETS = 10
MAX_INDEL = 10

# VEP consequence order, most severe first (only the columns present in the table are used).
SEVERITY = [
    "loftee_hc",
    "consequence_splice_acceptor_variant",
    "consequence_splice_donor_variant",
    "consequence_stop_gained",
    "consequence_frameshift_variant",
    "consequence_stop_lost",
    "consequence_start_lost",
    "consequence_inframe_insertion",
    "consequence_inframe_deletion",
    "consequence_missense_variant",
    "consequence_protein_altering_variant",
    "consequence_splice_donor_5th_base_variant",
    "consequence_splice_region_variant",
    "consequence_splice_donor_region_variant",
    "consequence_splice_polypyrimidine_tract_variant",
    "consequence_incomplete_terminal_codon_variant",
    "consequence_start_retained_variant",
    "consequence_stop_retained_variant",
    "consequence_synonymous_variant",
    "consequence_coding_sequence_variant",
    "consequence_5_prime_utr_variant",
    "consequence_3_prime_utr_variant",
    "consequence_intron_variant",
    "consequence_upstream_gene_variant",
    "consequence_downstream_gene_variant",
]
CLASSES = {  # for the printed counts only
    "pLoF (HC)": "loftee_hc",
    "missense": "consequence_missense_variant",
    "synonymous": "consequence_synonymous_variant",
}
COMP = str.maketrans("ACGT", "TGCA")


def training_genes(table) -> set:
    """The genes of a PERLoF training table's units (`unit` = gene|phenocode)."""
    units = pl.read_parquet(table, columns=["unit"])["unit"].unique()
    return {u.split("|")[0] for u in units}


def read_bed(path):
    bed = pl.read_csv(path, separator="\t", has_header=False, new_columns=["chrom", "start", "end"], columns=[0, 1, 2])
    out = {}
    for (c,), d in bed.sort("chrom", "start").group_by("chrom", maintain_order=True):
        s, e = d["start"].to_numpy(), d["end"].to_numpy()
        ms, me = [s[0]], [e[0]]
        for a, b in zip(s[1:], e[1:]):
            if a <= me[-1]:
                me[-1] = max(me[-1], b)
            else:
                ms.append(a)
                me.append(b)
        out[c] = (np.array(ms), np.array(me))
    return out


def in_bed(pos, intervals):
    """pos 1-based; bed 0-based half-open."""
    if intervals is None:
        return np.zeros(len(pos), bool)
    s, e = intervals
    i = np.searchsorted(s, pos - 1, side="right") - 1
    ok = i >= 0
    ok[ok] = (pos[ok] - 1) < e[i[ok]]
    return ok


def chrom_sequence(fasta, fai, chrom):
    length, offset, line_bases, line_bytes = fai[chrom]
    n_lines = -(-length // line_bases)
    with open(fasta, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(n_lines * line_bytes)
    return raw.replace(b"\n", b"").replace(b"\r", b"")[:length].decode().upper()


def strata(df, seq):
    """Trinucleotide class for SNVs, signed length for indels; None to drop."""
    out, mismatch = [], 0
    for pos, ref, alt in zip(df["pos"], df["ref"], df["alt"]):
        if len(ref) == 1 and len(alt) == 1:
            tri = seq[pos - 2 : pos + 1]
            if len(tri) != 3 or "N" in tri:
                out.append(None)
                continue
            if tri[1] != ref:
                mismatch += 1
                out.append(None)
                continue
            if ref in "GA":
                tri, alt = tri.translate(COMP)[::-1], alt.translate(COMP)
            out.append(f"{tri}>{alt}")
        else:
            d = len(alt) - len(ref)
            out.append(f"indel{d:+d}" if abs(d) <= MAX_INDEL else None)
    return out, mismatch


def balanced(stratum, label, mask, seed):
    """Boolean column: within each stratum of the rows in mask, all of the minority class and an
    equal random draw of the majority. Deterministic for a fixed input order and seed."""
    keep = np.zeros(len(label), bool)
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return keep
    u = np.random.default_rng(seed).random(len(idx))
    d = pl.DataFrame({"i": idx, "s": stratum[idx], "y": label[idx], "u": u})
    n_min = d.group_by("s").agg(
        pl.min_horizontal((pl.col("y") == 1).sum(), (pl.col("y") == 0).sum()).alias("n_min")
    )
    d = d.join(n_min, on="s").with_columns(pl.col("u").rank("ordinal").over("s", "y").alias("r"))
    keep[d.filter(pl.col("r") <= pl.col("n_min"))["i"].to_numpy()] = True
    return keep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--faf-dir", required=True)
    p.add_argument(
        "--annotations",
        default=f"{DATA_ROOT}/external/gnomad_v4.1_annotation/vep_annotations_processed_cadd_fill_na.parquet",
        help="gnomAD v4.1 exome + genome variants annotated by utils/annotation",
    )
    p.add_argument("--out", required=True, help="output parquet")
    p.add_argument("--bed", default=f"{DATA_ROOT}/annotation/exonic_snvs_gencode47/cds_regions.bed")
    p.add_argument("--fasta", default=f"{DATA_ROOT}/external/gencode/release_40/GRCh38.primary_assembly.genome.fa")
    p.add_argument(
        "--perlof-table",
        default=f"{DATA_ROOT}/experiments/perlof/training_table.parquet",
        help="the released PERLoF's training table: its annotation columns are the features written, "
        "the genes of its units PERLoF's training genes",
    )
    p.add_argument("--chroms", nargs="*", default=CHROMS)
    p.add_argument("--all-filters", action="store_true", help="keep non-PASS genome variants")
    p.add_argument("--no-indels", action="store_true")
    args = p.parse_args()

    features = annotation_columns(args.perlof_table)
    perlof_genes = training_genes(args.perlof_table)
    bed = read_bed(args.bed)
    fai = {
        l.split("\t")[0]: tuple(int(x) for x in l.split("\t")[1:5])
        for l in open(args.fasta + ".fai")
    }
    schema = pl.scan_parquet(args.annotations).collect_schema()
    prefix = "chr" if str(pl.scan_parquet(args.annotations).select("chrom").head(1).collect().item()).startswith("chr") else ""
    severity = [c for c in SEVERITY if c in schema]
    missing = [c for c in features if c not in schema]
    if missing:
        print("features missing in the annotations, filled with 0:", missing)
    coding_cols = [c for c in CODING_COLUMNS if c in schema]
    print("coding columns missing in the annotations (not used to define coding rows):", [c for c in CODING_COLUMNS if c not in schema])
    keep_cols = ["id", "region"] + sorted(set(features + severity + coding_cols) - set(missing))

    parts = []
    for ch in args.chroms:
        files = sorted(glob.glob(f"{args.faf_dir}/chr{ch}_*.tsv.gz"))
        if not files:
            print(f"chr{ch}: no FAF files, skipped")
            continue
        faf = pl.concat(
            [
                pl.read_csv(
                    f,
                    separator="\t",
                    schema_overrides={"chrom": pl.String, "ref": pl.String, "alt": pl.String, "filter": pl.String, "fafmax_faf95_max": pl.Float64, "AF": pl.Float64, "AC": pl.Int64},
                    columns=["chrom", "pos", "ref", "alt", "filter", "AC", "AF", "fafmax_faf95_max"],
                )
                for f in files
            ]
        ).unique(["pos", "ref", "alt"])
        n_fetched = faf.height
        faf = faf.filter(pl.col("AC") > 0)
        if not args.all_filters:
            faf = faf.filter(pl.col("filter") == "PASS")
        faf = faf.filter(in_bed(faf["pos"].to_numpy(), bed.get(f"chr{ch}")))
        if args.no_indels:
            faf = faf.filter((pl.col("ref").str.len_chars() == 1) & (pl.col("alt").str.len_chars() == 1))
        fv = pl.col("fafmax_faf95_max")
        faf = faf.with_columns(
            pl.when(fv.is_null() | (fv < 0.001)).then(1).when(fv < 0.999).then(0).otherwise(None).cast(pl.Int8).alias("label")
        ).filter(pl.col("label").is_not_null())
        faf = faf.with_columns((f"{prefix}{ch}:" + pl.col("pos").cast(pl.String) + ":" + pl.col("ref") + ":" + pl.col("alt")).alias("id"))

        ann = (
            pl.scan_parquet(args.annotations)
            .filter(pl.col("chrom") == f"{prefix}{ch}")
            .select(keep_cols)
            .join(faf.lazy().select("id"), on="id", how="semi")
            .filter(is_coding(keep_cols))
            .collect()
        )
        # among the coding rows: most severe consequence first, then gene id
        rank = pl.lit(len(severity))
        for i, c in reversed(list(enumerate(severity))):
            rank = pl.when(pl.col(c).cast(pl.Int8) == 1).then(i).otherwise(rank)
        ann = ann.with_columns(rank.alias("_sev")).sort("id", "_sev", "region").unique("id", keep="first").drop("_sev")
        d = faf.join(ann, on="id", how="inner").with_columns(
            [pl.lit(0, pl.Int8).alias(c) for c in missing]
        ).sort("pos", "ref", "alt")

        seq = chrom_sequence(args.fasta, fai, f"chr{ch}")
        st, mismatch = strata(d, seq)
        d = d.with_columns(pl.Series("stratum", st, pl.String)).filter(pl.col("stratum").is_not_null())
        print(
            f"chr{ch}: fetched {n_fetched:,}; labelled in cds_regions.bed {faf.height:,}; with a coding row {ann.height:,}; "
            f"kept {d.height:,}; ref mismatches {mismatch}",
            flush=True,
        )
        parts.append(d)

    d = pl.concat(parts, how="vertical_relaxed")
    d = d.with_columns(
        pl.col("chrom").str.replace("^chr", ""),
    ).with_columns(
        pl.when(pl.col("chrom").is_in(TRAIN)).then(pl.lit("train")).when(pl.col("chrom").is_in(VAL)).then(pl.lit("val")).otherwise(pl.lit("test")).alias("split"),
        pl.col("region").is_in(list(perlof_genes)).alias("in_perlof_genes"),
    )
    # a fixed row order makes the resamples reproducible
    d = d.with_columns(pl.col("chrom").replace_strict({c: i for i, c in enumerate(CHROMS)}, default=99).alias("_c")).sort("_c", "pos", "ref", "alt").drop("_c")

    stratum, label = d["stratum"].to_numpy(), d["label"].to_numpy()
    train, val, genes = (d["split"] == "train").to_numpy(), (d["split"] == "val").to_numpy(), d["in_perlof_genes"].to_numpy()
    cols = [pl.Series("val_balanced", balanced(stratum, label, val, 0))]
    for k in range(N_DATASETS):
        cols.append(pl.Series(f"a_d{k}", balanced(stratum, label, train, k)))
        cols.append(pl.Series(f"perlof_d{k}", balanced(stratum, label, train & genes, k)))
    d = d.with_columns(cols)

    front = ["id", "chrom", "pos", "ref", "alt", "region", "label", "fafmax_faf95_max", "AF", "AC", "filter", "split", "stratum", "in_perlof_genes", "val_balanced"]
    front += [f"{a}_d{k}" for a in ("a", "perlof") for k in range(N_DATASETS)]
    d = d.select(front + features)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    d.write_parquet(args.out)

    cls = pl.when(pl.col("loftee_hc") == 1).then(pl.lit("pLoF (HC)"))
    for name, c in list(CLASSES.items())[1:]:
        cls = cls.when(pl.col(c) == 1).then(pl.lit(name))
    cls = cls.otherwise(pl.lit("other")).alias("class")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        print("all labelled coding variants, by split and label:")
        print(d.group_by("split", "label").len().sort("split", "label"))
        print("training sets (dataset 0) and the validation set, by label and class:")
        rows = []
        for name, col in [("A train (a_d0)", "a_d0"), ("B train (perlof_d0)", "perlof_d0"), ("val (val_balanced)", "val_balanced")]:
            rows.append(d.filter(pl.col(col)).with_columns(cls).group_by("class", "label").len().with_columns(pl.lit(name).alias("set")))
        print(pl.concat(rows).pivot(on="label", index=["set", "class"], values="len").sort("set", "class"))
        print("rows per resample:", {f"{a}_d{k}": int(d[f"{a}_d{k}"].sum()) for a in ("a", "perlof") for k in range(N_DATASETS)})
    print("wrote", args.out)


if __name__ == "__main__":
    main()
