"""Median of the precomputed AlphaGenome AVI / splicing and GPN-Star scores.

Used as fixed fill values in config/default.yaml (annotation_specs),
like the genome-wide median used for gpn_score. Prints a YAML block to paste.

The files hold billions of rows, more than one polars frame can index
(polars' default row index is 32-bit, ~4.3e9 rows), so the whole column is never
loaded. Instead values are rounded to --decimals and counted per value, one
chunk at a time (a GPN-Star parquet file / an AVI chromosome), and the median is
read off the summed counts. The result is exact at that resolution.

The inputs are those of the annotation workflow's configs (input_files.gpn_star_dir,
alphagenome_avi_file, alphagenome_splicing_file; tabix_bin): config/default.yaml, then each
--config in turn, as `snakemake --configfile` merges them. Without --config, the config that
PERLOF_ANNOTATION_CONFIG names (if set), as the Snakefile does.

    python compute_fill_medians.py --config my_inputs.yaml
    python compute_fill_medians.py --skip-avi --skip-splicing   # GPN-Star only, PERLOF_ANNOTATION_CONFIG
"""

import argparse
import glob
import os
import subprocess
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import polars as pl

# tabix-indexed chr-prefixed TSVs: output column -> (file, score column hint).
# The score column is the first header column containing the hint, or else the
# last column after #CHROM POS REF ALT (as _tabix_fetch_scores picks it).
# (set from the configs in main)
TABIX_SCORES = {"alphagenome_avi": (None, "raw_score"), "alphagenome_splicing": (None, "splicing")}
GPN_STAR_DIR = None
GPN_STAR_MODELS = [
    "gpn-star-hg38-v100-200m",
    "gpn-star-hg38-p243-200m",
    "gpn-star-hg38-m447-200m",
]
TABIX = "tabix"
HERE = Path(__file__).resolve().parent


def _merge(base, over):
    """`over` merged into `base` key by key (nested dicts merge), as snakemake's --configfile."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_configs(paths):
    """config/default.yaml merged with each of `paths`, ${PERLOF_DATA} put in."""
    import yaml

    config = {}
    for path in [HERE / "config" / "default.yaml", *paths]:
        config = _merge(config, yaml.safe_load(open(path)) or {})
    root = os.environ.get("PERLOF_DATA") or str(HERE.parents[1] / "data")
    expand = lambda v: (v.replace("${PERLOF_DATA}", root) if isinstance(v, str)
                        else {k: expand(x) for k, x in v.items()} if isinstance(v, dict) else v)
    return expand(config)


def _sum_counts(parts):
    """Merge (value, n) count tables."""
    return (
        pl.concat(parts)
        .group_by("value")
        .agg(pl.col("n").sum())
        .sort("value")
    )


def _median(counts):
    """Median of the distribution given as sorted (value, n) counts."""
    total = counts["n"].sum()
    cum = counts["n"].cum_sum()
    # lower median: first value whose cumulative count reaches half the total
    idx = (cum >= (total + 1) // 2).arg_true()[0]
    return counts["value"][idx], total


def gpn_star_medians(model, decimals):
    """Median of llr_calibrated and abs_llr_calibrated over all files of a model."""
    files = sorted(glob.glob(f"{GPN_STAR_DIR}/{model}/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files in {GPN_STAR_DIR}/{model}")
    cols = {"llr_calibrated": model, "abs_llr_calibrated": f"abs_{model}"}
    parts = {c: [] for c in cols}
    for i, f in enumerate(files, 1):
        for c in cols:
            parts[c].append(
                pl.scan_parquet(f)
                .select(pl.col(c).cast(pl.Float64).round(decimals).alias("value"))
                .drop_nulls()
                .group_by("value")
                .agg(pl.len().cast(pl.Int64).alias("n"))
                .collect(engine="streaming")
            )
        print(f"  {model}: {i}/{len(files)} files", flush=True)
    return {out: _median(_sum_counts(parts[c])) for c, out in cols.items()}


def _tabix_chrom_counts(path, chrom, col_idx, decimals):
    """Value counts of one chromosome: tabix streams it, awk counts."""
    awk = (
        f'$%d != "" && $%d != "NA" && $%d != "." '
        f'{{h[sprintf("%%.%df", $%d)]++}} '
        f'END{{for (k in h) print k "\\t" h[k]}}'
    ) % (col_idx, col_idx, col_idx, decimals, col_idx)
    tabix = subprocess.Popen([TABIX, path, chrom], stdout=subprocess.PIPE)
    out = subprocess.run(
        ["awk", "-F", "\t", awk], stdin=tabix.stdout, capture_output=True, check=True
    ).stdout
    tabix.stdout.close()
    if tabix.wait() != 0:
        raise RuntimeError(f"tabix failed for {chrom}")
    if not out:
        return None
    return pl.read_csv(
        out, separator="\t", has_header=False, new_columns=["value", "n"],
        schema_overrides={"value": pl.Float64, "n": pl.Int64},
    )


def tabix_median(name, path, score_col_hint, decimals, threads):
    """Median of one score column of a tabix-indexed TSV, per chromosome."""
    header = subprocess.run(
        [TABIX, "-H", path], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    if not header:
        raise ValueError(f"{name}: {path} has no '#' header line")
    columns = header[-1].lstrip("#").split("\t")
    lower = [c.lower() for c in columns]
    keys = {"chrom", "chr", "chromosome", "pos", "ref", "alt"}
    matching = [i for i, c in enumerate(lower) if score_col_hint in c]
    non_key = [i for i, c in enumerate(lower) if c not in keys]
    if matching:
        col_idx = matching[0] + 1  # awk fields are 1-based
    elif non_key:
        col_idx = non_key[-1] + 1
    else:
        raise KeyError(f"{name}: no score column in header {columns}")
    chroms = subprocess.run(
        [TABIX, "-l", path], capture_output=True, text=True, check=True
    ).stdout.split()
    print(f"  {name}: column {columns[col_idx - 1]!r} (field {col_idx}) of "
          f"{columns}, {len(chroms)} chromosomes", flush=True)

    parts = []
    with ThreadPoolExecutor(max_workers=threads) as ex:
        futs = {
            ex.submit(_tabix_chrom_counts, path, c, col_idx, decimals): c
            for c in chroms
        }
        for fut in as_completed(futs):
            counts = fut.result()
            if counts is not None:
                parts.append(counts)
            print(f"  {name}: {futs[fut]} done", flush=True)
    # "-0.0000" and "0.0000" are separate awk keys; merging on the float joins them
    return _median(_sum_counts(parts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--decimals", type=int, default=4,
                        help="resolution of the median (values are rounded to this)")
    parser.add_argument("--threads", type=int, default=8,
                        help="chromosomes streamed in parallel for AVI")
    parser.add_argument("--skip-avi", action="store_true")
    parser.add_argument("--skip-splicing", action="store_true")
    parser.add_argument("--skip-gpn-star", action="store_true")
    parser.add_argument("--config", nargs="*", default=[],
                        help="annotation configs merged over config/default.yaml (default: "
                             "$PERLOF_ANNOTATION_CONFIG, if set)")
    args = parser.parse_args()

    global GPN_STAR_DIR, TABIX
    configs = args.config or [p for p in [os.environ.get("PERLOF_ANNOTATION_CONFIG")] if p]
    config = load_configs(configs)
    files = config["input_files"]
    GPN_STAR_DIR = files["gpn_star_dir"]
    TABIX_SCORES["alphagenome_avi"] = (files["alphagenome_avi_file"], TABIX_SCORES["alphagenome_avi"][1])
    TABIX_SCORES["alphagenome_splicing"] = (files["alphagenome_splicing_file"], TABIX_SCORES["alphagenome_splicing"][1])
    TABIX = config.get("tabix_bin") or "tabix"

    medians = {}
    if not args.skip_gpn_star:
        for model in GPN_STAR_MODELS:
            t0 = time.time()
            for col, (value, n) in gpn_star_medians(model, args.decimals).items():
                medians[col] = value
                print(f"{col}: median={value} over {n:,} values "
                      f"({time.time() - t0:.0f}s)", flush=True)

    skip = {"alphagenome_avi": args.skip_avi, "alphagenome_splicing": args.skip_splicing}
    for name, (path, hint) in TABIX_SCORES.items():
        if skip[name]:
            continue
        t0 = time.time()
        value, n = tabix_median(name, path, hint, args.decimals, args.threads)
        medians[name] = value
        print(f"{name}: median={value} over {n:,} values "
              f"({time.time() - t0:.0f}s)", flush=True)

    print(f"\n# --- paste into annotation_specs (median over the precomputed "
          f"file, {args.decimals} decimals) ---")
    for col, value in medians.items():
        print(f"  {col}:\n    - {value:.{args.decimals}g}")


if __name__ == "__main__":
    main()
