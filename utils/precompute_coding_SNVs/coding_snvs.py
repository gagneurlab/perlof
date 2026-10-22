"""The coding rows of the annotated exonic SNVs, the only ones PERLoF scores are precomputed for.

PERLoF is trained on coding variants and reads every variant as one, so its scores of UTR,
intronic (beyond the essential splice sites) or non-coding-transcript variants mean nothing. A row
(variant x gene) is coding if it has a coding consequence on the annotated transcript or a LOFTEE
call (`perlof.release.CODING_COLUMNS`): 103,752,807 of the 554,273,855 rows of
`exonic_snvs_gencode47`.

    # the coding annotation rows, to score with score_perlof.py
    python utils/precompute_exonic_scores/coding_snvs.py --annotations ANNOTATION.parquet \\
        --output CODING_ANNOTATION.parquet
    # or the coding rows of a scores table of all rows (id, region, ...)
    python utils/precompute_exonic_scores/coding_snvs.py --annotations ANNOTATION.parquet \\
        --scores SCORES.parquet --output CODING_SCORES.parquet

Rows keep the input's order.
"""

import argparse
from pathlib import Path

import polars as pl

from perlof.release import CODING_COLUMNS, is_coding

KEY = ["id", "region"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations", type=Path, required=True, help="the processed annotation parquet (utils/annotation)")
    p.add_argument("--scores", type=Path, help="a scores parquet of all rows: write its coding rows instead")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--row-group-size", type=int, default=250_000)
    args = p.parse_args()

    annotations = pl.scan_parquet(args.annotations)
    coding = is_coding(annotations.collect_schema().names())
    tmp = args.output.with_name(f".{args.output.name}.tmp")
    if args.scores is None:
        annotations.filter(coding).sink_parquet(tmp, row_group_size=args.row_group_size)
    else:
        columns = [c for c in CODING_COLUMNS if c in annotations.collect_schema().names()]
        keys = annotations.select(*KEY, *columns).filter(coding).select(KEY)
        # nulls_equal: variants outside any gene have region = null
        pl.scan_parquet(args.scores).join(keys, on=KEY, how="semi", nulls_equal=True, maintain_order="left").sink_parquet(
            tmp, row_group_size=args.row_group_size
        )
    tmp.replace(args.output)
    n_in = pl.scan_parquet(args.scores or args.annotations).select(pl.len()).collect().item()
    n_out = pl.scan_parquet(args.output).select(pl.len()).collect().item()
    print(f"Wrote {args.output}: {n_out:,} coding rows of {n_in:,}")


if __name__ == "__main__":
    main()
