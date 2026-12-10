#!/usr/bin/env python3
"""Write the portable bundle of a PERLoF ensemble (see perlof.release), which `perlof-predict`
scores new variants with, without the training data or the experiment dirs.

    python scripts/export_release.py --ensemble EXP_DIR/config.yaml --output perlof_model

`--ensemble` is an ensemble config (`ensemble_of`: the members' crossfit experiment dirs, as
scripts/sumstats_ensemble.sh writes it), or give the members with `--members`. The training table
(for the annotation pipeline's fill values) is the first member's `training_table`, or
`--training-table`.
"""

import argparse
import logging
import sys


from perlof.paths import load_yaml
from perlof.release import export


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--ensemble", help="an ensemble config.yaml (ensemble_of: [member dirs])")
    src.add_argument("--members", nargs="+", help="the members' experiment dirs")
    p.add_argument("--name", default="crossfit", help="the crossfit subdirectory of each member")
    p.add_argument("--output", required=True, help="the bundle directory to write (must not exist)")
    p.add_argument("--training-table", help="default: training_table of the first member's config.yaml")
    p.add_argument("--label", default="PERLoF p29_permask_balanced_hcz3", help="the model's name in the manifest")
    args = p.parse_args()
    logging.basicConfig(format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s", stream=sys.stderr, level=logging.INFO)
    members = args.members or load_yaml(args.ensemble)["ensemble_of"]
    table = args.training_table or load_yaml(f"{members[0]}/config.yaml").get("training_table")
    if table is None:
        p.error(f"{members[0]}/config.yaml names no training_table: give --training-table")
    export(members, args.output, table, name=args.name, label=args.label)


if __name__ == "__main__":
    main()
