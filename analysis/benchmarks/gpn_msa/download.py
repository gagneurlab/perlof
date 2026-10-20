"""Download the inputs of the GPN-MSA Fig. 2 benchmarks into `data_dir`.

* each Hugging Face dataset in `downloads.hf_datasets`, whole, into <data_dir>/<name>/
  (test.parquet, plus predictions/*.parquet where the repo has them);
* DepMap CRISPRGeneDependency.csv and the gnomAD v2.1.1 constraint table.

Files that are already there are skipped. Standard library only.

    python download.py [--config ../../../configs/gpn_msa_benchmarks.yaml]
"""

import argparse
import json
import logging
import shutil
import urllib.request
from pathlib import Path

import yaml

logging.basicConfig(
    format="[%(asctime)s] %(levelname)s: %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)

HF = "https://huggingface.co"


def fetch(url, dest):
    dest = Path(dest)
    if dest.exists():
        logger.info("have %s", dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    logger.info("%s -> %s", url, dest)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 24)
    tmp.rename(dest)


def hf_files(repo):
    with urllib.request.urlopen(f"{HF}/api/datasets/{repo}") as r:
        siblings = json.load(r)["siblings"]
    return [s["rfilename"] for s in siblings if not s["rfilename"].startswith(".")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parents[3] / "configs" / "gpn_msa_benchmarks.yaml",
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    data_dir = Path(config["data_dir"])
    downloads = dict(config["downloads"])

    for repo in downloads.pop("hf_datasets"):
        for f in hf_files(repo):
            fetch(
                f"{HF}/datasets/{repo}/resolve/main/{f}",
                data_dir / repo.split("/")[1] / f,
            )
    for name, url in downloads.items():
        fetch(url, data_dir / name)


if __name__ == "__main__":
    main()
