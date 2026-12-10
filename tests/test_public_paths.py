"""The tracked files name no paths of our machines: data paths go through the data root
(PERLOF_DATA, `perlof.paths`), so the repository can be published as it is."""

import json
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# paths and host names of our machines
PATTERN = re.compile(
    r"/s/(project|raw|genomes|databases|public_webshare)\b"
    r"|/opt/modules\b"
    r"|/Users/[A-Za-z]"
    r"|/home/[a-z]+/"
    r"|~/git/"
    r"|\bouga\d"
)
# our local config (removed before publication), generated metadata
EXEMPT = {"utils/annotation/config/local.yaml", "tests/test_public_paths.py"}
EXEMPT_PREFIXES = ("analysis/data/",)
TEXT_SUFFIXES = {".py", ".sh", ".sbatch", ".yaml", ".yml", ".md", ".toml", ".cfg", ".txt", ".smk", ".ipynb", ""}


def _tracked_files():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    for name in out.splitlines():
        if name in EXEMPT or name.startswith(EXEMPT_PREFIXES):
            continue
        path = REPO / name
        if path.suffix in TEXT_SUFFIXES and path.is_file():
            yield name, path


def _text(path):
    """The file's text; of a notebook its cells' source only (outputs are rewritten by every run)."""
    if path.suffix == ".ipynb":
        cells = json.loads(path.read_text())["cells"]
        return "\n".join("".join(c["source"]) for c in cells)
    return path.read_text()


def test_no_local_paths():
    hits = []
    for name, path in _tracked_files():
        try:
            text = _text(path)
        except UnicodeDecodeError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if PATTERN.search(line):
                hits.append(f"{name}:{i}: {line.strip()[:120]}")
    assert not hits, "local paths in tracked files (use $PERLOF_DATA):\n" + "\n".join(hits)
