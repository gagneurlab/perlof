"""Where the data live: the data root, `PERLOF_DATA`.

Every input and output that is not in the repository (training tables, annotations, experiments,
benchmark tables, third-party inputs under `external/`) is a path below one directory, the data
root: the environment variable `PERLOF_DATA`, else `data/` in the repository.

Configs write such paths as `${PERLOF_DATA}/...`; `load_yaml` (or `expand` on a loaded config)
puts the data root in. Shell scripts use `$PERLOF_DATA` and notebooks `DATA_ROOT`.
"""

import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
VARIABLE = "PERLOF_DATA"
_MARKERS = ("${" + VARIABLE + "}", "$" + VARIABLE)


def data_root() -> Path:
    """`PERLOF_DATA`, else `data/` in the repository."""
    return Path(os.environ.get(VARIABLE) or REPO / "data")


DATA_ROOT = data_root()


def expand(value):
    """`value` (a config: dicts, lists, strings) with `${PERLOF_DATA}` / `$PERLOF_DATA` in every
    string replaced by the data root."""
    if isinstance(value, str):
        root = str(data_root())
        for marker in _MARKERS:
            value = value.replace(marker, root)
        return value
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    return value


def load_yaml(path):
    """A YAML file with the data root put in (`expand`)."""
    with open(path) as f:
        return expand(yaml.safe_load(f))
