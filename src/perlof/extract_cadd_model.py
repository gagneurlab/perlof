"""Extract CADD v1.7's logistic regression and feature scaler into a TSV.

Writes ``src/deeprvat2_sumstats/resources/cadd_v1.7_GRCh38_model.tsv``: one row per
model column, keyed by the column names of `deeprvat2_sumstats.cadd_features`, with
CADD's coefficient and the SD its StandardScaler divides by, plus an intercept row.

Needs a clone of https://github.com/kircherlab/CADD-scripts, which ships the model
(``data/models/GRCh38/CADDv1.7-GRCh38.mod``) and defines its column order: the
columns ``trackTransformation.py -b`` writes for ``config/impute_GRCh38_v1.7.cfg``.

    python extract_cadd_model.py /path/to/CADD-scripts

The ``.mod`` is a Python 2 joblib pickle of ``(LogisticRegression, StandardScaler)``
that refers to pre-0.22 sklearn module paths, hence the aliasing below.
"""

import argparse
import configparser
import io
import sys
import types
import zlib
from pathlib import Path

import joblib.numpy_pickle as jnp
import numpy as np
import polars as pl
import sklearn.linear_model._logistic
import sklearn.preprocessing._data

from deeprvat2_sumstats import cadd_features as cf

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "src" / "deeprvat2_sumstats" / "resources" / "cadd_v1.7_GRCh38_model.tsv"


def load_mod(path):
    ext = types.ModuleType("sklearn.externals.joblib")
    ext.numpy_pickle = jnp
    sys.modules.update(
        {
            "sklearn.externals.joblib": ext,
            "sklearn.externals.joblib.numpy_pickle": jnp,
            "sklearn.linear_model.logistic": sklearn.linear_model._logistic,
            "sklearn.preprocessing.data": sklearn.preprocessing._data,
        }
    )
    raw = zlib.decompress(Path(path).read_bytes())
    unpickler = jnp.NumpyUnpickler(str(path), io.BytesIO(raw), ensure_native_byte_order=True)
    unpickler.encoding = "latin1"  # py2 str -> bytes
    return unpickler.load()


def cadd_column_order(cadd_scripts):
    """Column names in model order, as lib/columnInfo.get_columns(cat2bool=True)."""
    sys.path.insert(0, str(cadd_scripts / "src" / "scripts" / "lib"))
    from tracks import trackData  # noqa: E402

    conf = configparser.ConfigParser()
    conf.read(cadd_scripts / "config" / "impute_GRCh38_v1.7.cfg")
    names, indicators = [], []
    for track, status in conf.items("Tracks"):
        if status.lower() not in ("true", "t", "y", "yes"):
            continue
        t = trackData[track]
        if "colname" in t:
            trackData[t["colname"]] = t
            track = t["colname"]
        if t["type"] == "combined":
            base = trackData[t["base"]]["categories"]
            children = [c for c in t["child"] if c in names]
            names += [(b, c) for c in children for b in base]
        elif t["type"] is list:
            names += [(track, c) for c in t["categories"]]
        else:
            names.append(track)
        if "indicator" in t:
            indicators.append(f"{track}.ind")
    return names + indicators


def to_ours(name):
    if isinstance(name, tuple):
        a, b = name
        if a in cf.CATEGORICAL:
            return cf._onehot_name(a, b)
        return cf._clean(f"{cf.PREFIX}{a}_x_{b}")
    if name.endswith(".ind"):
        return f"{cf.PREFIX}{name[:-4]}_is_na"
    return f"{cf.PREFIX}{name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cadd_scripts", type=Path)
    args = parser.parse_args()

    model, scaler = load_mod(args.cadd_scripts / "data/models/GRCh38/CADDv1.7-GRCh38.mod")
    assert scaler.with_mean is False and scaler.with_std is True and scaler.copy is False
    order = cadd_column_order(args.cadd_scripts)
    ours = [to_ours(n) for n in order]
    assert len(ours) == model.coef_.shape[1] == len(scaler.scale_)
    assert set(ours) == set(cf.cadd_feature_columns(True, include_missing_flag=False))

    table = pl.DataFrame(
        {
            "feature": ours + ["(intercept)"],
            "cadd_column": [str(n) for n in order] + ["(intercept)"],
            "coef": np.append(model.coef_.ravel(), model.intercept_[0]),
            # StandardScaler(with_mean=False): x / scale_, no centering
            "scale": np.append(scaler.scale_, np.nan),
        }
    )
    notice = (args.cadd_scripts / "data/models/GRCh38/LICENSE").read_text()
    header = "".join(f"# {line}\n".replace("# \n", "#\n") for line in notice.splitlines())
    header += (
        "#\n# CADD v1.7 GRCh38 logistic regression (coef, intercept) and StandardScaler\n"
        "# (with_mean=False: features are divided by `scale`), extracted from\n"
        "# CADD-scripts data/models/GRCh38/CADDv1.7-GRCh38.mod by\n"
        "# utils/annotation/cadd/extract_cadd_model.py\n"
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    table.write_csv(buf, separator="\t", float_precision=None)
    OUT.write_text(header + buf.getvalue())
    print(f"wrote {OUT}: {len(ours)} coefficients + intercept")


if __name__ == "__main__":
    main()
