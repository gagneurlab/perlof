"""Fast PERLoF / PERLoF+ ensemble scoring of a large annotation parquet.

This does the same as `scripts/sumstats_crossfit.py --apply` with an ensemble
experiment dir, but:

* the routing (which of fold0..fold4 / full scores a row) is computed once for the
  ensemble, not once per member: the folds are the data's, so all members agree;
* the annotation file is read once, in row batches, and every batch is scored by all
  members' models on the GPU (all members x 6 models are loaded once);
* the standardization (median / IQR from each checkpoint's hparams, as in
  `smart_standardize`) runs on the GPU as (x - shift) * mult;
* the next batch is read by a background thread while the GPU scores the current one;
* `--workers K` splits the rows into K contiguous row-group ranges, scored by K
  processes that share the GPU.

The input should hold coding rows only (coding_snvs.py): PERLoF's scores of other variants mean
nothing.

Output: id, region, score (Float32 mean of the members), model, is_training_row,
in_training_gene, id_in_training_data, in the input's row order, the columns of
`apply_ensemble`'s output.

    python utils/precompute_exonic_scores/score_perlof.py \\
        --exp-dir ${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/perlof_final \\
        --input CODING_ANNOTATION.parquet --output SCORES.parquet --workers 4
"""

import argparse
import logging
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
import torch.multiprocessing as mp

REPO_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_DIR / "scripts"))

import sumstats_crossfit as sc  # noqa: E402
import perlof.models as deeprvat_models  # noqa: E402

logger = logging.getLogger("score_perlof")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s")

KEY_COLS = ["id", "region"]
FLAG_COLS = ["is_training_row", "in_training_gene", "id_in_training_data"]


def ensemble_members(config):
    return [Path(m) for m in config.get("ensemble_of", [])]


def load_scorer(ckpt, anno_cols, device):
    """One checkpoint as (model, shift, mult): the model scores (x - shift) * mult of the
    raw annotation matrix x [V, len(anno_cols)], which is `smart_standardize`."""
    hp = dict(torch.load(ckpt, map_location="cpu", weights_only=False).get("hyper_parameters", {}))
    if list(hp["annotations"]) != list(anno_cols):
        raise ValueError(f"{ckpt}: annotations differ from the other members'")
    shift = np.zeros(len(anno_cols), dtype=np.float64)
    mult = np.ones(len(anno_cols), dtype=np.float64)
    std = hp.get("annotation_standardize_dict")
    if std is None:
        logger.warning("%s: no standardization factors, scoring raw annotations", ckpt)
    else:
        if "delta_score" in std:
            std["spliceai_delta_score"] = std["delta_score"]
        for col, stats in std.items():
            if col not in anno_cols:
                continue
            i = anno_cols.index(col)
            if i != stats["col"]:
                raise ValueError(f"{ckpt}: standardization index mismatch for {col}")
            shift[i] = stats["median"]
            if stats["iqr"] > 1e-6:
                mult[i] = 1.0 / stats["iqr"]
    model = deeprvat_models.load_model(ckpt).to(device)
    as_t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    return model, as_t(shift), as_t(mult)


def load_scorers(members, name, n_folds, anno_cols, device):
    """[member][model index] -> (model, shift, mult); model index k < n_folds is fold k,
    n_folds is full."""
    return [
        [load_scorer(m / name / mn / "best_model.ckpt", anno_cols, device) for mn in sc.model_names(n_folds)]
        for m in members
    ]


def compute_routing(config, name, input_path, n_folds):
    """`sc.route` of every (id, region) of the input, in the input's row order: a frame
    with model (String), the flags, and code (Int8, index into sc.model_names)."""
    t0 = time.time()
    rows = sc.ensemble_rows([m / name for m in ensemble_members(config)])
    if int(rows["fold"].max()) + 1 != n_folds:
        raise ValueError(f"the members have {int(rows['fold'].max()) + 1} folds, not {n_folds}")
    keys = pl.scan_parquet(input_path).select(KEY_COLS).with_row_index("_row").collect()
    routed = sc.route(keys, rows).sort("_row")
    assert routed.height == keys.height
    names = sc.model_names(n_folds)
    routed = routed.with_columns(
        code=pl.col("model").replace_strict(names, list(range(len(names))), return_dtype=pl.Int8)
    ).drop("_row")
    logger.info(
        "Routing %d rows in %.1fs: %s",
        routed.height,
        time.time() - t0,
        dict(routed.group_by("model").len().sort("model").iter_rows()),
    )
    return routed


def prepare_columns(input_path, anno_cols):
    """Which annotation columns are absent (consequence one-hots only, filled with 0) and
    which have nulls (filled with 0), as `apply_models` does."""
    lf = pl.scan_parquet(input_path)
    present = set(lf.collect_schema().names())
    absent = [c for c in anno_cols if c not in present]
    bad = [c for c in absent if not c.startswith("consequence_")]
    if bad:
        raise ValueError(f"annotations missing from {input_path}: {bad}")
    return absent


def iter_batches(input_path, anno_cols, absent, row_groups, batch_size):
    """Raw annotation matrices (float32 numpy, columns in anno_cols order, nulls -> 0) of
    `row_groups` of the input, about batch_size rows each."""
    pf = pq.ParquetFile(input_path)
    read_cols = [c for c in anno_cols if c not in absent]
    for rb in pf.iter_batches(batch_size=batch_size, row_groups=row_groups, columns=read_cols):
        frame = pl.from_arrow(rb).with_columns(
            pl.lit(0, dtype=pl.Float32).alias(c) for c in absent
        )
        yield frame.select(pl.col(anno_cols).cast(pl.Float32).fill_null(0)).to_numpy()


def prefetch(gen, depth=2):
    """Run a generator in a background thread, `depth` items ahead."""
    q = queue.Queue(maxsize=depth)
    done = object()

    def work():
        try:
            for item in gen:
                q.put(item)
        except BaseException as e:  # re-raised in the consumer
            q.put(e)
        q.put(done)

    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is done:
            return
        if isinstance(item, BaseException):
            raise item
        yield item


@torch.inference_mode()
def score_batch(scorers, x, code, n_full):
    """Mean over members of each row's routed model's score; x [V, d] raw, code [V]."""
    total = torch.zeros(x.shape[0], dtype=torch.float32, device=x.device)
    fold_rows = [(k, (code == k).nonzero().squeeze(1)) for k in range(n_full)]
    fold_rows = [(k, idx) for k, idx in fold_rows if idx.numel()]
    for member in scorers:
        model, shift, mult = member[n_full]
        s = deeprvat_models.score_variants(model, (x - shift) * mult).float()
        for k, idx in fold_rows:
            model, shift, mult = member[k]
            s[idx] = deeprvat_models.score_variants(model, (x[idx] - shift) * mult).float()
        total += s
    return total / len(scorers)


def score_range(config, exp_dir, name, n_folds, input_path, row_groups, codes, batch_size, device):
    """Ensemble scores (float32 numpy) of the rows of `row_groups`, whose routing codes are
    `codes`; returns (scores, timing dict)."""
    t0 = time.time()
    anno_cols = sc.model_annotations(ensemble_members(config)[0] / name)
    absent = prepare_columns(input_path, anno_cols)
    scorers = load_scorers(ensemble_members(config), name, n_folds, anno_cols, device)
    t_load = time.time() - t0
    out, start, t_gpu = [], 0, 0.0
    codes_t = torch.from_numpy(np.ascontiguousarray(codes).copy())
    for xb in prefetch(iter_batches(input_path, anno_cols, absent, row_groups, batch_size)):
        t1 = time.time()
        n = xb.shape[0]
        x = torch.from_numpy(xb).to(device, non_blocking=True)
        c = codes_t[start : start + n].to(device, non_blocking=True)
        out.append(score_batch(scorers, x, c, n_folds).cpu().numpy())
        t_gpu += time.time() - t1
        start += n
    assert start == len(codes), f"read {start} rows, expected {len(codes)}"
    scores = np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
    return scores, {"load_models": t_load, "score_loop": time.time() - t0 - t_load, "gpu": t_gpu}


def _worker(rank, args, config, row_groups, result_dir):
    logger.info("worker %d started", rank)
    torch.set_num_threads(threads_per_worker(args))
    codes = np.load(result_dir / f"codes_{rank}.npy")
    scores, timing = score_range(
        config, args.exp_dir, args.name, args.n_folds, args.input, row_groups, codes, args.batch_size, args.device
    )
    np.save(result_dir / f"scores_{rank}.npy", scores)
    logger.info("worker %d: %d rows, %s", rank, len(scores), {k: round(v, 1) for k, v in timing.items()})


def threads_per_worker(args):
    return max(1, args.threads // args.workers)


def split_row_groups(input_path, workers):
    """Contiguous row-group ranges of about equal row counts, with their first row."""
    md = pq.ParquetFile(input_path).metadata
    sizes = np.array([md.row_group(i).num_rows for i in range(md.num_row_groups)])
    bounds = np.searchsorted(np.cumsum(sizes), np.linspace(0, sizes.sum(), workers + 1)[1:-1])
    groups = [g.tolist() for g in np.split(np.arange(len(sizes)), bounds + 1) if len(g)]
    firsts = [int(sizes[: g[0]].sum()) for g in groups]
    return groups, firsts, sizes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp-dir", type=Path, required=True, help="ensemble experiment dir (config.yaml with ensemble_of)")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--name", default="crossfit")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--workers", type=int, default=1, help="processes sharing the device")
    p.add_argument(
        "--batch-size", type=int, default=None,
        help="rows per batch (default: 65,536 on CPU, where small batches stay in cache; 1,000,000 on GPU)",
    )
    p.add_argument("--threads", type=int, default=torch.get_num_threads(), help="CPU threads over all workers")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.batch_size is None:
        args.batch_size = 65_536 if args.device == "cpu" else 1_000_000

    t0 = time.time()
    config = sc.load_config(args.exp_dir / "config.yaml")
    if not ensemble_members(config):
        raise ValueError(f"{args.exp_dir}/config.yaml has no ensemble_of")
    routed = compute_routing(config, args.name, args.input, args.n_folds)
    t_route = time.time() - t0
    codes = routed["code"].to_numpy()

    groups, firsts, sizes = split_row_groups(args.input, args.workers)
    if len(groups) < args.workers:
        logger.warning("only %d row groups: %d workers", len(groups), len(groups))
    result_dir = args.output.with_name(f".{args.output.stem}_tmp")
    result_dir.mkdir(parents=True, exist_ok=True)
    t1 = time.time()
    if len(groups) == 1:
        torch.set_num_threads(args.threads)
        scores, timing = score_range(
            config, args.exp_dir, args.name, args.n_folds, args.input, groups[0], codes, args.batch_size, args.device
        )
        logger.info("timing: %s", {k: round(v, 1) for k, v in timing.items()})
    else:
        # the spawned workers import polars / torch afresh: cap their thread pools, many
        # processes with few threads each scale far better than one with many
        for var in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = str(threads_per_worker(args))
        ctx = mp.get_context("spawn")
        procs = []
        for rank, (g, first) in enumerate(zip(groups, firsts)):
            # through a file: a large pickled argument blocks start() until the child
            # has imported everything, which serializes the workers
            np.save(result_dir / f"codes_{rank}.npy", codes[first : first + int(sizes[g].sum())])
            pr = ctx.Process(target=_worker, args=(rank, args, config, g, result_dir))
            pr.start()
            procs.append(pr)
        for pr in procs:
            pr.join()
        if any(pr.exitcode for pr in procs):
            raise RuntimeError(f"worker exit codes {[pr.exitcode for pr in procs]}")
        scores = np.concatenate([np.load(result_dir / f"scores_{r}.npy") for r in range(len(groups))])
        for r in range(len(groups)):
            (result_dir / f"scores_{r}.npy").unlink()
            (result_dir / f"codes_{r}.npy").unlink()
    t_score = time.time() - t1
    result_dir.rmdir()

    out = routed.select(*KEY_COLS, pl.Series("score", scores, dtype=pl.Float32), "model", *FLAG_COLS)
    tmp = args.output.with_name(f".{args.output.name}.tmp")
    out.write_parquet(tmp)
    tmp.replace(args.output)
    total = time.time() - t0
    logger.info(
        "Wrote %s: %d rows | routing %.1fs, scoring %.1fs (%.2fM rows/s, %d workers on %s), total %.1fs",
        args.output, out.height, t_route, t_score, out.height / t_score / 1e6, len(groups), args.device, total,
    )


if __name__ == "__main__":
    main()
