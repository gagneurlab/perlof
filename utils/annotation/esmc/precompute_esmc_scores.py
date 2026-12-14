"""
Precompute ESM-C missense scores for every amino-acid substitution in the proteome.

For each protein in the GENCODE translations FASTA and each residue position, the
script scores all 19 substitutions to the other canonical amino acids as a
log-likelihood ratio

    esmc_llr = log p(alt | context) - log p(ref | context)

(more negative = more damaging). Two ways of getting p(. | context):

  wt_marginal     (default) one forward pass on the unmasked wild-type sequence.
                  Cheap: ~1 pass per protein.
  masked_marginal each position is masked in turn (Meier et al. 2021). Usually
                  somewhat more accurate but costs ~L passes per protein.

Proteins longer than the model window are scored in overlapping windows; each
residue takes its score from the window where it sits furthest from an edge.
Identical sequences (isoforms sharing a translation) are scored only once.

Output: one parquet file per shard, long format, one row per substitution:
    ensp_id, enst_id, ensg_id, gene_name, protein_position (1-based),
    ref_aa, alt_aa, esmc_llr
IDs are unversioned (ENSP00000493376, not ENSP00000493376.2); chrY copies of
pseudoautosomal genes keep a _PAR_Y suffix on all three IDs. Shards run
independently (SLURM array), and a shard whose output exists is skipped, so
re-submitting the array resumes it.

Usage (needs the EvolutionaryScale `esm` package, e.g. the `vesm` env):
    python precompute_esmc_scores.py --out-dir $PERLOF_DATA/project/.../esmc_600m \\
        --canonical-only --n-shards 20 --shard-index $SLURM_ARRAY_TASK_ID
"""

import argparse
import gzip
import logging
import os
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger(__name__)

# data root: $PERLOF_DATA, else data/ in the repository (README.md)
DATA_ROOT = os.environ.get("PERLOF_DATA") or str(Path(__file__).resolve().parents[3] / "data")
GENCODE_DIR = f"{DATA_ROOT}/genomes/Gencode/Gencode_human/release_40"
DEFAULT_FASTA = f"{GENCODE_DIR}/gencode.v40.pc_translations.fa"
DEFAULT_GTF = f"{GENCODE_DIR}/gencode.v40.annotation.gtf.gz"

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

SCHEMA = pa.schema(
    [
        ("ensp_id", pa.dictionary(pa.int32(), pa.string())),
        ("enst_id", pa.dictionary(pa.int32(), pa.string())),
        ("ensg_id", pa.dictionary(pa.int32(), pa.string())),
        ("gene_name", pa.dictionary(pa.int32(), pa.string())),
        ("protein_position", pa.int32()),
        ("ref_aa", pa.dictionary(pa.int8(), pa.string())),
        ("alt_aa", pa.dictionary(pa.int8(), pa.string())),
        ("esmc_llr", pa.float32()),
    ]
)


def strip_version(ensembl_id):
    # Keep the _PAR_Y suffix (ENSP00000381192.4_PAR_Y -> ENSP00000381192_PAR_Y)
    # so chrY copies of pseudoautosomal genes don't collide with the chrX IDs.
    return re.sub(r"\.\d+", "", ensembl_id)


def read_translations(fasta_path):
    """GENCODE pc_translations FASTA -> list of dicts (ids + sequence).

    Header: >ENSP|ENST|ENSG|OTTHUMG|OTTHUMT|transcript_name|gene_name|length
    """
    records, header, seq = [], None, []

    def flush():
        if header is None:
            return
        fields = header.split("|")
        # PAR_Y proteins reuse the chrX ENSP ID; only the ENST/ENSG carry _PAR_Y.
        par_y = "_PAR_Y" if fields[1].endswith("_PAR_Y") else ""
        records.append(
            dict(
                ensp_id=strip_version(fields[0]) + par_y,
                enst_id=strip_version(fields[1]),
                ensg_id=strip_version(fields[2]),
                gene_name=fields[6],
                sequence="".join(seq).rstrip("*"),
            )
        )

    with open(fasta_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                flush()
                header, seq = line[1:], []
            elif line:
                seq.append(line)
    flush()
    return records


def read_canonical_transcripts(gtf_path):
    """Unversioned ENST IDs tagged Ensembl_canonical in the GENCODE GTF."""
    pattern = re.compile(r'transcript_id "([^"]+)"')
    canonical = set()
    with gzip.open(gtf_path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            fields = line.split("\t", 8)
            if fields[2] == "transcript" and 'tag "Ensembl_canonical"' in fields[8]:
                canonical.add(strip_version(pattern.search(fields[8]).group(1)))
    return canonical


class Float32Head(torch.nn.Module):
    """Runs the output head in float32 on the (bf16) final embeddings.

    `from_pretrained` casts the whole model to bf16 on GPU; bf16 logits of
    magnitude ~10 are quantized in steps of ~0.1, which the LLR inherits.
    """

    def __init__(self, head):
        super().__init__()
        self.head = head.float()

    def forward(self, x):
        return self.head(x.float())


def load_model(model_name, device):
    from esm.models.esmc import ESMC

    model = ESMC.from_pretrained(model_name, device=torch.device(device)).eval()
    model.sequence_head = Float32Head(model.sequence_head)
    tokenizer = model.tokenizer
    aa_token_ids = torch.tensor(
        [tokenizer.convert_tokens_to_ids(a) for a in AMINO_ACIDS], device=device
    )
    return model, tokenizer, aa_token_ids


def window_starts(length, window, stride):
    """Start offsets of windows covering [0, length); last one ends at length."""
    if length <= window:
        return [0]
    starts = list(range(0, length - window, stride))
    return starts + [length - window]


def best_window(length, starts, window):
    """For each residue, index of the window where it is furthest from an edge."""
    pos = np.arange(length)[:, None]
    starts = np.asarray(starts)[None, :]
    inside = (pos >= starts) & (pos < starts + window)
    margin = np.minimum(pos - starts, starts + window - 1 - pos)
    margin = np.where(inside, margin, -1)
    return margin.argmax(axis=1)


def encode(sequence, tokenizer):
    ids = tokenizer(sequence, add_special_tokens=True)["input_ids"]
    return torch.tensor(ids, dtype=torch.long)


@torch.no_grad()
def forward_log_probs(model, token_batch, pad_id, aa_token_ids):
    """Padded token batch -> log-probs over the 20 canonical AAs, float32.

    Log-softmax runs over the full vocabulary; the LLR is unaffected by the
    normalization, and restricting afterwards keeps memory small.
    """
    tokens = torch.nn.utils.rnn.pad_sequence(
        token_batch, batch_first=True, padding_value=pad_id
    ).to(model.device)
    logits = model(sequence_tokens=tokens).sequence_logits.float()
    return torch.log_softmax(logits, dim=-1)[..., aa_token_ids]


def score_wt_marginal(windows, model, tokenizer, aa_token_ids, max_tokens):
    """Per window, (window_len, 20) log-probs from the unmasked sequence.

    `windows` is a list of sequences; they are batched by length under a token
    budget and results are returned in input order.
    """
    order = sorted(range(len(windows)), key=lambda i: len(windows[i]))
    out = [None] * len(windows)
    batch = []

    def run(batch):
        tokens = [encode(windows[i], tokenizer) for i in batch]
        lp = forward_log_probs(model, tokens, tokenizer.pad_token_id, aa_token_ids)
        for j, i in enumerate(batch):
            out[i] = lp[j, 1 : len(windows[i]) + 1].cpu().numpy()

    for i in order:
        padded = (len(windows[i]) + 2) * (len(batch) + 1)
        if batch and padded > max_tokens:
            run(batch)
            batch = []
        batch.append(i)
    if batch:
        run(batch)
    return out


def score_masked_marginal(windows, model, tokenizer, aa_token_ids, max_tokens):
    """Per window, (window_len, 20) log-probs with each position masked in turn."""
    out = []
    for seq in windows:
        tokens = encode(seq, tokenizer)
        n_per_batch = max(1, max_tokens // len(tokens))
        result = np.empty((len(seq), len(AMINO_ACIDS)), dtype=np.float32)
        for start in range(0, len(seq), n_per_batch):
            positions = range(start, min(start + n_per_batch, len(seq)))
            batch = []
            for p in positions:
                masked = tokens.clone()
                masked[p + 1] = tokenizer.mask_token_id
                batch.append(masked)
            lp = forward_log_probs(model, batch, tokenizer.pad_token_id, aa_token_ids)
            for j, p in enumerate(positions):
                result[p] = lp[j, p + 1].cpu().numpy()
        out.append(result)
    return out


def score_sequences(sequences, model, tokenizer, aa_token_ids, args):
    """sequences -> list of (L, 20) log-prob arrays, stitched across windows."""
    window = args.window - 2  # BOS/EOS take two of the model's positions
    stride = window // 2
    windows, owners = [], []
    for s, seq in enumerate(sequences):
        for start in window_starts(len(seq), window, stride):
            windows.append(seq[start : start + window])
            owners.append((s, start))

    score_fn = (
        score_masked_marginal
        if args.scoring == "masked_marginal"
        else score_wt_marginal
    )
    window_lp = score_fn(windows, model, tokenizer, aa_token_ids, args.max_tokens)

    per_seq = {}
    for (s, start), lp in zip(owners, window_lp):
        per_seq.setdefault(s, []).append((start, lp))

    results = []
    for s, seq in enumerate(sequences):
        parts = per_seq[s]
        if len(parts) == 1:
            results.append(parts[0][1])
            continue
        starts = [start for start, _ in parts]
        choice = best_window(len(seq), starts, window)
        lp = np.empty((len(seq), len(AMINO_ACIDS)), dtype=np.float32)
        for w, (start, part) in enumerate(parts):
            pos = np.flatnonzero(choice == w)
            lp[pos] = part[pos - start]
        results.append(lp)
    return results


def to_table(record, log_probs):
    """One protein's (L, 20) log-probs -> long-format table of substitutions."""
    seq = np.frombuffer(record["sequence"].encode(), dtype="S1").astype(str)
    aa_index = {a: i for i, a in enumerate(AMINO_ACIDS)}
    ref_idx = np.array([aa_index.get(a, -1) for a in seq])
    # Non-canonical reference residues (X, U, ...) have no ref log-prob.
    keep = ref_idx >= 0
    positions = np.flatnonzero(keep)
    ref_idx = ref_idx[keep]
    lp = log_probs[keep]

    llr = lp - lp[np.arange(len(positions)), ref_idx][:, None]
    alt_idx = np.tile(np.arange(len(AMINO_ACIDS)), len(positions))
    pos_rep = np.repeat(positions, len(AMINO_ACIDS))
    ref_rep = np.repeat(ref_idx, len(AMINO_ACIDS))
    is_sub = alt_idx != ref_rep

    n = int(is_sub.sum())
    aa_dict = pa.array(list(AMINO_ACIDS))

    def const(value):
        return pa.DictionaryArray.from_arrays(
            pa.array(np.zeros(n, dtype=np.int32)), pa.array([value])
        )

    return pa.table(
        {
            "ensp_id": const(record["ensp_id"]),
            "enst_id": const(record["enst_id"]),
            "ensg_id": const(record["ensg_id"]),
            "gene_name": const(record["gene_name"]),
            "protein_position": pa.array(pos_rep[is_sub] + 1, type=pa.int32()),
            "ref_aa": pa.DictionaryArray.from_arrays(
                pa.array(ref_rep[is_sub].astype(np.int8)), aa_dict
            ),
            "alt_aa": pa.DictionaryArray.from_arrays(
                pa.array(alt_idx[is_sub].astype(np.int8)), aa_dict
            ),
            "esmc_llr": pa.array(llr.reshape(-1)[is_sub], type=pa.float32()),
        },
        schema=SCHEMA,
    )


def select_shard(records, args):
    if args.canonical_only:
        canonical = read_canonical_transcripts(args.gtf)
        records = [r for r in records if r["enst_id"] in canonical]
        log.info(f"{len(records)} proteins with an Ensembl_canonical transcript")
    if args.max_length:
        long = sum(len(r["sequence"]) > args.max_length for r in records)
        records = [r for r in records if len(r["sequence"]) <= args.max_length]
        log.info(f"Dropped {long} proteins longer than {args.max_length} aa")

    # Group isoforms by sequence and shard the unique sequences round-robin
    # (in length order, so every shard gets a similar amount of work).
    by_seq = {}
    for r in records:
        by_seq.setdefault(r["sequence"], []).append(r)
    unique = sorted(by_seq, key=lambda s: (len(s), s))
    mine = unique[args.shard_index :: args.n_shards]
    if args.limit:
        mine = mine[: args.limit]
    return [(seq, by_seq[seq]) for seq in mine]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--fasta", default=DEFAULT_FASTA)
    parser.add_argument("--gtf", default=DEFAULT_GTF, help="for --canonical-only")
    parser.add_argument(
        "--canonical-only",
        action="store_true",
        help="only score proteins of Ensembl_canonical transcripts (~20k)",
    )
    parser.add_argument(
        "--model", default="esmc_600m", choices=["esmc_300m", "esmc_600m"]
    )
    parser.add_argument(
        "--scoring",
        default="wt_marginal",
        choices=["wt_marginal", "masked_marginal"],
    )
    parser.add_argument(
        "--window",
        type=int,
        default=2048,
        help="model positions per window incl. BOS/EOS (ESM-C trained on 2048)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=16384, help="padded tokens per batch"
    )
    parser.add_argument(
        "--max-length", type=int, default=None, help="skip longer proteins"
    )
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument(
        "--shard-index",
        type=int,
        default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)),
    )
    parser.add_argument(
        "--proteins-per-step",
        type=int,
        default=256,
        help="unique sequences scored before writing a row group",
    )
    parser.add_argument("--limit", type=int, default=None, help="for testing")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"shard_{args.shard_index:04d}_of_{args.n_shards:04d}.parquet"
    if out_path.exists() and not args.overwrite:
        log.info(f"{out_path} exists, skipping (pass --overwrite to redo)")
        return

    records = read_translations(args.fasta)
    log.info(f"Read {len(records)} translations from {args.fasta}")
    work = select_shard(records, args)
    n_res = sum(len(seq) for seq, _ in work)
    log.info(
        f"Shard {args.shard_index}/{args.n_shards}: {len(work)} unique sequences, "
        f"{sum(len(rs) for _, rs in work)} proteins, {n_res} residues"
    )

    model, tokenizer, aa_token_ids = load_model(args.model, args.device)
    log.info(f"Loaded {args.model} on {args.device}, scoring={args.scoring}")

    # Write to a temp file and rename at the end, so a crashed job leaves no
    # output that a resubmission would mistake for a finished shard.
    tmp_path = out_path.with_suffix(".parquet.tmp")
    n_rows = 0
    with pq.ParquetWriter(tmp_path, SCHEMA, compression="zstd") as writer:
        steps = range(0, len(work), args.proteins_per_step)
        with tqdm(total=n_res, unit="aa", mininterval=30) as progress:
            for start in steps:
                chunk = work[start : start + args.proteins_per_step]
                log_probs = score_sequences(
                    [seq for seq, _ in chunk], model, tokenizer, aa_token_ids, args
                )
                tables = [
                    to_table(r, lp)
                    for (_, recs), lp in zip(chunk, log_probs)
                    for r in recs
                ]
                table = pa.concat_tables(tables).unify_dictionaries()
                writer.write_table(table)
                n_rows += table.num_rows
                progress.update(sum(len(seq) for seq, _ in chunk))
    tmp_path.rename(out_path)
    log.info(f"Wrote {n_rows} substitutions to {out_path}")


if __name__ == "__main__":
    main()
