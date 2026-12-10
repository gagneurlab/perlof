"""Fetch AVI's label fields from the gnomAD v4.1 genome sites VCFs, for coding regions only.

AVI labels variants by FAF95_GRPMAX (`fafmax_faf95_max` in the v4.1 VCFs). Our annotation tables only
have the overall AF, so this pulls, over HTTPS with tabix region queries, for every genome variant in
`cds_regions.bed` (CDS and stop codons ±100 bp):
chrom, pos, ref, alt, filter, AC, AN, AF, fafmax_faf95_max, fafmax_faf95_max_gen_anc, grpmax,
AF_grpmax, nhomalt.

The v4.1 sites VCFs have one alternate allele per record. Regions closer than --merge-gap bp are
merged into one query. Tasks (chromosome × chunk) run in parallel processes; each writes
<out>/<chrom>_<chunk>.tsv.gz and is skipped when that file exists, so a rerun resumes. Network errors are retried
(6 attempts per task, with backoff).

Needs pysam (htslib with libcurl). htslib downloads each .tbi into the working directory.
"""

import argparse
import csv
import gzip
import os
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

URL = "https://storage.googleapis.com/gcp-public-data--gnomad/release/4.1/vcf/genomes/gnomad.genomes.v4.1.sites.{chrom}.vcf.bgz"
CHROMS = [f"chr{c}" for c in list(range(1, 23)) + ["X", "Y"]]
FIELDS = ["AC", "AN", "AF", "fafmax_faf95_max", "fafmax_faf95_max_gen_anc", "grpmax", "AF_grpmax", "nhomalt"]
HEADER = ["chrom", "pos", "ref", "alt", "filter"] + FIELDS


def merged_regions(bed, merge_gap):
    by_chrom = defaultdict(list)
    for line in open(bed):
        c, s, e = line.split()[:3]
        by_chrom[c].append((int(s), int(e)))
    out = {}
    for c, regs in by_chrom.items():
        regs.sort()
        m = [list(regs[0])]
        for s, e in regs[1:]:
            if s <= m[-1][1] + merge_gap:
                m[-1][1] = max(m[-1][1], e)
            else:
                m.append([s, e])
        out[c] = m
    return out


def value(info, key):
    v = info.get(key)
    if isinstance(v, tuple):
        v = v[0]
    return "" if v is None else v


def run_task(task, attempts=6):
    """Retries the whole task on network errors, with backoff; returns n = -2 if all attempts fail."""
    for a in range(attempts):
        try:
            return fetch_task(task)
        except (OSError, ValueError) as e:
            print(f"{task[0]} {task[1]}: attempt {a + 1} failed: {e}", flush=True)
            time.sleep(min(600, 30 * 2**a))
    return task[0], task[1], -2


def fetch_task(task):
    chrom, chunk, regions, out_dir, url = task
    path = Path(out_dir) / f"{chrom}_{chunk}.tsv.gz"
    if path.exists():
        return chrom, chunk, -1
    import pysam

    vcf = pysam.VariantFile(url.format(chrom=chrom))
    seen, n = set(), 0
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(HEADER)
        for s, e in regions:
            for r in vcf.fetch(chrom, s, e):
                for alt in r.alts or ():
                    key = (r.pos, r.ref, alt)
                    if key in seen:  # a record overlapping two adjacent queries
                        continue
                    seen.add(key)
                    filt = ";".join(r.filter.keys()) or "PASS"
                    w.writerow([chrom, r.pos, r.ref, alt, filt] + [value(r.info, f) for f in FIELDS])
                    n += 1
    os.replace(tmp, path)
    return chrom, chunk, n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data_root = os.environ.get("PERLOF_DATA") or str(Path(__file__).resolve().parents[3] / "data")
    p.add_argument("--bed", default=f"{data_root}/annotation/exonic_snvs_gencode47/cds_regions.bed")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--chroms", nargs="*", default=CHROMS)
    p.add_argument("--chunk-bp", type=int, default=2_000_000, help="queried bp per task (before merging gaps)")
    p.add_argument("--merge-gap", type=int, default=1000)
    p.add_argument("--processes", type=int, default=16)
    p.add_argument("--max-regions", type=int, default=None, help="testing: first N merged regions per chromosome")
    p.add_argument("--url", default=URL)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    regions = merged_regions(args.bed, args.merge_gap)
    tasks = []
    for c in args.chroms:
        regs = regions.get(c, [])[: args.max_regions]
        chunk, size, k = [], 0, 0
        for s, e in regs:
            chunk.append((s, e))
            size += e - s
            if size >= args.chunk_bp:
                tasks.append((c, k, chunk, str(out), args.url))
                chunk, size, k = [], 0, k + 1
        if chunk:
            tasks.append((c, k, chunk, str(out), args.url))
    print(f"{len(tasks)} tasks, {sum(len(t[2]) for t in tasks)} merged regions", flush=True)

    with Pool(args.processes) as pool:
        for chrom, chunk, n in pool.imap_unordered(run_task, tasks):
            status = {-1: "skipped (exists)", -2: "FAILED, rerun to retry"}.get(n, f"{n} records")
            print(chrom, chunk, status, flush=True)


if __name__ == "__main__":
    main()
