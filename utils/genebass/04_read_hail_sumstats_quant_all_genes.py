"""Genebass single-variant results of every variant of every gene, for every quantitative trait.

The input of `analysis/genebass_RVAT` (all genes against all phenotypes). `01_read_hail_sumstats.ipynb`
with three changes:

* traits: the continuous traits with less than MAX_MISSINGNESS missing (as section 2a of the notebook:
  n_cases > (1 - MAX_MISSINGNESS) x the largest n_cases), all of them, not only those of significant pairs;
* genes: every gene of the variant MT, no burden filter;
* variants: every row with a gene (any annotation: pLoF, LC, missense, synonymous).

One pass over the variant MT (877 GB: every row holds the entries of all 4,529 phenotypes, so the whole MT is
read whatever is kept). Per chromosome, Hail writes one row per variant with the 154 traits' entries as float32
arrays (in the order of `col_idx` of the traits table: 8M rows instead of 1.2B, which keeps the Spark write
fast), and polars turns them into the long table: one row per variant and trait, sorted by position, alleles
and trait, zstd. Sorted so, the variant and trait columns cost almost nothing; the three float32 columns are
~10 of the ~11 bytes per row (chr21: 12.6M rows, 139 MB; all chromosomes ~14 GB). The arrays are deleted
after the conversion. Chromosomes are independent: run them as parallel jobs (`--contigs`, the .sbatch next to
this file), then `--map` once.

The MT's `gene` (a symbol) is mapped to an Ensembl ID by `--map`, after the extraction, from the symbols in
the shards: the gene-level MT's (`results.mt`, the protein-coding genes Genebass tested), else GENCODE v29
(Genebass ran VEP 95), else the one gene whose interval holds the symbol's variant and that no other symbol
maps to (drifted symbols, e.g. FAM46C / TENT5C; as ukbbgym's get_genebass_sumstats.ipynb). No extra scan
of the MT.

Outputs (finished chromosomes are skipped, so a rerun resumes):

    genebass_quant_traits_20missingness.parquet       one row per trait: col_idx, MT column key, description, n_cases
    shards_quant_all_genes/<contig>.parquet           one row per variant and trait (BETA not missing): chrom, pos,
                                                       ref, alt, gene (MT symbol), phenocode, BETA, SE, Pvalue
                                                       (float32), AC; sorted by pos, ref, alt, phenocode
    shards_quant_all_genes/gene_symbols.parquet       gene -> region (Ensembl ID), with the source of the mapping
    shards_quant_all_genes/_wide/<contig>.parquet/    the Hail output (arrays), until it is converted

    python utils/genebass/04_read_hail_sumstats_quant_all_genes.py [--contigs chr21 chr22] [--map] [--base DIR]

Without arguments: every chromosome, then the mapping.
"""

import argparse
import gzip
import os
import re
import shutil
import socket
import time

import polars as pl

# Spark needs a Java 11: the system one, else $JAVA_HOME
JAVA_HOMES = ["/usr/lib/jvm/java-11-openjdk", os.environ.get("JAVA_HOME", "")]
java_home = next((j for j in JAVA_HOMES if j and os.path.exists(f"{j}/bin/java")), None)
if java_home is None:
    raise SystemExit(f"no Java on {socket.gethostname()} (tried {[j for j in JAVA_HOMES if j]}): set JAVA_HOME or run "
                     f"on another node")
os.environ["JAVA_HOME"] = java_home
os.environ["PATH"] = f"{java_home}/bin:" + os.environ["PATH"]

import hail as hl  # noqa: E402

# the data root (perlof.paths; this script's Hail env may not have perlof)
DATA_ROOT = os.environ.get('PERLOF_DATA') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
# the Genebass Hail tables (from the Genebass authors), under external/genebass
MT_PATH = f'{DATA_ROOT}/external/genebass/variant_results.mt'
BT_PATH = f'{DATA_ROOT}/external/genebass/results.mt'
BASE = f'{DATA_ROOT}/genebass'
GTF = f'{DATA_ROOT}/external/gencode/gencode.v29.annotation.gtf.gz'  # the gene set of Genebass's VEP 95

TRAITS_NAME = 'genebass_quant_traits_20missingness.parquet'
SHARD_NAME = 'shards_quant_all_genes'
SYMBOLS_NAME = 'gene_symbols.parquet'

# as 01_read_hail_sumstats.ipynb
COL_KEY = ['trait_type', 'phenocode', 'pheno_sex', 'coding', 'modifier']
MAX_MISSINGNESS = 0.2
CONTIGS = [f'chr{c}' for c in [*range(1, 23), 'X', 'Y']]
ENTRIES = ['BETA', 'SE', 'Pvalue', 'AC']  # per trait; AF, AF.Cases, AF.Controls are not read


def quant_traits():
    """The continuous traits with less than MAX_MISSINGNESS missing (section 2a of the notebook), with their
    position among the MT's columns (`col_idx`: the order of the arrays in the shards)."""
    cols = hl.read_table(MT_PATH + '/cols').key_by()
    cols = pl.from_pandas(cols.select(*COL_KEY, 'n_cases', 'description', 'category').to_pandas())
    cols = cols.with_columns(pl.col(COL_KEY).cast(pl.String).fill_null(''), pl.col('n_cases').cast(pl.Int64))
    n_samples = cols['n_cases'].max()
    traits = cols.filter(
        (pl.col('trait_type') == 'continuous') & (pl.col('n_cases') > (1 - MAX_MISSINGNESS) * n_samples)
    )
    # each continuous phenocode is one MT column (checked in the notebook), so phenocode is the trait key
    assert traits['phenocode'].is_unique().all(), "a phenocode has more than one continuous column"
    print(f"{traits.height} continuous traits with n_cases > {(1 - MAX_MISSINGNESS) * n_samples:,.0f} "
          f"({1 - MAX_MISSINGNESS:.0%} of {n_samples:,})")
    return traits


def selected_mt(traits):
    """The variant MT with the traits' columns, in MT order, and only the fields that are written."""
    col_ht = hl.Table.parallelize(traits.select(COL_KEY).to_dicts(),
                                  schema=hl.tstruct(**{k: hl.tstr for k in COL_KEY}), key=COL_KEY)
    mt = hl.read_matrix_table(MT_PATH).semi_join_cols(col_ht)
    return mt.select_rows('gene').select_entries(*ENTRIES).select_cols()


def finished_shards(shard_dir):
    """The chromosomes whose long table is written (a file; earlier versions wrote a directory of that name)."""
    return [c for c in CONTIGS if os.path.isfile(f'{shard_dir}/{c}.parquet')]


def wide_done(shard_dir, contig):
    """The Hail output of `contig` is complete (_SUCCESS)."""
    return os.path.exists(f'{shard_dir}/_wide/{contig}.parquet/_SUCCESS')


def write_traits(traits, traits_parquet, shard_dir):
    """The traits table; an existing one must have the same traits in the same order (the arrays of a Hail output
    not yet converted depend on it). One of an earlier version (no col_idx) is replaced if there is no such output."""
    if os.path.exists(traits_parquet):
        existing = pl.read_parquet(traits_parquet)
        if 'col_idx' in existing.columns:
            assert existing.sort('col_idx')['phenocode'].to_list() == traits['phenocode'].to_list(), (
                f"{traits_parquet} has other traits or another order than the MT now; {shard_dir}/_wide depends on it")
            return
        assert not any(wide_done(shard_dir, c) for c in CONTIGS), (
            f"{traits_parquet} has no col_idx, but {shard_dir}/_wide was written with it")
        print(f"replacing {traits_parquet} of an earlier version (no col_idx)")
    tmp = f'{traits_parquet}.{os.getpid()}.tmp'  # parallel jobs: write and rename, so no job reads a half-written file
    traits.write_parquet(tmp)
    os.replace(tmp, traits_parquet)


def extract_wide(mt, contig, shard_dir):
    """The Hail output of `contig`: one row per variant with a gene, the traits' entries as float32 arrays
    (localize_entries, in the order of the MT's columns)."""
    m = hl.filter_intervals(mt, [hl.parse_locus_interval(contig, reference_genome='GRCh38')])
    m = m.filter_rows(hl.is_defined(m.gene))
    ht = m.localize_entries('e', 'cols').key_by()
    ht = ht.select(
        chrom=ht.locus.contig, pos=ht.locus.position, ref=ht.alleles[0], alt=ht.alleles[1], gene=ht.gene,
        **{f: ht.e.map(lambda x, f=f: hl.float32(x[f])) for f in ['BETA', 'SE', 'Pvalue']},
        AC=ht.e.map(lambda x: x.AC),
    )
    ht.to_spark().write.mode('overwrite').parquet(f'{shard_dir}/_wide/{contig}.parquet')


def to_long(contig, phenocodes, shard_dir):
    """The long table of `contig` from its Hail output (`phenocodes`: the traits in the arrays' order), sorted by
    pos, ref, alt and phenocode; written and renamed, then the Hail output is deleted."""
    out = f'{shard_dir}/{contig}.parquet'
    long = (
        pl.scan_parquet(f'{shard_dir}/_wide/{contig}.parquet/*.parquet')
        .with_columns(phenocode=pl.lit(pl.Series([phenocodes], dtype=pl.List(pl.String))).first())
        .explode('phenocode', 'BETA', 'SE', 'Pvalue', 'AC')
        .drop_nulls('BETA')
        .select('chrom', pl.col('pos').cast(pl.Int32), 'ref', 'alt', 'gene', 'phenocode', 'BETA', 'SE', 'Pvalue',
                pl.col('AC').cast(pl.Int32))
        .sort('pos', 'ref', 'alt', 'phenocode')
        .collect()
    )
    if os.path.isdir(out):  # a directory of an earlier version of this script
        shutil.rmtree(out)
    long.write_parquet(f'{out}.tmp', compression='zstd', compression_level=9)
    os.replace(f'{out}.tmp', out)
    shutil.rmtree(f'{shard_dir}/_wide/{contig}.parquet')
    return long.height


def extract_variants(mt, contigs, phenocodes, shard_dir):
    """Per chromosome not done yet: the Hail output (unless complete from an earlier run), then the long table."""
    os.makedirs(f'{shard_dir}/_wide', exist_ok=True)
    done = finished_shards(shard_dir)
    for i, contig in enumerate(contigs):
        if contig in done:
            print(f"  [{i+1}/{len(contigs)}] {contig}: done, skipping")
            continue
        t0 = time.time()
        if not wide_done(shard_dir, contig):
            extract_wide(mt, contig, shard_dir)
        t1 = time.time()
        n = to_long(contig, phenocodes, shard_dir)
        print(f"  [{i+1}/{len(contigs)}] {contig}: Hail {t1 - t0:.0f}s, long table {time.time() - t1:.0f}s, {n:,} rows")


def gencode_v29_symbols(gene_ids):
    """GENCODE v29 gene symbol -> Ensembl ID (version dropped), for the genes of `gene_ids`."""
    gid_re, gname_re = re.compile(r'gene_id "([^".]+)'), re.compile(r'gene_name "([^"]+)"')
    symbols = {}
    with gzip.open(GTF, 'rt') as fh:
        for line in fh:
            if line[0] == '#':
                continue
            f = line.split('\t', 8)
            if f[2] != 'gene':
                continue
            gid, name = gid_re.search(f[8]), gname_re.search(f[8])
            if gid and name and gid.group(1) in gene_ids:
                symbols.setdefault(name.group(1), set()).add(gid.group(1))
    return {sym: ids.pop() for sym, ids in symbols.items() if len(ids) == 1}


def map_symbols(shard_dir):
    """gene -> region for the symbols of the shards: the gene-level MT's symbols, else GENCODE v29, else the
    one gene of the gene-level MT whose interval holds a variant of the symbol and that no other symbol maps to.
    Symbols with more than one Ensembl ID are dropped; the symbols still unmapped are printed (their variants
    have no region and are left out downstream)."""
    # the rows are keyed by (gene_id, gene_symbol, annotation): unkey them to select a part
    bt = hl.read_table(BT_PATH + '/rows').key_by()
    bt = bt.select('gene_id', 'gene_symbol', contig=bt.interval.start.contig,
                   start=bt.interval.start.position, end=bt.interval.end.position)
    gene_rows = pl.from_pandas(bt.to_pandas()).unique(['gene_id', 'gene_symbol'])
    genes = gene_rows.select('gene_id', 'gene_symbol').unique()
    genes = genes.filter(~pl.col('gene_symbol').is_duplicated())

    # one variant per symbol of the finished shards: the symbols and the positions for the locus fallback
    done = finished_shards(shard_dir)
    assert done, f"no finished shard in {shard_dir}: run the extraction first"
    print(f"mapping the symbols of {len(done)} chromosomes: {done}")
    shard_symbols = (
        pl.concat([pl.scan_parquet(f'{shard_dir}/{c}.parquet').select('gene', 'chrom', 'pos') for c in done])
        .group_by('gene').agg(pl.col('chrom', 'pos').first()).collect()
        .select(gene_name='gene', contig='chrom', position=pl.col('pos').cast(pl.Int64))
    )
    lut = {s: (g, 'gene_level') for s, g in genes.select('gene_symbol', 'gene_id').iter_rows()}
    symbols = set(shard_symbols['gene_name'])
    for s, g in gencode_v29_symbols(set(genes['gene_id'])).items():
        if s in symbols and s not in lut:
            lut[s] = (g, 'gencode_v29')
    taken = {g for g, _ in lut.values()}
    by_locus = (
        shard_symbols.filter(~pl.col('gene_name').is_in(list(lut)))
        .join(gene_rows.filter(~pl.col('gene_id').is_in(list(taken))).unique('gene_id'), on='contig')
        .filter((pl.col('start') <= pl.col('position')) & (pl.col('position') <= pl.col('end')))
        .filter(pl.len().over('gene_name') == 1)
        .filter(pl.len().over('gene_id') == 1)
    )
    for s, g in by_locus.select('gene_name', 'gene_id').iter_rows():
        lut[s] = (g, 'locus')

    mapped = pl.DataFrame([(s, g, src) for s, (g, src) in lut.items() if s in symbols],
                          schema={'gene': pl.String, 'region': pl.String, 'source': pl.String}, orient='row')
    mapped.write_parquet(f'{shard_dir}/{SYMBOLS_NAME}')
    unmapped = sorted(symbols - set(mapped['gene']))
    print(f"{len(symbols):,} symbols in the shards: {dict(mapped.group_by('source').len().iter_rows())}, "
          f"{len(unmapped)} unmapped (e.g. {unmapped[:10]})")
    print(f"wrote {shard_dir}/{SYMBOLS_NAME}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--contigs', nargs='+', help="chromosomes to extract (default: all, then --map)")
    parser.add_argument('--map', action='store_true', help="map the shards' gene symbols to Ensembl IDs")
    parser.add_argument('--base', default=BASE, help="output directory (default: %(default)s)")
    args = parser.parse_args()
    contigs = args.contigs if args.contigs else ([] if args.map else CONTIGS)
    traits_parquet, shard_dir = f'{args.base}/{TRAITS_NAME}', f'{args.base}/{SHARD_NAME}'

    hl.init(spark_conf={'spark.driver.memory': '64g'}, quiet=True)
    hl.default_reference('GRCh38')

    if contigs:
        traits = quant_traits()
        mt = selected_mt(traits)
        # the traits in the order of the MT's columns, the order of the arrays in the shards (unkeyed: a keyed
        # cols() table is sorted by the key)
        order = mt.key_cols_by().cols().phenocode.collect()
        traits = traits.join(pl.DataFrame({'phenocode': order, 'col_idx': range(len(order))}), on='phenocode')
        traits = traits.sort('col_idx').select('col_idx', *[c for c in traits.columns if c != 'col_idx'])
        write_traits(traits, traits_parquet, shard_dir)
        extract_variants(mt, contigs, order, shard_dir)
    if args.map or not args.contigs:
        map_symbols(shard_dir)


if __name__ == "__main__":
    main()
