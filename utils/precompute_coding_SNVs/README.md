# Precomputed PERLoF scores of all coding SNVs

PERLoF is precomputed for every coding SNV of the protein-coding genes (see [Coding subset and
scores](#coding-subset-and-scores)): the exonic SNVs are built, annotated with `utils/annotation`,
reduced to their coding rows (`coding_snvs.py`) and scored (`score_perlof.py`).

## All possible exonic SNVs

`build_exonic_variants.py` builds every SNV in the exons of the GENCODE 47 protein-coding genes (all
transcripts, UTRs included), extended by 100 bp on each side of every exon, plus every Genebass SNV
outside these regions. The SNVs that are scored are then chosen by their consequence
(`coding_snvs.py`).

## Reference versions

- **GENCODE 47.** The VEP 113 cache is built on GENCODE 47
  (`homo_sapiens/113_GRCh38/info.txt`: `source_gencode GENCODE 47`). Download it once:

  ```bash
  DEST=$PERLOF_DATA/annotation/reference
  mkdir -p $DEST
  curl -fsSL --retry 5 -o $DEST/gencode.v47.annotation.gtf.gz \
      https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_47/gencode.v47.annotation.gtf.gz
  ```

  `utils/annotation` still uses the GENCODE 40 GTF (`gtf_path`) for its own GTF-based
  annotations, such as the distance to the TSS.
- **FASTA:** the GENCODE 40 `GRCh38.primary_assembly.genome.fa`, which the VEP runs use
  (`fasta_path`). The primary-assembly sequence is the same in every GENCODE release.

## Regions

- Genes: `gene_type protein_coding` on chr1-22, X and Y (no chrM, no IG/TR genes).
- Transcripts: all of them, of any type (`--transcripts all`; `mane_canonical`, `mane` or
  `canonical` keep only those tags).
- `--regions exon` (default): every exon, CDS and stop codon ±`--flank` bp (default 100), merged,
  so the splice sites of all exons are covered. `--regions cds` takes only the CDS and stop codons
  (GENCODE's CDS excludes the stop codon, which can lie in the next exon).
- Positions with an N reference base are skipped; every other position gets 3 alternative alleles.
- `--extra-variants` adds the SNVs of other parquet files that are not in the regions. The sbatch
  adds `genebass_more_vars/variant_metadata.parquet`: 6,900 SNVs, none of them exonic or splice
  variants of a protein-coding gene.

VEP annotates each gene's MANE Select transcript, else its canonical one, so a variant that is
exonic only in another transcript is annotated as intronic or UTR.

The genome-wide set is 154 Mb, about 460M SNVs.

## Run

```bash
sbatch utils/precompute_coding_SNVs/build_exonic_variants.sbatch   # from the repo root
```

The output goes to `$PERLOF_DATA/annotation/exonic_snvs_gencode47/`:

| File | Content |
|---|---|
| `variant_metadata.parquet` | `chrom`, `pos` (1-based), `ref`, `alt`, `id` = `chrom:pos:ref:alt` |
| `regions.bed` | the merged regions (0-based) |
| `cds_regions.bed` | the merged CDS and stop codon regions ±100 bp (the coding subset) |
| `summary.tsv` | regions, bp, variants, variants in the CDS regions and extra variants per chromosome |

`variant_metadata.parquet` has the columns `utils/annotation` reads (`step0_chunk_variants`).
Setting that pipeline's `annotation_dir` to this directory annotates the variants.

## Coding subset and scores

PERLoF is trained on coding variants and reads every variant as one, so only the **coding** rows
are scored: those with a coding consequence on the annotated transcript or a LOFTEE call
(`perlof.release.CODING_COLUMNS`), 103,752,807 of the 554,273,855 annotated rows. The UTR,
intronic-flank and non-coding-exon rows are annotated but not scored.

```bash
A=$PERLOF_DATA/annotation/exonic_snvs_gencode47
python utils/precompute_coding_SNVs/coding_snvs.py \
    --annotations $A/vep_annotations_processed_cadd_fill_na.parquet \
    --output $A/coding_vep_annotations_processed_cadd_fill_na.parquet
python utils/precompute_coding_SNVs/score_perlof.py \
    --exp-dir $PERLOF_DATA/experiments/perlof \
    --input $A/coding_vep_annotations_processed_cadd_fill_na.parquet \
    --output $PERLOF_DATA/experiments/perlof/coding_snvs_gencode47_scores.parquet
```

`coding_snvs.py --scores SCORES.parquet` instead keeps the coding rows of a scores table of all
rows.

`score_perlof.py` writes the cross-fitted `score`, as `perlof-predict` does with the released bundle:
training genes are scored by the fold model that held them out, all other genes by the full model.

## Shared release table

`build_release_table.py` joins the coding annotation rows with their scores into the table we
share (Zenodo): one parquet per chromosome with `chrom, pos, ref, alt, id, region`, `perlof`
(cross-fitted), `model` and the training flags, and every model input as the
models read it (filled values and `_is_na` flags), plus `MANIFEST.json` and `md5sums.txt`.

```bash
python utils/precompute_coding_SNVs/build_release_table.py \
    --exp-dir $PERLOF_DATA/experiments/perlof \
    --annotations $A/coding_vep_annotations_processed_cadd_fill_na.parquet \
    --scores $PERLOF_DATA/experiments/perlof/coding_snvs_gencode47_scores.parquet \
    --output $PERLOF_DATA/release/perlof_coding_snvs_perlof_gencode47
```
