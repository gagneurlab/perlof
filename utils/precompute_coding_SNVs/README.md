# Precomputed PERLoF scores of all coding SNVs

PERLoF is precomputed for every coding SNV of the protein-coding genes (see [Coding subset and
scores](#coding-subset-and-scores)): the exonic SNVs are built, annotated with `utils/annotation`,
reduced to their coding rows (`coding_snvs.py`) and scored (`score_perlof.py`).

## All possible exonic SNVs

`build_exonic_variants.py` builds the variant set the coding SNVs are taken from: every SNV in the exons of the
GENCODE 47 protein-coding genes (all transcripts, UTRs included), extended by 100 bp on each
side of every exon, plus every Genebass SNV outside these regions. `cds_regions.bed` holds the
CDS and stop codons ±100 bp (the coding regions of `analysis/model_objectives`); the SNVs that
are scored are chosen by their consequence instead (`coding_snvs.py`).

## Reference versions

- **GENCODE 47.** The VEP 113 cache (`${PERLOF_DATA}/raw/vep/113`) is built on GENCODE 47
  (`homo_sapiens/113_GRCh38/info.txt`: `source_gencode GENCODE 47`). There is no v47 copy under
  `${PERLOF_DATA}/genomes/Gencode/Gencode_human/`, so download it once (on the login node):

  ```bash
  DEST=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/annotation/reference
  mkdir -p $DEST
  curl -fsSL --retry 5 -o $DEST/gencode.v47.annotation.gtf.gz \
      https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_47/gencode.v47.annotation.gtf.gz
  ```

  `utils/annotation` still uses the GENCODE 40 GTF (`gtf_path`) for its own GTF-based
  annotations, such as the distance to the TSS.
- **FASTA:** the GENCODE 40 `GRCh38.primary_assembly.genome.fa`, which the VEP runs use
  (`fasta_path`). The primary-assembly sequence is the same in every GENCODE release.

## Regions

- Genes: every gene with `gene_type protein_coding`, on chr1-22, X and Y. chrM is left out, and
  so are IG/TR genes (`IG_V_gene` etc.), which the pipeline's `protein_coding` biotype filter
  would drop anyway.
- Transcripts: every transcript of these genes, of any type (`--transcripts all`). That includes
  `nonsense_mediated_decay`, `retained_intron` and `protein_coding_LoF`, so UTRs and non-coding
  exons are covered too.
  - `--transcripts mane_canonical`, `mane` or `canonical` keep only the transcripts with those
    tags.
- `--regions exon` (default): every exon, CDS and stop codon, extended by `--flank` bp (default
  100) on both sides, then merged. The extension covers the splice sites of all exons, including
  UTR exons.
  - `--regions cds` takes only the CDS and stop codons. Stop codons are included because
    GENCODE's CDS excludes them, and a stop codon can lie in the next exon (SHISAL1 and ATXN10 on
    chr22).
- `cds_regions.bed` holds the CDS and stop codons ±`--flank` bp, whatever `--regions` is. A
  join or interval filter with it gives the coding subset; `summary.tsv` counts its variants.
- Positions with an N reference base are skipped; every other position gets 3 alternative
  alleles.
- `--extra-variants` adds the SNVs of other parquet files (`chrom`, `pos`, `ref`, `alt`) that
  are not in the regions; `summary.tsv` counts them. The sbatch adds
  `genebass_more_vars/variant_metadata.parquet`: 6,900 SNVs, 791 of them on chr22.
  - About 4,935 are exonic only in lncRNA, pseudogene or IG/TR genes, or intergenic.
    `utils/annotation`'s `protein_coding` biotype filter drops these.
  - 1,965 are in protein-coding genes but more than 100 bp from any of their exons
    (upstream, downstream, deep intronic).

VEP in `utils/annotation` annotates each gene's MANE Select transcript, or its canonical one
(`--per_gene`, `mane_select,canonical` in `--pick_order`). Variants that are exonic only in
another transcript are annotated against that one, as intronic or UTR.

## Size and coverage

- **Genome-wide:** 154 Mb, about 460M SNVs.
- **chr22:** 3.10 Mb and 9.30M SNVs, of which 4.74M are in the CDS regions.
- **Genebass coverage:** the regions alone cover all but 6,900 of the 7,482,501 SNVs in
  `genebass_more_vars`, none of them exonic or splice variants of a protein-coding gene. With
  `--extra-variants`, all of them are in the set.

## Run

```bash
sbatch utils/precompute_coding_SNVs/build_exonic_variants.sbatch   # from the repo root
```

`test_chrom22.sbatch` builds chr22 only, as a test.

The output goes to `${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/annotation/exonic_snvs_gencode47/`:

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
A=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/annotation/exonic_snvs_gencode47
python utils/precompute_coding_SNVs/coding_snvs.py \
    --annotations $A/vep_annotations_processed_cadd_fill_na.parquet \
    --output $A/coding_vep_annotations_processed_cadd_fill_na.parquet
python utils/precompute_coding_SNVs/score_perlof.py \
    --exp-dir ${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/perlof_final \
    --input $A/coding_vep_annotations_processed_cadd_fill_na.parquet \
    --output ${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/perlof_final/coding_snvs_gencode47_scores.parquet
```

`coding_snvs.py --scores SCORES.parquet` instead keeps the coding rows of a scores table of all
rows.

`score_perlof.py` writes the cross-fitted `score`: training genes scored by the fold model that held
them out, all other genes by the full model, as in every paper figure and as `perlof-predict` does
with the released bundle (all 24 checkpoints: 4 seeds x 5 folds + full). There is no full-model-only
score: it would be fitted to the training genes.

## Shared release table

`build_release_table.py` joins the coding annotation rows with their scores into the table we
share (Zenodo): one parquet per chromosome with `chrom, pos, ref, alt, id, region`, `perlof`
(cross-fitted), `model` and the training flags, and every model input as the
models read it (filled values and `_is_na` flags), plus `MANIFEST.json` and `md5sums.txt`.

```bash
python utils/precompute_coding_SNVs/build_release_table.py \
    --exp-dir ${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/perlof_final \
    --annotations $A/coding_vep_annotations_processed_cadd_fill_na.parquet \
    --scores ${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/perlof_final/coding_snvs_gencode47_scores.parquet \
    --output ${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/release/perlof_coding_snvs_perlof_leakyt_gencode47
```

### Open: check on the cluster

Tested only on synthetic data (toy models, small tables).

- [ ] Spot-check `perlof` against `perlof-predict` with the exported bundle (all 24 checkpoints),
      on rows of training genes and of other genes.
- [ ] Size per chromosome and in total (Zenodo: 50 GB per record by default).
- [ ] The model inputs of the release rows match the training annotation (`genebass_more_vars`)
      on the shared SNVs.
- [ ] Licences of the redistributed inputs (AbSplice2 / Pangolin, CPT-1, ESM-C, VESM-3B, GPN-Star,
      NMDetective, AlphaFold pLDDT, TED, LOFTEE).
