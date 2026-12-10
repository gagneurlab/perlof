# Scoring variants

There are two ways to get PERLoF scores for your variants:

| | needs | covers |
|---|---|---|
| **Look up** the precomputed scores | one parquet file | every coding SNV of the GENCODE 47 protein-coding genes, 103.75 M (id, gene) pairs |
| **Score** with the model bundle | `pip install perlof`, the bundle (1 MB), your variants' 47 annotations | any coding variant: indels, other transcripts |

Both give the score of the released model (`perlof_leakyt`, the mean of 4 seeds), and
both score every variant with a model that has not seen it in training (see [Routing](#routing)).

!!! warning "Coding variants only"
    PERLoF is trained on coding variants (missense, synonymous, pLoF) and reads every variant as
    one. Its scores of UTR, intronic or non-coding-transcript variants mean nothing. A row
    (variant x gene) is **coding** if, on the gene's annotated transcript (MANE Select, else the
    canonical one), it has a coding consequence (missense, synonymous, stop gained / lost, start
    lost, stop / start retained, incomplete terminal codon, coding sequence, frameshift, in-frame
    indel, protein altering) or a LOFTEE call (HC or LC, which includes the essential splice sites):
    `perlof.release.CODING_COLUMNS`.

## Look up a precomputed score

`coding_snvs_gencode47_scores.parquet` has one row per coding (variant, gene):

| column | |
|---|---|
| `id` | `chrom:pos:ref:alt`, GRCh38, e.g. `chr1:6871698:C:A` |
| `region` | the Ensembl gene id |
| `score` | PERLoF |
| `model`, `is_training_row`, `in_training_gene`, `id_in_training_data` | see [Routing](#routing) |

```python
import polars as pl

scores = pl.scan_parquet("coding_snvs_gencode47_scores.parquet")
mine = pl.read_parquet("my_variants.parquet")          # columns id, region
mine.join(scores.collect(), on=["id", "region"], how="left")
```

A variant in two genes has one score per gene; a variant that is not in the table is not coding
for that gene (or not an SNV). `utils/precompute_coding_SNVs/` builds the file.

## Score with the model bundle

```bash
pip install -e .          # in a clone of this repository
perlof-predict --model perlof_model --annotations my_variants.parquet --output scores.parquet
```

`perlof_model/` is the bundle, a directory that needs nothing else:

```
perlof_model/
  manifest.yaml        the annotation columns in order, the fill values of missing scores,
                       seeds, models, a checksum of every file
  routing.parquet      id, region, fold of the 89,344 training variants
  seed0/{fold0..fold4,full}.ckpt   ... seed3/
```

The checkpoints hold only the weights and the hyperparameters, in plain types: they load with
`torch.load(weights_only=True)`, which runs no pickled code. `perlof-predict` checks every file
against the manifest's checksums.

### Input

A parquet, csv or tsv file with one row per (variant, gene):

* `id` and `region` (the Ensembl gene id; null for a variant outside any gene);
* the model's 47 annotation columns, raw (not scaled), listed in `manifest.yaml`. A missing score
  can be **null**: it gets the value the annotation pipeline fills in and its `<score>_is_na` flag
  is set, so the flag columns can be left out (`manifest.yaml`, `missing_values`). Consequence
  columns (`consequence_*`) a file lacks are 0. Any other column a file lacks is an error that names
  it.
* Rows that are not coding are scored, with a warning that counts them; `--coding-only` drops
  them.

| annotations | source |
|---|---|
| `consequence_*` (17), `loftee_hc`, `loftee_lc`, `is_insertion`, `is_deletion`, `variant_length` | VEP 113 with LOFTEE |
| `loftee2_relaxed`, `loftee2_strict` | LOFTEE 2 |
| `am_pathogenicity` | AlphaMissense |
| `cpt1_llr`, `esmc_llr`, `vesm3b` | CPT-1, ESM-C, VESM-3B |
| `pangolin_score`, `absplice2_max` | Pangolin, AbSplice2 |
| `gpn_score`, `gpn-star-hg38-{v100,p243,m447}-200m` | GPN-MSA, GPN-Star |
| `nmdetective_ai`, `nmdetective_bplus` | NMDetective-AI, NMDetective-B+ |
| `relative_cds_position`, `next_in_frame_relative`, `ted_domain`, `low_complexity_domain`, `plddt_ordered` | transcript and protein position, TED domains, low-complexity regions, AlphaFold pLDDT |

`utils/annotation` (a Snakemake pipeline) computes them for a table of variants
(`variant_metadata.parquet`) and writes them, missing scores filled and flagged, as
`vep_annotations_processed_cadd_fill_na.parquet`, which `perlof-predict` reads as it is. Its README
says where to get the external score files.

### Output

`id`, `region`, `score`, and how it was scored:

| column | |
|---|---|
| `model` | which model of each seed scored the variant: `fold0` … `fold4` or `full` |
| `is_training_row` | the (id, region) is a training variant |
| `in_training_gene` | the gene is a training gene |
| `id_in_training_data` | the id is a training variant, of this gene or another |

### Routing

The model is cross-fitted: `fold<k>` was trained on the genes outside fold k, `full` on all 246
training genes. A variant of a training gene is scored by the fold model that held out that gene
(also for its variants that were not training rows); a variant of another gene whose id is a
training variant by a fold model that held out that id; every other variant by `full`. So no
variant is scored by a model that was trained on it, and the scores of training genes are
comparable to everyone else's. Routing is always on; the bundle ships all 24 models it needs (4 seeds × 5 folds + full).

### From Python

```python
from perlof.release import load_bundle, score

bundle = load_bundle("perlof_model")      # once; on the GPU if there is one
scores = score(bundle, annotations)       # a polars DataFrame / LazyFrame or a file path
```

## Making a bundle

```bash
python scripts/export_release.py --ensemble /path/to/experiments/perlof_final/config.yaml --output perlof_model
```

It takes the checkpoints and the routing table of the ensemble's members (`ensemble_of`) and the
fill values from their training table. Every slimmed checkpoint is checked to score exactly as its
original. On the CPU, `perlof-predict` and `scripts/sumstats_crossfit.py --apply` give the same
scores up to float32 rounding (≤ 2.4e-7 on the 460,617 Genebass variants).
