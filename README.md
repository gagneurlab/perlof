# PERLoF 

<img src="assets/PERLoF_sticker.png" align="right" width="150" alt="PERLoF sticker">

PERLoF (Phenotypic Effect Relative to Loss-of-Function) scores a coding variant by the fraction of
its gene's loss-of-function effect that it carries.

The model (`PerlofModel`) is trained on single-variant summary statistics from Genebass rather than
on individual-level genotypes. For each gene-trait pair, a variant's effect is modelled as its
PERLoF score times the pLoF effect of its gene, and the model is fitted with an inverse-variance
weighted loss. Its inputs are 35 variant annotations (VEP consequences, LOFTEE, splicing, DNA and
protein language model scores, protein structure), and the score is monotone in the variant effect
scores among them.

PERLoF is trained for coding variants only; [What PERLoF scores](#what-perlof-scores) defines them.

## Install

With [uv](https://docs.astral.sh/uv/), from a clone of the repository:

```bash
uv sync --extra dev
```

This creates `.venv/` with the `perlof` package and two command-line tools: `perlof-predict` scores
variants with the released model, `perlof-score` with a single checkpoint. Run them with `uv run`
(for example `uv run perlof-predict --help`) or after `source .venv/bin/activate`. The notebooks in
`analysis/` need `--extra notebooks`, the annotation pipeline `--extra annotation`, and the Genebass
extraction `--extra genebass`. `uv.lock` pins every version; `uv sync --locked` installs exactly
those.

The notebooks assemble the paper figures with `cairosvg`, which needs the system cairo library
(`apt install libcairo2`, `brew install cairo`). They use Arial or Helvetica if installed, else
DejaVu Sans, so the figures can differ slightly in their fonts.

## Score variants

| what | where |
|---|---|
| the model (bundle) | Hugging Face model [`slondhe/PERLoF`](https://huggingface.co/slondhe/PERLoF) |
| precomputed scores of all coding SNVs | Hugging Face dataset [`gagneurlab/PERLoF-scores`](https://huggingface.co/datasets/gagneurlab/PERLoF-scores), file `PERLoF_coding_SNVs_GENCODE47.parquet` (925 MB) |

- **SNVs:** looked up in the precomputed scores. An SNV that is not in the table is not a coding
  SNV of a protein-coding gene and has no score.
- **Indels:** annotated with the pipeline in `utils/annotation/`, then scored with the model.
- **Anything else** (MNVs, complex variants, chrM) is not scored.

`perlof-variant-scoring` does all of this for a list of variants:

```bash
perlof-variant-scoring --variants my_variants.vcf.gz --output scores.tsv
perlof-variant-scoring --variants my_variants.tsv --output scores.parquet --remote --fasta GRCh38.fa
```

The input is a VCF, or a tsv / csv / parquet with the columns `chrom`, `pos`, `ref`, `alt` and
optionally `gene_id`, on GRCh38. The precomputed scores are downloaded once (925 MB, into the
Hugging Face cache); `--remote` queries them over the network instead, which is faster for a few
variants. `--fasta` checks every REF against GRCh38. The model and the scores are pinned to fixed
Hugging Face revisions (`src/perlof/release.yaml`), so a score does not change between runs.

Indels are computed: the CLI runs the annotation pipeline (`utils/annotation/`, Snakemake) on them
in indel-only mode, scores its output with the model at the pinned revision, and caches the result
in `$XDG_CACHE_HOME/perlof/computed/`, so a second run only looks them up. This needs a checkout of
this repository with the `annotation` extra (`uv sync --extra annotation`) and VEP 113, installed from
`utils/annotation/vep/vep_v113_env.yml` and either activated or given by the full path of its
environment as `vep.conda_env` in a config passed with `--annotation-config` or named by `PERLOF_ANNOTATION_CONFIG` (see "Setting up VEP" in
`utils/annotation/README.md`). The pipeline downloads what it needs
once into `--resources-dir` (default `$XDG_CACHE_HOME/perlof/annotation`; the VEP cache alone is
~25 GB) and runs in `--work-dir`; `--cores`, `--profile` (a Snakemake workflow profile, e.g. for a
cluster) and `--snakemake-args` are passed to Snakemake. Without the pipeline, or with
`--no-compute`, indels are `pending`. As for SNVs, an indel is scored only for the genes of the
precomputed table (GENCODE 47 `protein_coding`, chr1–22, X, Y) it is coding for.

```bash
perlof-variant-scoring --variants my_indels.vcf.gz --output scores.tsv --cores 8 \
    --annotation-config vep.yaml   # vep: {conda_env: /full/path/to/envs/vep_v113}
```

Variants are normalised without a reference: `chr` prefix, upper case, multi-allelic records split,
extra shared bases trimmed. Indels must be left-aligned (`bcftools norm -f GRCh38.fa -m -any`): an
indel that can be shifted to the left is reported, not shifted.

The output has one row per (input variant, gene), in input order: the input and normalised
alleles, `variant_type`, `gene_id`, `perlof_score`, `status`, `reason`, `source` (the table that
answered), and the routing columns of `perlof-predict` (`model`, `is_training_row`,
`in_training_gene`, `id_in_training_data`); computed indels also have their VEP `consequence`.
A parquet output records the release, the revisions
and the perlof version in its metadata.

| `status` | `reason` | meaning |
|---|---|---|
| `scored` | | the PERLoF score of the (variant, gene) pair |
| `not_scored` | `not_coding` | not coding for any protein-coding gene (absent from the precomputed SNVs) |
| | `not_coding_for_gene` | coding, but not for the `gene_id` given |
| | `invalid_allele` | not A/C/G/T (symbolic, `*`, `-`), REF = ALT, or REF not GRCh38 (with `--fasta`) |
| | `unsupported_contig` | chrM, or not chr1–22, X, Y |
| | `mnv_or_complex` | MNVs and complex substitutions |
| | `indel_too_long` | more than 39 bp deleted or 41 bp inserted (the 99th percentile of the training indels) |
| | `not_left_normalised` | the indel can be shifted to the left: left-align it first |
| | `not_target_gene` | a computed indel, coding only for genes outside the target (not GENCODE 47 `protein_coding` on chr1–22, X, Y) |
| | `no_gene` | a computed indel of no gene (intergenic) |
| `pending` | `pending_annotation` | an indel that was not computed (`--no-compute`, or no annotation pipeline) |

### What PERLoF scores

PERLoF scores a variant **for a gene**: one score per (variant, gene) pair, and only for pairs where
the variant is coding for that gene:

- **genes:** the `protein_coding` genes of GENCODE 47 on chr1–22, X and Y (no chrM, no IG/TR genes);
- **coding:** the variant has a coding consequence on the transcript VEP 113 annotates for the gene
  (MANE Select, else the canonical one) or a LOFTEE high- or low-confidence pLoF call. Coding
  consequences are missense, synonymous, stop gained, stop or start lost, stop or start retained,
  frameshift, in-frame insertion or deletion, protein altering, coding sequence and incomplete
  terminal codon variants. `perlof.release.CODING_COLUMNS` lists them.

UTR, intronic and splice-region-only variants, variants of non-coding genes, MNVs and complex
variants are not scored. A variant that overlaps two genes has a score for each. Coordinates are
GRCh38.

### Look up precomputed scores in your own code

`PERLoF_coding_SNVs_GENCODE47.parquet` holds the score of every coding SNV (as defined above), one
row per (variant, gene), 103,752,807 rows. Its columns:

| column | type | meaning |
|---|---|---|
| `chrom` | categorical | `chr1` … `chr22`, `chrX`, `chrY` |
| `pos` | Int32 | 1-based GRCh38 position |
| `ref`, `alt` | string | reference and alternative base |
| `gene_id` | categorical | Ensembl gene id (GENCODE 47), unversioned |
| `perlof_score` | Float32 | the PERLoF score |

`chrom` and `gene_id` are categorical: cast them to strings before joining with your own table.
For many variants, download the file once (into the Hugging Face cache) and join:

```python
import polars as pl
from huggingface_hub import hf_hub_download

path = hf_hub_download("gagneurlab/PERLoF-scores", "PERLoF_coding_SNVs_GENCODE47.parquet", repo_type="dataset")
scores = pl.scan_parquet(path).with_columns(pl.col("chrom", "gene_id").cast(pl.String))

mine = pl.DataFrame({"chrom": ["chr17"], "pos": [43045713], "ref": ["A"], "alt": ["C"]},
                    schema_overrides={"pos": pl.Int32})
mine.lazy().join(scores, on=["chrom", "pos", "ref", "alt"], how="left").collect()
# chr17  43045713  A  C  ENSG00000012048  0.686513
```

For a few variants, query the file remotely instead; filtering by chromosome and position first
reads only the parts of the file that can hold them:

```python
SCORES = "hf://datasets/gagneurlab/PERLoF-scores/PERLoF_coding_SNVs_GENCODE47.parquet"
hits = (pl.scan_parquet(SCORES)
        .filter(pl.col("chrom").cast(pl.String).is_in(mine["chrom"].unique().implode()),
                pl.col("pos").is_in(mine["pos"].implode()))
        .with_columns(pl.col("chrom", "gene_id").cast(pl.String))
        .collect())
mine.join(hits, on=["chrom", "pos", "ref", "alt"], how="left")
```

Use `chr`-prefixed chromosome names and upper-case alleles. An SNV with no row is not coding for any
protein-coding gene; with `gene_id` in the join, a missing (variant, gene) pair is not coding for
that gene. `utils/precompute_coding_SNVs/` builds the table.

### Score with the model

Indels need the model itself. The released model is a directory, the bundle, that needs no
training data or config. `perlof-predict` and `load_bundle` download it from Hugging Face
([`slondhe/PERLoF`](https://huggingface.co/slondhe/PERLoF)) by default, once, into the Hugging Face
cache; `--model` takes another repo (`owner/name[@revision]`, a revision pins a version) or a local
directory:

```
perlof_model/
  manifest.yaml                      annotation columns in order, fill values, seeds, models, checksums
  routing.parquet                    id, region and gene fold of every training variant
  seed0/{fold0..fold4,full}.ckpt     ... seed3/
```

```bash
perlof-predict --annotations my_variants.parquet --output scores.parquet --coding-only
perlof-predict --model perlof_model --annotations my_variants.parquet --output scores.parquet   # a local bundle
```

or from Python:

```python
from perlof.release import load_bundle, score

bundle = load_bundle()   # the released model from Hugging Face, on the GPU if there is one
scores = score(bundle, "my_variants.parquet", coding_only=True)
```

The input is a parquet, csv or tsv file with one row per (variant, gene): `id`, `region` and the
model's raw (unscaled) annotation columns, listed in `manifest.yaml`. A missing annotation score can
be null: it is filled with the value the annotation pipeline uses and its `<score>_is_na` flag is
set, so the flag columns can be left out. Absent `consequence_*` columns are taken as 0; any other
absent column is an error. Rows that are not coding are scored with a warning, or dropped with
`--coding-only`.

`utils/annotation/` is the Snakemake pipeline that computes these annotations for a list of
variants. Its output, `vep_annotations_processed_cadd_fill_na.parquet`, can be passed to
`perlof-predict` as it is. Its `id` is `chrom:pos:ref:alt` (`chr`-prefixed, VCF-style, with the
anchor base for indels) and `region` is the Ensembl gene id. The output column `score` is the
`perlof_score` of the precomputed table. Give indels left-normalised (`bcftools norm -f GRCh38.fa`):
a training variant is recognised by its `id`, so another representation of it is scored as a new
variant.

### Held-out scores of training variants

The score is the mean over 4 seeds. Each seed has 6 models: `fold0` to `fold4`, each trained without
one fifth of the 259 training genes, and `full`, trained on all of them. Every variant is scored by a
model that did not train on it:

- a variant of a training gene by the fold model that held out that gene;
- a variant of another gene whose id is a training variant (of some other gene) by a fold model that
  held out that id;
- every other variant by `full`.

The bundle ships all 24 models and the routing is always on, so the scores of training genes can be
compared with those of every other gene. The precomputed scores are made the same way. Next to
`id`, `region` and `score`, the output says how each row was scored:

| column | meaning |
|---|---|
| `model` | the model that scored the row in each seed: `fold0` to `fold4`, or `full` |
| `is_training_row` | the (id, region) pair is a training variant |
| `in_training_gene` | the gene is a training gene |
| `id_in_training_data` | the id is a training variant, of this gene or another |

## Train

`configs/genebass_sumstats.yaml` describes the released model: how its training table is built
(`data`), the model, the training settings, the seed and the number of seeds. It is also the
template for a new experiment.

```bash
mkdir EXP_DIR && cp configs/genebass_sumstats.yaml EXP_DIR/config.yaml   # then edit it
scripts/sumstats_ensemble.sh EXP_DIR
```

`sumstats_ensemble.sh` builds the training table (`scripts/build_training_table.py`), submits one
SLURM GPU job per seed that trains its 6 models, and then writes the bundle to
`EXP_DIR/perlof_model` (`scripts/export_release.py`). A trained experiment directory can also score
variants directly, with the same routing:

```bash
python scripts/sumstats_crossfit.py --apply VARIANTS.parquet --exp-dir EXP_DIR \
    --config EXP_DIR/config.yaml --output OUT.parquet
```

## Data

The data are not part of the repository. Training tables, annotations, experiments, benchmark tables
and third-party inputs live under one data root: the environment variable `PERLOF_DATA`, or `data/`
in the repository if it is unset (`src/perlof/paths.py`). Configs refer to it as
`${PERLOF_DATA}/...`, scripts as `$PERLOF_DATA` and notebooks as `paper_style.DATA_ROOT`.
Third-party inputs go to `$PERLOF_DATA/external/`.

```bash
export PERLOF_DATA=/path/to/perlof_data
```

Where each input comes from, and what needs access:

| input (under `$PERLOF_DATA`) | source | access | used for |
|---|---|---|---|
| `external/genebass/variant_results.mt`, `results.mt` | Genebass, `gs://ukbb-exome-public/500k/results/` (Hail MatrixTables, ~1 TB) | public | training table, Fig. 1c, 2a, 2b (`utils/genebass/`) |
| `external/gencode/gencode.v29.annotation.gtf.gz` | [GENCODE 29](https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_29/gencode.v29.annotation.gtf.gz) (the genes of Genebass) | public | `utils/genebass/` |
| `annotation/reference/gencode.v47.annotation.gtf.gz` | GENCODE 47 (`utils/precompute_coding_SNVs/README.md`) | public | precomputed scores |
| `annotation/*/vep_annotations_processed_cadd_fill_na.parquet` | `utils/annotation/`: VEP 113, LOFTEE and public sources, plus AbSplice2/Pangolin, GPN-Star and ESM-C, which are put in place by hand or computed (`utils/annotation/README.md`) | public; ESM-C computed | every model input |
| `benchmark_data/`, `external/ukbbgym/` | UKBBGym, ProteinGym and ClinVar tables of the Hugging Face dataset `gagneurlab/ukbbgym` | public | benchmarks (`analysis/benchmarks/`) |
| `external/genebayes/s_het_estimates.genebayes.tsv` | GeneBayes s_het, [Zenodo 10403680](https://zenodo.org/records/10403680) | public | Fig. 2e–g |
| `experiments/perlof/` | the released model and its precomputed scores ([`slondhe/PERLoF`](https://huggingface.co/slondhe/PERLoF), [`gagneurlab/PERLoF-scores`](https://huggingface.co/datasets/gagneurlab/PERLoF-scores)) | public | every analysis |
| `alternate_training_objective/` | gnomAD v4.1 genomes, CADD v1.7 training set (`scripts/alternate_training_objective/README.md`) | public | Fig. 2d |
| Genomics England | causal variants of solved cases; analysed inside the Genomics England Research Environment | controlled | Fig. 2g (only an aggregate table leaves it) |
| Solve-RD | causal variants and genotypes of solved probands (`SOLVERD_CONFIG`) | controlled | Fig. 2g (only an aggregate table leaves it) |

No UK Biobank individual-level data is used: PERLoF is trained on Genebass's public summary
statistics. The figure notebooks need none of these inputs, only the tables in `analysis/data/`.
These tables are not in the repository: they are released with the paper on Zenodo (see
`analysis/README.md`).

## Repository layout

```
src/perlof/
  models/            PerlofModel and its base class
  sumstats_data.py   training table, gene splits, batches, annotation scaling
  train.py           training of one model
  release.py         the model bundle and perlof-predict
  scoring.py         scoring with one checkpoint (perlof-score)
  vep_benchmarks.py  benchmark metrics used by analysis/
scripts/             training table, cross-fitted training and scoring, seed ensembles, bundle
                     export, and the models trained on other objectives (alternate_training_objective/)
configs/             the released model's config and the benchmark configs
analysis/            analyses and paper figures (see analysis/README.md)
utils/               annotation pipeline, Genebass extraction, precomputed scores
tests/               tests on synthetic data
```

`sumstats_data.py`, `train.py` and `scoring.py` come from
[deeprvat2](https://github.com/ShubhankarLondhe/deeprvat2) and
[deeprvat2_analysis](https://github.com/HolEv/deeprvat2_analysis) with their git history;
`git log --follow <file>` shows it.

## Development

```bash
uv run pre-commit install
uv run pytest        # synthetic data, CPU only
```

## License

The source code is under the MIT license and the pre-trained models under CC BY-NC 4.0; see
[LICENSE](LICENSE).
