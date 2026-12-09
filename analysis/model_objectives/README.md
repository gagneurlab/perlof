# Model objectives

Is PERLoF's training objective the better one? PERLoF is trained to predict a variant's phenotypic
effect as a fraction of its gene's pLoF effect (Genebass summary statistics). Here the released model,
perlof_leakyt, with the same features and architecture, is trained on two other objectives, so that a
difference in the benchmarks can only come from the objective:

| objective | labels | arms |
|---|---|---|
| AVI (AlphaGenome Atlas) | rare (FAF95_GRPMAX < 0.001) vs common gnomAD v4.1 genome variants | all genes; perlof_leakyt's 259 training genes (control) |
| CADD v1.7 | simulated (proxy-deleterious) vs human-derived (proxy-neutral) variants | all genes; perlof_leakyt's 259 training genes (control) |

All four arms train on coding variants only, with PERLoF's definition (`perlof.release.is_coding`: a
coding consequence or a LOFTEE call), the one the benchmarks and the released scores use. Each arm's
ensemble is benchmarked against perlof_leakyt on UKBBGym, ProteinGym, ClinVar and the variance
explained of UKBBGym's singletons (`../_shared/benchmarks.py`), on the variants of the paper's
figures: coding, ProteinGym missense (as Fig. 2c; `STRATA` in `eval_objectives.py`).

## Layout

| file | what |
|---|---|
| `build_tables.sbatch` | step 1: the AVI and CADD training tables (CPU job) |
| `submit_leakyt.sh` | step 2: submits the training sweeps of the four arms (three GPU jobs) |
| `score_and_eval.sbatch` | step 3: ensembles, benchmark scores, benchmarks (GPU job) |
| `model_objectives_data.ipynb` | step 4, cluster: collects step 3's outputs into `analysis/data/model_objectives_leakyt/` |
| `model_objectives_figure.ipynb` | step 5, anywhere: the figure (Fig. 2d) from the export |
| `avi/`, `cadd/` | per objective: the label builders (`make_*_labels.py`), the arm configs (`*_leakyt*.yaml`), the sweep job (`train_*.sbatch`), and the one-off input builders |
| `add_gene_arm.py` | adds the perlof_leakyt-gene control arm to a training table |
| `train_binary.py`, `binary_objective.py` | trains one model on a binary objective (`perlof_binary`: PERLoF's model, a log-odds score, binary cross-entropy) |
| `select_ensemble.py`, `score_benchmarks.py`, `eval_objectives.py` | ensemble selection, scoring of the benchmark sets, benchmarks (per-unit values and means with CIs) |
| `dev/` | planning notes (local only, `.gitignore`) |

The data live in `${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective/` (`$O` below).

## Run

From the repo root, in the env with polars, torch and perlof (`sbatch` jobs inherit it). Each step
checks that the previous one is done.

```bash
sbatch analysis/model_objectives/build_tables.sbatch      # 1. tables (< 30 min, 256 GB)
bash   analysis/model_objectives/submit_leakyt.sh         # 2. training: 3 GPU jobs (DRY_RUN=1 to print them)
sbatch analysis/model_objectives/score_and_eval.sbatch    # 3. after the training jobs
# 4. model_objectives_data.ipynb (cluster), 5. model_objectives_figure.ipynb (anywhere)
```

Job logs: `$O/objectives_{tables,eval}_<jobid>.out`, the sweeps' in `$O/{avi,cadd}/experiments/`. The
sweep jobs (`train_*.sbatch`) skip finished runs, so resubmitting resumes; `build_tables.sbatch` refuses
to run while trained runs of the current tables exist (move them away to retrain from scratch).
`train_*.sbatch` use `$PYTHON` if set, else a portable venv if it exists, else `python`.

**Inputs, built once** (already in `$O`; only to rebuild from scratch):

- AVI labels: `python avi/fetch_gnomad_faf.py --out $O/avi/gnomad_faf` (gnomAD v4.1 genome VCFs over
  HTTPS, needs pysam; only the regions of `cds_regions.bed`, CDS ±100 bp, a superset of the coding
  variants);
- AVI features: the gnomAD v4.1 annotation of `utils/annotation`, `make_avi_labels.py --annotations`;
- CADD: CADD's GRCh38 training set
  (https://kircherlab.bihealth.org/download/CADD-development/v1.7/training_data/GRCh38/), turned into
  the annotation pipeline's input by `cadd/cadd_variants.py`, then annotated by `utils/annotation` with
  `cadd/cadd_annotation_config.yaml` (see its header), into `$O/cadd/annotation/`.

## Outputs

| path | what |
|---|---|
| `$O/avi/avi_training_leakyt.parquet`, `$O/cadd/cadd_training_leakyt.parquet` | the training tables (labels, splits, resamples, features) |
| `$O/{avi,cadd}/experiments/<arm>/d<resample>_s<seed>/` | one run: `best_model.ckpt`, `summary.yaml`, `logs/metrics.csv` |
| `$O/eval_leakyt_coding/<arm>/` | the ensemble (`ensemble.yaml`) and its scores of the benchmark sets (`benchmark_scores/`) |
| `$O/eval_leakyt_coding/bench_{avi,cadd}/` | the benchmarks: per unit (`{all,unseen}/<benchmark>.parquet`) and `summary.parquet` |
| `analysis/data/model_objectives_leakyt/` | the data notebook's tables: `bench.parquet` (the figure's), `arms.parquet`, `units_<benchmark>.parquet`, `meta.json` |

Subset `unseen` leaves out the benchmark variants at positions of the objective's training or
validation variants, so it differs between the AVI and the CADD evaluation; the figure uses `all`.

## The arms

**Shared** (`binary_objective.py`, `train_binary.py`): every config's `base_config` is the
perlof_leakyt experiment, so its 47 annotations, its `model` (leaky tanh) and its 6 score signs. The
arm configs override only what the objective changes: the score is a log-odds trained with binary
cross-entropy, there are no genes (no anchors, no anchor penalty), the learning-rate schedule (AVI's:
linear warm-up over 75 steps, then × 0.99 every 300 steps; lr 1e-3, weight decay 0.01) and batch size
1024. There is no hyperparameter search for the arms. The training tables carry PERLoF p29's 58
annotations (`--feature-table`), a superset of perlof_leakyt's 47.

**Coding rows.** The annotation has one row per variant and gene; each objective trains on one row per
variant: among the variant's coding rows, the one of CADD's own gene (CADD) or else the most severe
consequence (VEP order), ties broken by gene id. Variants without a coding row are left out.

### AVI

AVI's objective and training strategy (medRxiv 10.64898/2026.09.16.26363192, Methods):

- labels from gnomAD v4.1 genomes `fafmax_faf95_max`: 1 if < 0.001 (or too few carriers for a FAF),
  0 if in [0.001, 0.999); PASS variants with AC > 0;
- training on chromosomes 1, 4, 7, 8, 10, 13, 15, validation on 2, 5, 11, 14, 17, 20, 22, X;
- 10 resampled training sets, each balanced within the 96 trinucleotide contexts (SNVs) and per indel
  length (≤ 10 bp); 5 seeds each;
- checkpoint on validation AUPRC, stop after 150 epochs without improvement; the ensemble is the six
  best runs by validation AUPRC, one per resample, averaged as logits.

One change: AVI selects checkpoints on benchmark AUPRC (TraitGym, SGE). Here the validation AUPRC is on
the objective's own labels (the validation chromosomes), so that no benchmark is used for training.

| arm | config | training variants per resample | validation |
|---|---|---|---|
| all genes | `avi/avi_coding_leakyt.yaml` | 213k | 234k (`val_balanced`) |
| perlof_leakyt's genes | `avi/avi_leakyt_genes.yaml` | 5.0k | 234k (`val_balanced`) |

### CADD

CADD v1.7's training set (14,011,296 SNVs and ~1.69M indels per class) with CADD's loss: the binary
cross-entropy of the log-odds, every variant weighted the same, without CADD's L2. CADD fits a linear
model with L-BFGS, which has no counterpart here, so the optimisation is the AVI arms'; between the AVI
and the CADD arms only the objective differs. Checkpoint on the lowest validation loss (`val_bce`); the
ensemble is all 4 seeds.

- Validation: 10% of the genes outside PERLoF p29's 246 training genes (seed 0). The control arm trains on all
  coding variants of perlof_leakyt's genes (none of them in validation) and is validated on the same
  set as the all-genes arm.
- The 79,186 variants that are in both CADD classes enter twice, once per label, as in CADD's training
  matrix.
- Caveat: CADD's human-derived variants have the derived allele as REF and the ancestral one as ALT, so
  the genomic language models (GPN-MSA, GPN-Star) separate the two classes almost by themselves
  (GPN-Star p243 alone: validation AUROC 0.954; CADD v1.7's raw score: 0.742).

| arm | config | training variants | validation |
|---|---|---|---|
| all genes | `cadd/cadd_coding_leakyt.yaml` | 281k | 31.1k (`val_coding`) |
| perlof_leakyt's genes | `cadd/cadd_leakyt_genes.yaml` | 7.9k | 31.1k (`val_coding`) |

**Genome-wide arm (trained, not evaluated):** `cadd/cadd_all_leakyt.yaml`, all of CADD's 28.2M training
variants (validation 3.15M, `val_all`), with the 12 non-coding VEP consequence columns as extra inputs;
an epoch is 600 random batches. Its rows are the table's `arm_a_row` (any consequence), so it does not
change when the coding arms' definition does. Trained with 4 seeds started 10 min apart (from the repo
root; not part of the pipeline above):

```bash
EXP=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective/cadd/experiments
D=$PWD/analysis/model_objectives/cadd  # absolute: the job runs in $EXP
PARALLEL=4 STAGGER=600 sbatch --chdir "$EXP" --output "$EXP/cadd_sweep_%j.out" \
    "$D/train_cadd.sbatch" "$D/cadd_all_leakyt.yaml" "$EXP/cadd_all_leakyt"
```
