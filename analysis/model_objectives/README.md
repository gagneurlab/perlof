# Model objectives: is PERLoF's training objective the better one?

PERLoF is trained to predict a variant's phenotypic effect as a fraction of its gene's pLoF effect
(Genebass summary statistics). Here the same model, with the same features and architecture, is
trained on other objectives, so that a difference in the benchmarks can only come from the
objective:

| objective | labels | folder |
|---|---|---|
| AVI (AlphaGenome Atlas) | rare (FAF95_GRPMAX < 0.001) vs common gnomAD v4.1 genome variants | `avi/` |
| CADD v1.7 | simulated vs human-derived variants | `cadd/` |

**What is shared** (`binary_objective.py`, `train_binary.py`): everything that turns annotations into
the score is `PerlofModel`'s, read from `configs/genebass_sumstats.yaml` (the 58 annotations of its
training table and `model`), with PERLoF p29's score signs. The arm configs override only what the objective
changes: the score is a log-odds trained with binary cross-entropy, there are no genes (no anchors,
no anchor penalty), and the learning-rate schedule.

## AVI arms

AVI's objective and training strategy (medRxiv 10.64898/2026.09.16.26363192, Methods), on the coding
variants (`cds_regions.bed`: CDS and stop codons ±100 bp):

- labels from gnomAD v4.1 genomes `fafmax_faf95_max`: 1 if < 0.001 (or too few carriers for a FAF),
  0 if in [0.001, 0.999); PASS variants with AC > 0;
- training on chromosomes 1, 4, 7, 8, 10, 13, 15, validation on 2, 5, 11, 14, 17, 20, 22, X;
- 10 resampled training sets (`a_d0` … `a_d9`), each balanced within the 96 trinucleotide contexts
  (SNVs) and per indel length (≤ 10 bp);
- linear warm-up over 75 steps, then the learning rate × 0.99 every 300 steps; checkpoint on validation
  AUPRC, stop after 150 epochs without improvement.

One change: AVI selects checkpoints on benchmark AUPRC (TraitGym, SGE). Here the validation AUPRC is
on the objective's own labels (the validation chromosomes), so that no benchmark is used for training.

| arm | config | training variants per resample |
|---|---|---|
| A: all genes | `avi/avi_coding.yaml` | 623k |
| B: PERLoF's 246 training genes (control) | `avi/avi_genes246.yaml` | 14.5k |

### Run

```bash
# 1. AVI's labels for the coding regions, from the gnomAD v4.1 genome VCFs over HTTPS (needs pysam)
python avi/fetch_gnomad_faf.py --out FAF_DIR
# 2. the training table: labels, splits, resamples and the 58 PERLoF annotations
python avi/make_avi_labels.py --faf-dir FAF_DIR --annotations GNOMAD_ANNOTATIONS.parquet --out avi_training.parquet
# 3. one model per resample and seed: one model ...
python train_binary.py train --config avi/avi_coding.yaml --dataset 0 --seed 0 --exp-dir EXP_DIR
#    ... or the sweep of both arms (10 resamples x SEEDS seeds each), 16 models at a time on one GPU
sbatch avi/train_avi.sbatch avi/avi_coding.yaml EXP_A avi/avi_genes246.yaml EXP_B
# 4. scores of a trained model
python train_binary.py score --model-dir EXP_DIR/d0_s0 --annotation-file ANNOTATIONS.parquet \
    --model-name avi_coding --output SCORES.parquet
```

`GNOMAD_ANNOTATIONS.parquet` is the gnomAD v4.1 table processed by `utils/annotation` (one row per
variant and gene, `fill_na`). Each run writes `EXP_DIR/d{dataset}_s{seed}/` with `best_model.ckpt`,
`logs/metrics.csv` and `summary.yaml` (the best validation AUPRC and its epoch).

## CADD arms

CADD v1.7's objective: simulated (label 1, proxy-deleterious) vs human-derived (label 0,
proxy-neutral) variants, CADD's GRCh38 training set (14,011,296 SNVs and ~1.69M indels per class;
https://kircherlab.bihealth.org/download/CADD-development/v1.7/training_data/GRCh38/), with CADD's
loss: the binary cross-entropy of the log-odds, every variant weighted the same, without CADD's L2.
CADD fits a linear model with L-BFGS, which has no counterpart here, so the optimisation is the AVI
arms' (batch 1024, warm-up 75 steps, lr × 0.99 every 300 steps, patience 150 epochs); between the
AVI and the CADD arms only the objective differs. The checkpoint is the epoch with the lowest
validation loss (`val_bce`, CADD's objective).

- One annotation row per variant (CADD trains on one line per variant): the row of CADD's own gene,
  else the most severe consequence. The 79,186 variants that are in both CADD classes enter twice,
  once per label, as in CADD's training matrix.
- Validation: 10% of the genes outside PERLoF's 246 training genes, and for variants without a gene
  10% of the 1-Mb blocks (seed 0). Arm C trains on all coding variants of PERLoF's genes and is
  validated on arm B's set, as the AVI arms.

| arm | config | training variants | validation |
|---|---|---|---|
| A: exactly CADD's data (genome-wide) | `cadd/cadd_all.yaml` | 28.2M | 3.15M (`val_all`) |
| B: CADD's coding variants (`cds_regions.bed`) | `cadd/cadd_coding.yaml` | 677k | 74.6k (`val_coding`) |
| C: B within PERLoF's 246 training genes (control) | `cadd/cadd_genes246.yaml` | 17.2k | 74.6k (`val_coding`) |

Arms B and C use exactly PERLoF's 58 features. Arm A adds the 12 VEP consequence columns of the
non-coding variants (`extra_annotations`: UTR, upstream / downstream, intergenic, non-coding
transcript, ...), and its epoch is 600 random batches (about an epoch of AVI's arm A), since one pass
over 28M variants would be 27,000 steps.

### Run

```bash
# 1. the CADD training tables (download from the link above) -> the annotation pipeline's input
python cadd/cadd_variants.py --cadd-dir CADD_DIR --out-dir ANNOTATION_DIR
# 2. annotate them: utils/annotation with cadd/cadd_annotation_config.yaml (see its header)
# 3. the training table: labels, one row per variant, splits, the features
python cadd/make_cadd_labels.py --labels ANNOTATION_DIR/cadd_labels.parquet \
    --annotations ANNOTATION_DIR/vep_annotations_processed_cadd_fill_na.parquet --out cadd_training.parquet
# 4. one model ...
python train_binary.py train --config cadd/cadd_coding.yaml --dataset 0 --seed 0 --exp-dir EXP_DIR
#    ... or the sweep of the three arms, 4 seeds each, on two GPUs (B and C together, A alone)
bash cadd/submit_cadd.sh
```

**Control without the genomic language models** (`cadd/cadd_{coding,genes246}_nogpn.yaml`,
`bash cadd/submit_cadd_nogpn.sh`): arms B and C without GPN-MSA and the three GPN-Star models. CADD's
human-derived variants have the human (derived) allele as REF and the ancestral allele as ALT, i.e.
they are reversions to the primate consensus; GPN scores the ALT allele against the alignment and
separates the two classes almost by itself (GPN-Star p243 alone: AUROC 0.954 on arm B's validation
set, 0.967 within synonymous variants; CADD v1.7's raw score: 0.742 and 0.648). The control measures
how much of the CADD-objective models rests on that. Its features differ from PERLoF's, so it is not
the main comparison.

## perlof_leakyt arms

The coding arms with the released model's features and architecture (`*_leakyt*.yaml`: `base_config`
is the perlof_leakyt experiment, so its 47 annotations, with LOFTEE HC/LC and of the GPN scores only
GPN-Star M, its `model` with leaky tanh, and its 6 score signs). The control arms are restricted to
perlof_leakyt's own 259 training genes instead of PERLoF p29's 246:

| arm | config | training variants |
|---|---|---|
| AVI A: all genes | `avi/avi_coding_leakyt.yaml` | 623k per resample |
| AVI B: perlof_leakyt's genes (81 of them on AVI's training chromosomes) | `avi/avi_leakyt_genes.yaml` | 14.7k per resample |
| CADD B: all genes | `cadd/cadd_coding_leakyt.yaml` | 677k |
| CADD C: perlof_leakyt's genes (253 with CADD coding variants, none in validation) | `cadd/cadd_leakyt_genes.yaml` | 17.7k |
| CADD A: all of CADD's training variants (genome-wide; + the 12 non-coding consequence columns of `cadd_all.yaml`) | `cadd/cadd_all_leakyt.yaml` | 28.2M |

The training tables are the AVI and CADD tables with the columns of the new arms (`add_gene_arm.py`:
the rules of `b_d{k}` / `train_genes246` with the other genes; it checks that it rebuilds those):

```bash
G=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/perlof_leakyt/training_table.parquet
O=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective
python add_gene_arm.py avi --table $O/avi/avi_training.parquet --out $O/avi/avi_training_leakyt.parquet --genes-from $G --name leakyt
python add_gene_arm.py cadd --table $O/cadd/cadd_training.parquet --out $O/cadd/cadd_training_leakyt.parquet --genes-from $G --name leakyt
bash submit_leakyt.sh   # 3 GPU jobs: AVI A, AVI B (16 models at a time each), CADD B + C (8)
```

Runs go to `model_objective/{avi,cadd}/experiments/<arm>/`.

CADD arm A with perlof_leakyt's features (`train_all` / `val_all` of `cadd_training_leakyt.parquet`), 4 seeds on one GPU
started 10 min apart as in `submit_cadd.sh`:

```bash
D=~/projects/perlof/analysis/model_objectives/cadd
EXP=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective/cadd/experiments
PARALLEL=4 STAGGER=600 sbatch --chdir "$EXP" --output "$EXP/cadd_sweep_%j.out" "$D/train_cadd.sbatch" \
    "$D/cadd_all_leakyt.yaml" "$EXP/cadd_all_leakyt"
```
