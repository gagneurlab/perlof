# Data

Training reads one file, the **training table**: one row per (variant, gene-trait unit).
`scripts/build_training_table.py` builds it from three Genebass-derived inputs, following the
recipe in the `data` section of `configs/genebass_sumstats.yaml`, which is also the record of how it
was made:

```bash
python scripts/build_training_table.py --output training_table.parquet
```

`training_table` in `configs/genebass_sumstats.yaml` points at the result. The released model's
table has the AC 1 variants of 278 gene-trait units of 259 genes.

!!! warning "Data stays out of the repository"
    `.gitignore` excludes `*.parquet`, checkpoints and wandb logs, and the `nbstripout`
    pre-commit hook strips notebook outputs. Keep it that way: the outputs can contain
    UK Biobank data.

## Inputs

| Recipe key | Content | Columns read |
|---|---|---|
| `sumstats_file` | Genebass single-variant results, one row per (variant, trait) | `id`, `region`, `phenocode`, `mean_pheno_value` ($\hat\beta$), `SE`, `AC_proxy`, `Pvalue_Burden` |
| `annotation_file` | the variant annotations, one row per (variant, gene) | `id`, `region`, the 47 `annotations` |
| `mask_pairs_file` | Genebass gene-trait burden results per mask | `region`, `phenocode`, `annotation` (the mask), `Pvalue_Burden` |

## What the recipe keeps

* variants with AC 1 (`AC_proxy` rounded, `max_allele_count`), a positive SE and a finite effect,
  in gene-trait pairs with a burden P ≤ `gene_pval_threshold` (6.7e-7);
* per gene, the most significant trait of each burden mask in `masks` (pLoF, missense|LC), so a
  gene can enter once with the trait its pLoF burden found and once with the one its missense
  burden found; a gene significant for neither keeps its most significant trait. Each such
  gene-trait pair is a **unit**;
* units with a pLoF anchor: at least `min_plof_variants` LOFTEE HC variants and
  $|\beta_1| \ge$ `min_abs_beta1`; and at least `min_variants_per_gene` variants;
* not the 477 `units_to_exclude`: round 29 of the model search kept only units with a precise
  LOFTEE HC effect (AC 2-20 $|z| \ge 3$), the pLoF-only ones subsampled to the number of the others.

## The training table

| Column | Content |
|---|---|
| `id`, `region` | the variant and its gene |
| `unit` | the gene-trait unit, `<gene>\|<phenocode>` |
| `phenotype`, `Pvalue` | the unit's trait and burden P (they order the folds and the val split) |
| `beta`, `SE` | the variant's effect and its SE, in trait SDs |
| `w` | $1/\mathrm{SE}^2$, the variant's weight in the loss |
| `beta1` | the unit's pLoF anchor, the $w$-weighted mean `beta` of its LOFTEE HC variants |
| `fold` | the gene's cross-fitting fold, 0-4: within each trait, the genes ranked by burden P go to the folds in turn |
| the annotations | the model's inputs, raw (unscaled), in the model's order |

The model's annotations are exactly the columns after `fold` (`annotation_columns`).

## Notes on the Genebass columns

* `mean_pheno_value` **is** $\hat\beta$ and `SE` is its standard error: $2\Phi(-|\beta/SE|)$
  reproduces `Pvalue` to 5e-15. The raw $\hat\beta$ is used, and the anchor $\beta_{1,j}$ carries
  the sign, as the method specifies.
* `AC_proxy` $= \mathrm{AF} \cdot 2 n_{\text{cases}}$, the per-trait allele count (`AC`, from a
  fixed cohort-wide AN and truncated, undercounts by up to one allele). Hence
  $\mathrm{SE}^2 \approx \sigma_t^2/\mathrm{AC\_proxy}$ for rare variants, and
  $\sigma_t = \sqrt{\mathrm{median}_k(\mathrm{AC\_proxy}_k \cdot \mathrm{SE}_k^2)}$ estimates the
  trait's residual SD (`trait_scale` in `build_training_table.py`). Dividing `beta` and `SE` by it
  makes every trait's loss term dimensionless. A *median*, because the product steps with allele
  count by ~0.6% (SAIGE estimates its variance ratio in MAC bins).
* Neither column carries homozygote information (both are functions of AF), so homozygous
  carriers are not rescaled.
