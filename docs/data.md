# Data

Training uses the Genebass extract `ukbbgym_genebass_all_20260824.parquet`: one row
per (variant, trait), with the single-variant effect estimate, its standard error, and
the variant annotations the model reads. Its path is set by `anngeno_file` +
`annotation_file` in the config.

!!! warning "Data stays out of the repository"
    `.gitignore` excludes `*.parquet`, checkpoints and wandb logs, and the `nbstripout`
    pre-commit hook strips notebook outputs. Keep it that way: the outputs can contain
    UK Biobank data.

## Columns used

| Column | Role |
|---|---|
| `id`, `region` | variant id, gene (`region` becomes `gene_id`) |
| `phenotype` | trait |
| `mean_pheno_value` | $\hat\beta$, the target (`sumstats.target_col`) |
| `SE` | its standard error (`sumstats.se_col`); weights are $w_k = 1/\mathrm{SE}_k^2$ |
| `AC_proxy` | per-trait allele count, variant filter and trait scale |
| `pval_fdr` | gene-level FDR, picks one trait per gene; must be constant within (gene, trait) |
| `loftee_hc` | pLoF flag for the calibration anchor (`sumstats.plof_col`) |
| `is_cross_gene_beta` | rows whose estimate comes from another gene, excluded |
| `rare_variant_annotations` | model inputs |

## What the data says (checked against the parquet)

From `implement_sumstat_training.ipynb`:

* `mean_pheno_value` **is** $\hat\beta$ and `SE` is its standard error: recomputing
  $2\Phi(-|\beta/SE|)$ reproduces `Pvalue` to 5e-15.
* `mean_pheno_value_dircor` $=$ `mean_pheno_value` $\times$ `loftee_corr_dir`, exactly.
  We use the **raw** $\hat\beta$ and let the calibration anchor $\beta_{1,j}$ carry the
  sign, which is what the method specifies; `_dircor` is the same thing with
  $|\beta_{1,j}|$.
* `AC` and `AC_proxy` are both derived from `AF` (the SAIGE output) in
  `ukbgym_sumstats/genebass_sumstats/utils/create_master_table.ipynb`; neither is a SAIGE
  column. They differ only in the allele number the AF is multiplied back up by:
  `AC = (AF * 2*394841).cast(Int32)` uses a fixed cohort-wide AN, while
  `AC_proxy = AF * 2 * n_cases` uses the trait's own non-missing sample count
  (`n_cases` spans 320,418–394,375 across the 99 traits). NB `.cast()` **truncates**, so
  `AC` undercounts by up to a full allele (mean 0.146) — which is why `AC_proxy` is
  almost always the larger of the two, and why `AC == 1` does not cleanly select
  singletons. `AC_proxy` is the faithful per-trait count.
* Hence $\text{SE}^2 \approx \sigma_t^2/(2 n_{\text{cases}} \text{AF}) =
  \sigma_t^2/\text{AC\_proxy}$ for rare variants, so
  $\sigma_t^2 = \mathrm{median}_k(\text{AC\_proxy}_k \cdot \text{SE}_k^2)$ estimates
  the trait's residual variance (0.35–0.98 across the 99 traits) — the per-trait scale,
  see `_trait_scale`. A *median*, because the product is not exactly constant: it steps
  with allele count by ~0.6%, SAIGE estimating its variance ratio in MAC bins. Using
  `AC` instead moves $s_t$ by at most 0.03%.
* Neither column carries homozygote information (both are pure functions of `AF`), so the
  "rescale homozygous carriers by two" correction is **not** applied.
* `is_cross_gene_beta` is True on exactly the 9268 rows where `appv_region != region`
  (the effect estimate comes from a different gene) — excluded.
* `pval_fdr`, `n_variants` and `loftee_corr_dir` are constant within (gene, trait), and
  `max(pval_fdr) = 0.0496`: **the table is already FDR-filtered at 0.05**, so the 2063
  gene–trait pairs are the seed pairs. Nothing to select but one trait per gene.
* The numeric annotation columns have no nulls.
