# Burdens & benchmarking

`deeprvat2_sumstats.run_burdens` (installed as `deeprvat2-sumstats-burdens`) takes a
trained model through to association testing input:

| Subcommand | Does |
|---|---|
| `vep` | score every variant of an annotation parquet with a trained model |
| `burdens` | aggregate variant scores to gene burdens for one (model, threshold) |
| `bgen` | write a burden table as a BGEN pseudovariant file for REGENIE |
| `allele-counts` | count carriers per (region, btype, trait) for one phenotype file |
| `merge-allele-counts` | concatenate per-phenotype allele-count parquets |

`deeprvat2-sumstats-burdens <subcommand> --help` lists the arguments; the module
docstring has worked examples.

## Scoring variants from Python

`cmd_vep` can return the scores instead of writing them:

```python
from types import SimpleNamespace

from deeprvat2_sumstats.run_burdens import cmd_vep

scores = cmd_vep(
    SimpleNamespace(
        model_dir="/path/to/experiments/sumstats_run_1/AC_proxy_1",
        model_name="sumstat_trained",
        annotation_file="/path/to/annotations.parquet",
        model_type="DeepSet",
        return_only=True,
    )
)  # polars frame: id, region, sumstat_trained
```

## Benchmarks

The comparisons against the WES-trained model live in
`analysis/training_sweeps/compare_to_wes_models.ipynb`:

* variant-score correlation, coding vs non-coding variants;
* gene-burden correlation;
* number of significant gene–trait associations (REGENIE, FDR-BY < 0.05) per burden
  type, and which associations each model gains or misses.
