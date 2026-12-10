# Benchmarks

PERLoF against the variant scores of `configs/benchmarks.yaml`, on the benchmark tables of
`configs/perlof_benchmarks.yaml` (UKBBGym on the Genebass master table, ProteinGym, ClinVar; from the
Hugging Face dataset `gagneurlab/ukbbgym`). 
Comparators that are not PERLoF inputs, come from the annotation pipeline
(`utils/annotation`, `comparators` target).

| notebook | what |
|---|---|
| `extract_benchmark_variants.ipynb` | the benchmark variant sets, as input for the annotation pipeline |
| `perlof_benchmarks_data.ipynb` → `perlof_benchmarks_figure.ipynb` | the benchmarks of PERLoF and every score and the figure notebook draws Fig. 1e, 1f, 2c and the benchmark supplement from it |
| `ukbbgym/ukbbgym_binary_traits.ipynb` | Fig. 2b: UKBBGym on Genebass binary traits (Spearman ρ with the SAIGE per-variant effect). Reads the Genebass tables of `utils/genebass` |
