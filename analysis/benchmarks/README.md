# Benchmarks

PERLoF against the variant scores of `configs/benchmarks.yaml`, on the benchmark tables of
`configs/perlof_benchmarks.yaml` (UKBBGym on the Genebass master table, ProteinGym, ClinVar; from the
Hugging Face dataset `gagneurlab/ukbbgym`). Coding variants only. Run each notebook from this folder.

| notebook | what |
|---|---|
| `perlof_benchmarks_data.ipynb` | scores the benchmark variants with PERLoF and writes the per-unit results to `analysis/data/perlof_benchmarks_<PERLOF>/` |
| `perlof_benchmarks_figure.ipynb` | Fig. 1e, 1f, 2c and the score legends from that export; assembles Fig. 2 |
| `ukbbgym_binary_traits.ipynb` | Fig. 2b: UKBBGym on Genebass binary traits; caches its per-pair ρ in `analysis/data/ukbbgym_binary_<PERLOF>/` |
| `extract_benchmark_variants.ipynb` | the ProteinGym and ClinVar variants as input of the annotation pipeline (comparator scores) |
