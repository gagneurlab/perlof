# Shared modules

Imported by the notebooks (each puts this folder on `sys.path`), not run on their own, except
`deeprvat_benchmarks.py`, which also runs the whole benchmark suite as a script.

| module | contents |
|---|---|
| `paper_style.py` | the look of every figure: `theme_pub` / `theme_paper`, sizes (`mm`, column widths), score colours and labels (from `configs/benchmarks.yaml`), `BesideRatio` / `StackRatio` (compositions with relative panel sizes), `save_figure` (pdf, png, svg), `assemble_figure`; `DATA_DIR` and `OUTPUT_DIR` (`analysis/paper_figures/{data,output}`) |
| `calibration_plots.py` | the calibration estimator (`pooled_ratio`, `coarse_bin_calibration`) and the calibration plots |
| `paper_panels.py` | one function per paper panel, drawn from the panel's table in `DATA_DIR` |
| `deeprvat_benchmarks.py` | the benchmark suite: loading, per-unit metrics, plots (`python deeprvat_benchmarks.py --help`) |
| `deeprvat_scoring.py` | held-out DeepRVAT / PERLoF scores via `scripts/sumstats_crossfit.py --apply` |

Dependencies: `calibration_plots` and `paper_panels` import `paper_style`; `paper_style`
imports neither.
