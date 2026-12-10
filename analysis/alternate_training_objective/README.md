# Alternate training objectives

Is PERLoF's training objective the better one? The same model (features and architecture) is
trained on two other objectives, AVI's (rare vs common gnomAD variants) and CADD's (simulated vs
human-derived variants), and benchmarked against PERLoF (Fig. 2d). The training, scoring and
benchmarking are in `scripts/alternate_training_objective/` (see its README: steps 1 to 3).

| notebook | what |
|---|---|
| `alternate_training_objective_data.ipynb` | step 4: collects step 3's outputs (under `$PERLOF_DATA/alternate_training_objective/`) into `analysis/data/alternate_training_objective/` |
| `alternate_training_objective_figure.ipynb` | step 5: the figure (Fig. 2d), from that export only |
