# Score monotonicity

`monotonicity_behaviour.ipynb`: how the PERLoF score responds when one input score is varied
and everything else about the variant stays fixed (model `p16_rawema_ens8`). `PerLoFModel` is
monotone in every observed score by construction (see `src/deeprvat2_sumstats/models/perlof.py`);
the notebook looks at what the construction does not guarantee: the learned sign of each score,
how much PERLoF moves over a score's observed range per context (sensitivity heatmap, response
curves), a joint sweep of the GPN scores, and an exact monotonicity check per ensemble member.

Runs on the cluster (reads the experiments in `${PERLOF_DATA}/project/.../experiments/perlof_search`).
Run it from this folder, so that it finds `src/`.
