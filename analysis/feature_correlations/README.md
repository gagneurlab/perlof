# Feature correlations

How PERLoF depends on its inputs.

`score_monotonicity.ipynb` (cluster: reads the experiments in `${PERLOF_DATA}/project/.../experiments/perlof_search`):
how PERLoF changes when one input is moved from its lowest to its highest observed value, with
everything else about the variant fixed (model `p29_permask_balanced_hcz3_ens4`). The same number
of variants per (consequence context, input), where the input is observed. p29 adds an
unconstrained part φ_free to the monotone core, so it is not monotone by construction; the
notebook measures how far it departs: the share of non-monotone curves and how much of the
movement goes the wrong way, per context and score, response curves, the free context features,
a joint sweep of the GPN scores and the sign of the gradient at the observed values.
Runs in a few minutes on CPU; run it from this folder.

`score_curves.ipynb` (cluster): the response curves alone, per variant class one figure with a
panel per score group (AlphaMissense / CPT-1 / VESM-3B / ESM-C; Pangolin / AbSplice2; GPN-MSA and
the three GPN-Star models): the mean PERLoF over the variants with its 95% CI against the score's
quantile, oriented from benign to damaging.
