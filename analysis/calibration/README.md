# Calibration

Is a variant's effect the PERLoF fraction of its gene's pLoF effect?
β̂(variant) = PERLoF × β(pLoF of the gene). All three notebooks run on the cluster (they read
`${PERLOF_DATA}/project`); figures go to `figures/`, paper panel tables to `analysis/paper_figures/data/`.

| notebook | traits | paper figures |
|---|---|---|
| `plof_scaling_effect_calibration.ipynb` | quantitative (Genebass) | `fig_calibration_main`, the calibration supplement (anchors, leave-one-out, intercepts) |
| `plof_scaling_slimv2.ipynb` | quantitative (Genebass) | tables of fig 1b, 1d and supp. S1 (quantitative), S2a–c, S3a–e |
| `disease_calibration_genebass.ipynb` | binary (Genebass), log odds scale | tables of fig 2b and supp. S1 (disease) |
| `zanti_brca/` | breast cancer, BRCA1 / BRCA2 (Zanti et al. 2025) | tables of fig 2c, 2d and supp. S7; `fig_brca`; see its README |

`plof_scaling_effect_calibration.ipynb` is the reference for the other figures:
`drug_targets/` and `perlof_atlas/` follow its style, and `drug_targets/export_bundle_p29.py`
reuses its tables. Older versions (`plof_scaling.ipynb`, `plof_scaling_slim.ipynb`,
`plof_scaling_effect_calibration_unweighted.ipynb`) are in the git history.
