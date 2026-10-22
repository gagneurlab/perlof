# Gene constraint

Do PERLoF and the other scores rate variants of constrained genes (high GeneBayes s_het)
differently from those of tolerant genes, within a consequence class? PERLoF should not, by
design.

Run order:

1. `gene_constraint_bias.ipynb` (cluster): all possible coding SNVs, per gene the mean score
   per class against s_het; writes `analysis/paper_figures/data/constraint_gene_means.parquet`.
2. `gene_constraint_data.ipynb`: from those gene means, the tables of the figure
   (`fig_constraint_genes`, `fig_constraint_rho`) in `analysis/paper_figures/data/`.
3. `gene_constraint_figure.ipynb` (anywhere): `fig_constraint` (box by s_het decile, scatter),
   saved to `analysis/paper_figures/output/`. Its box panel is panel a of the Solve-RD figure.
