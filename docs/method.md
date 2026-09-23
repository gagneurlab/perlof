<!-- Companion section to 2_model.tex: training DeepRVAT2 from single-variant
association summary statistics instead of individual-level phenotypes. -->

# Training from Single-Variant Summary Statistics

The gene impairment module $f$ and the shared variant network $\varphi$ are unchanged (Section 1). What changes is the supervision signal: instead of pairing each individual $i$ with a corrected phenotype $\tilde{y}_i$, we pair each *variant* $k$ with the marginal effect estimate $\hat{\beta}_{k,t}$ obtained from a single-variant association test against trait $t$ in an external cohort (here, Genebass; 394,841 UK Biobank exomes, 1,233 quantitative traits). No individual-level genotypes or phenotypes are required.

## Equivalence of the Supervision Signal

Let $\mathbf{g}_k \in \{0,1,2\}^{N}$ be the genotype vector of variant $k$ in a cohort of $N$ individuals and let $y$ denote the covariate-corrected trait. The ordinary least squares effect estimate is

$$ \hat{\beta}_{k} = \frac{\mathrm{cov}(\mathbf{g}_k, y)}{\mathrm{var}(\mathbf{g}_k)}. $$

**Heterozygous carriers.** If variant $k$ is carried in the heterozygous state by a set $C_k$ of $m = |C_k|$ individuals, then

$$ \hat{\beta}_{k} = \frac{\bar{y}_{C_k} - \bar{y}}{1 - m/N} \;\approx\; \bar{y}_{C_k} - \bar{y}, \qquad \bar{y}_{C_k} = \frac{1}{m}\sum_{i \in C_k} y_i . $$

For a singleton ($m = 1$) this reduces to $\hat{\beta}_k \approx y_c - \bar{y}$: the summary statistic *is* the centred phenotype of the single carrier.

**Homozygous carriers.** If variant $k$ is carried by a single individual $c$ in the homozygous state ($g_{c} = 2$, sample count $1$, allele count $2$), then

$$ \hat{\beta}_{k} \;\approx\; \tfrac{1}{2}\,(y_c - \bar{y}), $$

since summary statistics are reported per allele. Such variants must therefore be rescaled by a factor of two before use as targets.

**Consequence.** Under the sample-count-1 training regime, every training instance has $V_{ij} = \{\mathbf{x}_{k}\}$ and hence $z_{ij} = s_{k} = \varphi(\mathbf{x}_k)$. The individual-level objective evaluated on these instances and the summary-statistic objective defined below are therefore the same objective on the same instances, not an approximation of one another.

## Weighted Per-Variant Objective

Restricting to singletons discards signal and retains the noisiest targets. The general case is recovered by inverse-variance weighting. For a linear model, $\mathrm{Var}(\hat{\beta}_k) = \sigma^2 / \sum_i (g_{i,k} - \bar{g}_k)^2$, and

$$
\sum_{i \in C_k} \big(y_i - \beta_1 \varphi(\mathbf{x}_k)\big)^2
= \underbrace{\sum_{i \in C_k} \big(y_i - \bar{y}_{C_k}\big)^2}_{\text{independent of } \theta_\varphi,\,\beta}
\;+\; m\,\big(\hat{\beta}_k - \beta_1 \varphi(\mathbf{x}_k)\big)^2 .
$$

Weighting each variant by $w_k = 1/\widehat{\mathrm{SE}}_k^{2}$ thus reproduces the individual-level loss over single-variant carriers exactly, up to an additive constant. (Under heterozygous-only carriage $w_k \propto \mathrm{AC}_k$; the general form is required once homozygotes are present.)

Let $\mathcal{K}_j$ be the set of rare variants in gene $j$ passing the MAF filter, and $t(j)$ the trait assigned to gene $j$. The objective is

$$
\text{Prediction: } \hat{\beta}^{\,\text{pred}}_{k,j} = \beta_{1,j}\, \varphi(\mathbf{x}_k;\, \theta_{\varphi})
$$

$$
\text{Loss: } \min_{\theta_{\varphi}}\; \mathcal{L}_{\text{SumStat}} = \frac{1}{G}\sum_{j=1}^{G} \frac{1}{W_j}\sum_{k \in \mathcal{K}_j} w_k \left(\hat{\beta}_{k,\,t(j)} - \hat{\beta}^{\,\text{pred}}_{k,j}\right)^2 ,
\qquad W_j = \sum_{k \in \mathcal{K}_j} w_k .
$$

**Intercept.** The intercept $\beta_{0,j}$ is fixed to zero. Marginal effect estimates are defined relative to non-carriers, so the baseline is absorbed into the target definition and no explicit non-carrier term is required.

**Per-gene normalisation.** In the individual-level objective, the $\approx N$ non-carriers of gene $j$ contribute $(\tilde{y}_i - \beta_{0,j})^2$ and normalise every gene identically. Under per-variant supervision a gene contributes in proportion to its rare-variant count, upweighting long genes. The factor $1/W_j$ restores comparable per-gene weighting.

**Calibration anchor.** As in the individual-level model, $\beta_{1,j}$ is fixed rather than learned, so that one unit of $f$ corresponds to the average pLoF effect in gene $j$. It is estimated as the inverse-variance-weighted mean effect over high-confidence pLoF variants in the gene:

$$ \beta_{1,j} = \frac{\sum_{k \in \mathcal{K}_j^{\text{pLoF}}} w_k\, \hat{\beta}_{k,\,t(j)}}{\sum_{k \in \mathcal{K}_j^{\text{pLoF}}} w_k}. $$

The interpretability property of the score is therefore preserved without individual-level data. Because $\beta_{1,j}$ and the targets are on the same scale, any per-trait scale factor cancels within a gene; it does not cancel across traits in the pooled loss, so targets are standardised per trait.

# Caveats and Limitations

## Statistical Mismatches

**Covariate correction.** Published summary statistics carry the covariate model of the originating analysis, not ours. Genebass effect estimates were obtained with SAIGE under a mixed model with a genetic relatedness matrix over related individuals, adjusting for age, sex, age$^2$, age $\times$ sex and 10 genetic PCs, and *without* polygenic risk score correction. Our individual-level targets $\tilde{y}_i$ are additionally residualised on a PRS and use 20 PCs. Summary-statistic targets therefore retain polygenic background that individual-level targets do not. For seed genes whose trait has a strong common-variant component this inflates target variance and may bias $\varphi$ toward annotations correlated with regions of elevated polygenic signal.

**Score-based estimates.** SAIGE reports effect sizes derived from score statistics ($\hat{\beta} = S/V$) under a null mixed model rather than from ordinary least squares. For ultra-rare variants these coincide to good approximation, being proportional to the carriers' null-model residuals, but the identity above is exact only in the OLS case.

**Multi-variant individuals.** Individuals carrying two or more rare variants in the same gene contribute no training signal, and the derivation above assumes carriers of variant $k$ share no other variant in gene $j$. In exomes, where an individual carries on the order of $10^{-2}$ rare variants per gene, the affected fraction is small outside exceptionally long genes. The assumption degrades in non-coding windows, where multiple rare variants per individual per region are common.

**Ascertainment of the summary statistics.** The derivation assumes an unfiltered set of association results. Selecting variants on significance, or using only results exposed through a browser interface, introduces winner's curse and renders the targets biased. Full unfiltered result tables must be used, and the minimum allele-count threshold applied by the resource must be verified.

## Data and Pipeline Mismatches

**Variant set alignment.** Genebass is built on the 2022 UK Biobank exome call set (GRCh38) with its own quality control, which does not align exactly with our WGS call set. Attrition on joining should be quantified and checked for non-randomness with respect to annotation category, in particular for indels and variants in low-complexity regions.

**Effect allele orientation.** The reference/alternate versus minor allele convention for reported effect sizes has changed across SAIGE versions and must be confirmed for the release used; sign errors are silent and would be absorbed as noise by $\varphi$.

**Binary traits.** Effect estimates for ultra-rare variants under saddlepoint approximation are unstable and are excluded; training uses quantitative traits only.

## Scope

**Coding regions only.** Exome-based summary statistics provide no supervision for the non-coding and regulatory variant classes that motivate the genome-wide extension of the model. Summary-statistic training is therefore a scaling strategy for the coding component; the non-coding component continues to require individual-level whole-genome data.

**Sample overlap and evaluation.** The individuals underlying the summary statistics overlap those used for evaluation. Because cross-validation folds are defined over genes with non-overlapping variant sets, no test-fold phenotype enters the test statistic other than through its $O(1/N)$ contribution to $\varphi$ via training-fold genes, which is also true of the individual-level model. Person-level holdout is not constructible from summary statistics, so any evaluation design requiring it must instead hold out at the trait or cohort level.

## Intended Gain

Applied to the same cohort and the same gene–trait pairs, this procedure is a lossy re-encoding of data already available, and reproducing the individual-level model serves as a control rather than a result. The gain is that supervision is no longer bounded by cohorts with individual-level access: seed pairs can be drawn from the full set of quantitative traits in a summary-statistic resource under the same FDR criterion, and the same procedure applies to any cohort publishing variant-level association results, including across ancestries and biobanks.
