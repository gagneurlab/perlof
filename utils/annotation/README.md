# Annotation pipeline

## Two targets

One workflow (`Snakefile`, rules in `rules/`) with two targets that share VEP (steps 0-1) and the
score sources (step 2):

| target | rows | output in `annotation_dir` | tools (fixed in the Snakefile) |
|---|---|---|---|
| `perlof` (default) | every variant | `vep_annotations_processed_cadd_fill_na.parquet`: keys, VEP metadata (consequences, LOFTEE, gnomAD AF, ...) and every PERLoF input (`perlof_columns`) | `PERLOF_TOOLS`: absplice2, gpn_star, protein_domains, cpt1, esmc, vesm3b, plddt, nmdetective |
| `comparators` | SNVs only | `comparators_cadd_fill_na.parquet`: keys and the benchmark comparators (`comparator_columns`), no consequence columns | `COMPARATOR_TOOLS`: alphamissense, absplice2, gpn_msa, gpn_star, alphagenome_avi, alphagenome_splicing, abexp, loftee2, revel, popeve, misfit, rovher; plus the run's `extra_tools` |

Join the two on (`id`, `region`). The comparators are SNV-only because every benchmark they enter
(UKBBGym, ProteinGym, ClinVar) is. `extra_tools` (promoter_ai, pai3, encode, genebayes_shet, cadd,
vesm, vesm3, cactus241, phastcons470) are neither PERLoF inputs nor paper comparators; they go into
the comparator table (`extra_columns`). The old `tools` list is gone: a config with it is refused.

| file | what |
|---|---|
| `config/default.yaml` | loaded by the Snakefile: tool settings, fill values (`annotation_specs`), the columns of both tables, and the inputs' paths under `resources/` (relative to the run directory) |
| `config/local.yaml` | our paths on `${PERLOF_DATA}/...`; overrides `default.yaml` key by key |
| `config/run_example.yaml` | a run config: `annotation_dir`, `gene_filters`, `n_samples`, `extra_tools`, ... |

```bash
A=utils/annotation   # from the repo root, or the path of your checkout's utils/annotation
snakemake -s $A/Snakefile --configfile $A/config/local.yaml run.yaml --cores 8               # perlof
snakemake -s $A/Snakefile --configfile $A/config/local.yaml run.yaml --cores 8 comparators
```

The Snakefile no longer reads `annotation_config.yaml` from the working directory: pass the run
config with `--configfile` (after `local.yaml`). Without `local.yaml` every input is read from
`resources/`, where the public ones are downloaded (`rules/download.smk`).

## Inputs: downloaded, manual, computed

With `config/default.yaml` alone every input is read from `resources/` in the run directory. The
public ones have a download rule (`rules/download.smk`; `snakemake ... download_all` fetches them
all, otherwise each comes when a rule needs it). The others must be put there by hand.

| | downloaded (URL in `rules/download.smk`) | by hand |
|---|---|---|
| **VEP** | VEP 113 cache (~25 GB) and VEP_plugins `release/113`, LOFTEE (`grch38`) and its GRCh38 data, UTRannotator; CADD v1.7 for the CADD plugin only if `vep.cadd_snv` / `cadd_indel` are set (~87 GB) | VEP 113 itself (`vep` on PATH, or `vep.conda_env`); SpliceAI precomputed scores (Illumina login; optional, `spliceai_delta_score` only) |
| **PERLoF inputs** | GENCODE 40 FASTA and GTF, VESM_3B (Hugging Face), AlphaFold v6 human proteome (pLDDT), NMDetective AI / B+ | **AbSplice2 + Pangolin** (`absp_dir`, our model_27 precomputed scores), **GPN-Star** (`gpn_star_dir`, calibrated LLRs as written by annotate_AGavi_GPNstar.ipynb), **CPT-1** (`cpt1_dir`, `uniprot_map_file`), protein domains (`ginfo_file`, `mobi_db_file`, `ted_file` filtered TED, `lc_file` Cascarina 2021 table S3), `blosum62_file`; **ESM-C** (`esmc_file`) is computed (utils/esmc) |
| **comparators** | AlphaMissense, REVEL v1.3, MisFit v1.5 (Zenodo 15230898), RovHer (Zenodo 21908110) | GPN-MSA scores, AlphaGenome AVI and splicing (restricted), AbExp, LOFTEE-2 (gnomAD v4 paper, Supp. Dataset 1), popEVE (our UKB-subset VCF) |
| **extra tools** | GeneBayes s_het, VESM++ / VESM3, Cactus 241-way phyloP, phastCons 470-way, ENCODE cCREs | PromoterAI, PrimateAI-3D, CADD's whole-genome table (`cadd_file`) |

So the PERLoF target cannot yet be run from public sources alone: the bold inputs are our own
builds or copies. They are small enough (except AbSplice2) to share with the catalog on Zenodo.

# External data

How to obtain score files that are not produced by the pipeline itself.
Paths are set in `config/local.yaml` (ours) or `config/default.yaml` (`resources/`) under
`input_files`.

## NMDetective (`nmdetective` tool)

Precomputed NMD efficiency predictions for every stop-gain SNV along the
longest transcript of each gene, from NMDetective-AI and the rule-based
NMDetective-B+.

- Paper: <https://www.biorxiv.org/content/10.64898/2026.03.24.714003v1>
- Files: <https://github.com/Vejni/NMDetectiveAI/tree/main/manuscript/predictions>

### Download

```bash
DEST=$PERLOF_DATA/external/nmdetective
URL=https://github.com/Vejni/NMDetectiveAI/raw/main/manuscript/predictions
mkdir -p $DEST
for model in NMDetectiveAI NMDetectiveBPlus; do
    curl -fsSL --retry 5 -o $DEST/${model}_stopgain_predictions.bed.gz \
        $URL/${model}_stopgain_predictions.bed.gz
done
```

Only the `.bed.gz` files are used; the `.bw.gz` BigWigs in the same folder
are not needed. Then point `input_files.nmdetective_files` at them:

```yaml
nmdetective_files:
  nmdetective_ai:    <DEST>/NMDetectiveAI_stopgain_predictions.bed.gz
  nmdetective_bplus: <DEST>/NMDetectiveBPlus_stopgain_predictions.bed.gz
```

Each key becomes an output column; drop one to skip that model.

### Format

hg38, one row per codon and stop codon (~4.2M rows per file):

```
#chrom chromStart chromEnd name            ... strand ... prediction geneName transcriptId      aaPosition refCodon mutCodon
chr17  7669614    7669617  TP53:TCA392TAA  ... -      ... -0.5921    TP53     ENST00000269305.8 392        TCA      TAA
```

`chromStart`/`chromEnd` span the codon (0-based, half-open); `refCodon` and
`mutCodon` are in transcript orientation and differ in exactly one base.
`step2_nmdetective` (`prepare_nmdetective` in `annotation_functions.py`)
converts each row to a genomic SNV (1-based, + strand ref/alt), maps the
transcript to its gene through the GTF (`gtf_path`), and matches the
dataset's variants on `(chrom, pos, ref, alt, gene)`.

### Scores
`prediction` is -log2(mutant / wild-type allele expression), rescaled so
that **-0.5 = complete NMD escape** and **+0.5 = full NMD**. It is not
strictly bounded:

| column              | min   | median | max  |
|---------------------|-------|--------|------|
| `nmdetective_ai`    | -1.04 | 0.25   | 1.14 |
| `nmdetective_bplus` | -0.50 | 0.51   | 0.53 |


## GeneBayes s_het (`genebayes_shet` tool)

Per-gene selection against heterozygous LoF variants (s_het), estimated with
GeneBayes from gnomAD LoF counts plus gene features.

- Paper: Zeng et al. 2024 Nat Genet, <https://doi.org/10.1038/s41588-024-01820-9>
- Code: <https://github.com/tkzeng/GeneBayes>
- Files: <https://doi.org/10.5281/zenodo.7939767> (latest version: record 10403680)

### Download

```bash
DEST=$PERLOF_DATA/external/genebayes
mkdir -p $DEST
curl -fsSL --retry 5 -o $DEST/s_het_estimates.genebayes.tsv \
    https://zenodo.org/api/records/10403680/files/s_het_estimates.genebayes.tsv/content
```


### Format and scores

One row per gene (19,071 genes, unversioned Ensembl ids in `ensg`):

```
ensg             hgnc        chrom obs_lof exp_lof prior_mean post_mean   post_lower_95 post_upper_95
ENSG00000198488  HGNC:24141  chr11 12      8.9777  0.00199673 6.46629e-05 7.16256e-06   0.000178049
```

The merge in `merge_all_pre_cadd` joins on `gene`, so every variant of a
gene gets the same value. `post_mean` is the s_het estimate; the CI
columns show how uncertain it is (wide for short genes with few expected
LoFs).

| column          | min     | median  | max   |
|-----------------|---------|---------|-------|
| `post_mean`     | 6.5e-05 | 0.0090  | 0.88  |
| `post_lower_95` | 9.7e-15 | 0.0014  | 0.57  |
| `post_upper_95` | 1.8e-04 | 0.0218  | 1     |


## Benchmark comparators: REVEL, popEVE, MisFit, RovHer (step 2k)

Scores the benchmarks compare PERLoF with; they are not PERLoF inputs, so they are in the
`comparators` target only. Tools `revel`, `popeve`, `misfit`, `rovher` (rules `step2_revel` …
`step2_rovher`, functions `prepare_revel` … in `annotation_functions.py`), files under
`input_files`, fill values under `annotation_specs`.
Each tool writes only the variants it rates; `fill_nulls` gives the others the least
deleterious value and `<col>_is_na` = 1.

| tool | file (`input_files`) | joined on | column(s) | fill |
|---|---|---|---|---|
| `revel` | `revel_file`: REVEL v1.3 with transcript ids (csv) | (variant, gene): transcripts → genes via `gtf_path`, max per gene; if none maps, max over all the variant's transcripts | `revel_score` | 0 |
| `popeve` | `popeve_file`: popEVE v1.1, GRCh38 VCF (`INFO popEVE=`) | variant | `popeve` | 2.521 |
| `misfit` | `misfit_file`: `MisFit_V1.5_SNV.txt.gz` (Zhao et al. 2025, zenodo 15230898) | (variant, gene), own gene only | `misfit_d`, `misfit_s` | 0 |
| `rovher` | `rovher_file`: RovHer release (Pang et al. 2026, zenodo 21908110), tab-separated | variant | `rovher`, as 1 − FDR when the file's median is > 0.5 | `min` |
