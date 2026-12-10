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

## TODO: comparator scores of all coding SNVs (replaces add_competitor_scores.py)

Fig 2b (`analysis/benchmarks/ukbbgym/ukbbgym_binary_traits.ipynb`) reads
`annotation/coding_snvs_gencode47/coding_snvs_competitor_scores.parquet`, made by
`utils/precompute_coding_SNVs/add_competitor_scores.py`, which is in no git commit (cluster only).
Every paper benchmark is SNV-only and uses the coding stratum, so one comparator table on the
catalog's coding SNVs could serve all of them, keyed (id, region) like the catalog.

1. [ ] Copy `add_competitor_scores.py` from the cluster into the repo as it is (the reference
       for step 4), and note which columns and null handling it has.
2. [ ] Comparator target, coding rows only: a run-config switch (e.g. `comparator_rows: coding`)
       that makes `step1c_snv_rows` keep the coding SNV rows (`perlof.release.CODING_COLUMNS`;
       ~104M of the exonic run's 554M rows), so the genome-wide sources are joined only there.
3. [ ] Run `comparators` in the exonic run's directory (`exonic_snvs_gencode47`, `skip_vep: True`,
       its `partition_rows`; step-2 outputs already there are reused) ->
       `comparators_cadd_fill_na.parquet`.
4. [ ] Compare with `coding_snvs_competitor_scores.parquet`: same rows, same values per score.
       The pipeline fills missing scores (fill value + `_is_na`), the notebook drops nulls of the
       score (`drop_nulls('score')`): for rho the comparator rows with `<score>_is_na == 1` must
       be dropped too, or the fill decided per score.
5. [ ] Notebook: read the comparator table instead; `consequence_missense_variant` comes from the
       catalog (the comparator table has no consequence columns); the semi-join on the catalog's
       coding rows stays the coding filter. Then delete `add_competitor_scores.py`.
6. [ ] Optional, same table for the other benchmarks (UKBBGym quantitative, ClinVar, ProteinGym):
       join it on (id, region) instead of the ukbbgym tables' own scores. Check first on the
       cluster how many benchmark rows find their (id, region) in the catalog (GENCODE 47 / VEP
       113 genes vs the tables' own; ProteinGym ids without `chr`).

## TODO: indel scoring setup

Goal: score indels (and other non-SNVs) with the released model without our cluster. SNVs come
from the shared catalog (`utils/precompute_coding_SNVs`, every model input for all coding SNVs);
indels are not in it. Planned: retrieve only the indel-relevant annotations (no quantitative
scores), fill the quantitative scores as missing, and score with `perlof-predict`.

What an indel needs (inputs of `configs/genebass_sumstats.yaml`):

| inputs | source for indels |
|---|---|
| consequence_*, loftee_hc / loftee_lc, variant_length, is_insertion / is_deletion, relative_cds_position, next_in_frame_relative | VEP + step 1 (public: VEP 113 cache, LOFTEE, GENCODE FASTA / GTF; no CADD / SpliceAI plugin needed) |
| plddt_ordered | AlphaFold v6 + UniProt idmap (both downloaded) |
| **ted_domain, low_complexity_domain** | **our tables, no download**: `ted_file` (filtered_human_TED_entries.txt, a filtered TED export), `lc_file` (Cascarina 2021 Supp. Table S3), mapped to genes by `ginfo_file` (biomart gene info); `mobi_db_file` is read by the same step but not a model input |
| pangolin_score, absplice2_max, gpn-star-hg38-m447-200m, nmdetective_*, cpt1_llr, esmc_llr, vesm3b | SNV-only precomputed scores: always missing for indels -> fill value + `_is_na` = 1, exactly as in training |

Open points:

- [ ] The TED / low-complexity tables: write how they were made (filter of the TED export, which
      Cascarina table) as a script with public sources, or ship the two small tables with the
      model bundle. `prepare_protein_domains` also requires `mobi_db_file`: make it optional
      there, since MobiDB is not a model input.
- [ ] A target `perlof_indels` (or `indels_only: true`) in the Snakefile: rows with ref or alt
      longer than 1 base; tools `protein_domains` and `plddt` only (none of the SNV-only score
      sources); VEP without the CADD / SpliceAI plugins (already optional).
- [ ] The quantitative inputs must exist as null columns: `fill_nulls` skips absent columns, and
      `perlof.release.fill_annotations` refuses absent non-consequence inputs, while
      `fill_missing` (the bundle's fill values) fills nulls and sets the flags. Either the
      target adds them as null, or `perlof-predict` adds absent flagged inputs as null.
- [ ] Then `perlof-predict --annotations <indel table>`; check against the training table's
      indel rows (same inputs, same scores).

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
DEST=${PERLOF_DATA}/project/g2p_shared_data_not_protected/annotation_data/nmdetective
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
DEST=${PERLOF_DATA}/project/g2p_shared_data_not_protected/annotation_data/genebayes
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

Until 2026-12 these scores were added afterwards by patch scripts that rewrote the finished
benchmark tables on `${PERLOF_DATA}/project` in place (`analysis/benchmarks/add_revel_popeve.py`,
`add_misfit.py`, `rovher/extract_rovher.py` + `add_rovher.py`; in the git history). The tables
on `${PERLOF_DATA}/project` are still those patched ones until the pipeline is rerun on them.


## Open: check on the cluster

The split into the `perlof` and `comparators` targets and the step-2k tools are tested only on
synthetic data (functions; steps 3-5 of both targets on synthetic sources) and with Snakemake dry
runs (both targets, extra_tools, partitioned mode). Before relying on them:

- [ ] The `perlof` target on one finished run (e.g. Genebass, `skip_vep: True` and a copy of its
      `tmp/`): the PERLoF columns are identical to the current table's, row for row.
- [ ] The benchmarks still read single tables with PERLoF inputs and comparators together
      (`configs/perlof_benchmarks.yaml` paths, from ukbbgym). Run `comparators` on the benchmark
      variants (`benchmark_vars_v1`) and join it on (id, region) in `analysis/_shared/benchmarks.py`
      (check each table's id format: ProteinGym's ids have no `chr`).
- [ ] The download rules: run `download_all` once into an empty run directory (outside our paths)
      and check every file against our copy (size / md5 where it should be the same file; the VEP
      cache and plugins by a small `perlof` run with `vep.conda_env` set). Only the s_het,
      UTRannotator and NMDetective-B+ downloads were run (locally); the others only dry-run.
- [ ] The cluster scripts that ran the old layout pass `config/local.yaml` and the run config with
      `--configfile` (the Snakefile no longer reads `./annotation_config.yaml`), and the run
      configs on `${PERLOF_DATA}/project` have no `tools` / `annotation_columns` any more.

- [ ] The four `input_files` paths exist and the headers match: REVEL `chr, grch38_pos, ref, alt,
      REVEL, Ensembl_transcriptid`; popEVE VCF `INFO popEVE=`; MisFit `Chrom, Pos, Ref, Alt, GeneID,
      MisFit_D, MisFit_S`; RovHer one column each matching `snp|^id$|variant` and `rovher` (the log of
      `step2_rovher` prints the columns it picked and the median).
- [ ] Rerun the pipeline on one benchmark set (e.g. ClinVar) and compare `revel_score`, `popeve`,
      `misfit_d`, `misfit_s`, `rovher` and their `_is_na` counts per (id, region) with the patched
      table on `${PERLOF_DATA}/project`. Expected differences:
  - REVEL maps transcripts to genes with the pipeline's `gtf_path` (GENCODE 40); the patch
    script used GENCODE 47, so a few retired / new transcripts may fall back differently.
  - RovHer's fill is now the dataset's minimum (`min`); the patch script used the minimum over the
    whole release (it printed it as "fill value"). If they differ, put that value into
    `annotation_specs.rovher` instead of `min`, so all benchmark sets get the same fill.
- [ ] Memory and runtime of `step2_revel` and `step2_misfit` (they scan the genome-wide files) on
      the large runs, the exonic SNVs with `partition_rows` in particular.
- [ ] The Genebass master table (`genebass_master` of `configs/perlof_benchmarks.yaml`) is built
      outside this pipeline (ukbbgym) and was patched with MisFit and RovHer by the old scripts.
      Check how it is rebuilt now, so it does not lose these columns.
- [ ] Rerun the pipeline on every benchmark set of `configs/perlof_benchmarks.yaml`, then rerun
      `perlof_benchmarks_data.ipynb`; afterwards the `*_before_revel_popeve`, `*_before_misfit` and
      `*_before_rovher` copies on `${PERLOF_DATA}/project` can go.
