# Annotation pipeline

One Snakemake workflow (`Snakefile`, rules in `rules/`) with two targets that share VEP (steps 0-1) and the
score sources (step 2):

| target | rows | output in `annotation_dir` | tools (fixed in the Snakefile) |
|---|---|---|---|
| `perlof` (default) | every variant | `vep_annotations_processed_cadd_fill_na.parquet`: keys, VEP metadata (consequences, LOFTEE, gnomAD AF, ...) and every PERLoF input (`perlof_columns`) | `PERLOF_TOOLS`: absplice2, gpn_star, protein_domains, cpt1, esmc, vesm3b, plddt, nmdetective |
| `comparators` | SNVs only | `comparators_cadd_fill_na.parquet`: keys and the benchmark comparators (`comparator_columns`), no consequence columns | `COMPARATOR_TOOLS`: alphamissense, absplice2, gpn_msa, gpn_star, alphagenome_avi, alphagenome_splicing, abexp, loftee2, revel, popeve, misfit, rovher; plus the run's `extra_tools` |

Join the two on (`id`, `region`). The comparators are SNV-only because every benchmark they enter
(UKBBGym, ProteinGym, ClinVar) is. `extra_tools` (promoter_ai, pai3, encode, genebayes_shet, cadd,
vesm, vesm3, cactus241, phastcons470) are neither PERLoF inputs nor paper comparators; they go into
the comparator table (`extra_columns`).

| file | what |
|---|---|
| `config/default.yaml` | loaded by the Snakefile: tool settings, fill values (`annotation_specs`), the columns of both tables, and the inputs' paths under `resources/` (relative to the run directory) |
| `$PERLOF_ANNOTATION_CONFIG` | optional, not in the repository: a config of your own with the paths of inputs kept elsewhere than `resources/` (for example a lab's shared copies); loaded after `default.yaml`, overriding it key by key |
| `config/run_example.yaml` | a run config: `annotation_dir`, `gene_filters`, `n_samples`, `extra_tools`, ... |

```bash
A=utils/annotation   # from the repo root, or the path of your checkout's utils/annotation
snakemake -s $A/Snakefile --configfile run.yaml --cores 8               # perlof
snakemake -s $A/Snakefile --configfile run.yaml --cores 8 comparators
```

The run config (`--configfile`) overrides both `default.yaml` and `$PERLOF_ANNOTATION_CONFIG`. Paths
in either may use `${PERLOF_DATA}`, which is replaced by the data root.

## Inputs

With `config/default.yaml` alone every input is read from `resources/` in the run directory. The
public ones are downloaded by `rules/download.smk` (`snakemake ... download_all`, or each when a rule
needs it); the others must be put there by hand.

| | downloaded (URL in `rules/download.smk`) | by hand |
|---|---|---|
| **VEP** | VEP 113 cache (~25 GB) and VEP_plugins (`release/113`), LOFTEE (`grch38`) and its GRCh38 data, UTRannotator, each at a pinned commit; CADD v1.7 for the CADD plugin only if `vep.cadd_snv` / `cadd_indel` are set (~87 GB) | VEP 113 itself (see [Setting up VEP](#setting-up-vep)); SpliceAI precomputed scores (Illumina login; optional, `spliceai_delta_score` only) |
| **PERLoF inputs** | GENCODE 40 FASTA and GTF, VESM_3B (Hugging Face), AlphaFold v6 human proteome (pLDDT), NMDetective AI / B+, BLOSUM62 (NCBI), CPT-1 (Zenodo 8140323, three zips, 2.4 GB; the UniProt entry-name map `uniprot_map_file` is built from the UniProt idmapping); protein domains: `ginfo_file` (Ensembl 113 BioMart query: the genes of the canonical transcripts and their UniProtKB ids), `ted_file` (TED, Zenodo 13908086: the 19.9 GB domain summary, reduced to the reviewed (Swiss-Prot) human proteins; ~20 GB of free disk while it runs), `lc_file` (low-complexity domains, Table S3 of LCD-Composer, Cascarina & Ross 2021) | **AbSplice2 + Pangolin** (`absp_dir`: one `<gene>_max_preds.parquet` per gene with `pangolin_score` and `AbSplice2_max`, AbSplice2, SNVs only. [Zenodo 15998820](https://zenodo.org/records/15998820) (`AbSplice2_DNA_hg38_snvs.zip`, 27 GB) has the same scores as one `<gene>.tsv.gz` per gene: convert to parquet with `end` = `pos` and `AbSplice2_max` = the maximum over the 49 `AbSplice_DNA_<tissue>` columns), **GPN-Star** (`gpn_star_dir`: the files of the Hugging Face dataset `songlab/gpn-star-scores`, `data/<model>/llr/`); **ESM-C** (`esmc_file`) is computed (`esmc/`, needs a GPU) |
| **comparators** | AlphaMissense, REVEL v1.3, MisFit v1.5 (Zenodo 15230898), RovHer (Zenodo 21908110) | GPN-MSA scores, AlphaGenome AVI and splicing (restricted), AbExp, LOFTEE-2 (gnomAD v4 paper, Supp. Dataset 1), popEVE v1.1 (a VCF of the UK Biobank variants) |
| **extra tools** | GeneBayes s_het, VESM++ / VESM3, Cactus 241-way phyloP, phastCons 470-way, ENCODE cCREs | PromoterAI, PrimateAI-3D, CADD's whole-genome table (`cadd_file`) |

The PERLoF target cannot yet be run from public sources alone for SNVs: the bold inputs have no
download rule. AbSplice2 and GPN-Star are public but are put in place by hand (AbSplice2 also needs
the conversion above), and ESM-C is computed. For indels none of them is needed (indel-only mode).

The training table and the released scores were annotated with copies of these inputs kept outside
the repository, set with a config of that kind (`$PERLOF_ANNOTATION_CONFIG`); the sources and
versions are those in the table above.

### Versions of the downloads

Every download is fixed to one version: release-numbered files (GENCODE 40, Ensembl/VEP 113, the
Ensembl 113 BioMart archive, AlphaFold v6, CADD v1.7, REVEL v1.3, ENCODE `ENCFF420VPZ`), Zenodo
records (each record is one version), and, for sources kept on a branch, a commit: VEP_plugins,
LOFTEE, UTRannotator, NMDetective-AI and the VESM scores (constants at the top of
`rules/download.smk`). Changing a pin downloads again, since the commit is in the flag file's name.

UniProt is the exception: it serves only its current release (old ones only as the whole
knowledgebase). The list of reviewed human proteins (TED filter) and the human idmapping file are
therefore the release of the day of the download, which is recorded next to them
(`<ted_file>.uniprot_release`, `<idmapping>.uniprot_release`). Between releases a few proteins
change (a rebuild in December 2026 kept 39,481 TED domains where the training data had 39,504).
Not downloaded, so not pinned here: the GPN-Star scores (Hugging Face `songlab/gpn-star-scores`;
note its revision when copying them) and the ESM-C weights (`esmc/`, `ESMC.from_pretrained`, which
takes no revision).

### Setting up VEP

VEP itself is the one input that is installed, not downloaded: a conda environment with VEP 113, the
Perl modules LOFTEE needs, and tabix. Its version must match the cache and plugins the pipeline
downloads (release 113).

```bash
conda env create -f utils/annotation/vep/vep_v113_env.yml   # environment vep_v113
conda env list                                              # its full path, e.g. ~/miniforge3/envs/vep_v113
```

Then either activate it before running Snakemake (`vep` is on `PATH`), or give its full path, not its
name, in a config of your own (`--configfile`, or `$PERLOF_ANNOTATION_CONFIG`):

```yaml
vep:
  conda_env: /path/to/miniforge3/envs/vep_v113   # the rules put <conda_env>/bin first on PATH
```

The VEP cache (~25 GB), VEP_plugins, LOFTEE with its data, and UTRannotator are downloaded by the
pipeline into `resources/` (`vep.vep_dir`, `vep.loftee_*`), so nothing else is to be set up.

## Indel-only mode and small runs

Six sources score SNVs only: AbSplice2/Pangolin, GPN-Star, CPT-1, ESM-C, VESM_3B and NMDetective.
In training, every indel got their fill value and `<col>_is_na = 1`. Indel-only mode does the same
without reading these sources, so an indel run does not need their input files.

`snv_only_sources` decides whether the six sources are read:

- `auto` (default): they are skipped if `variant_metadata.parquet` has no SNVs, and read otherwise.
- `skip`: they are always skipped. An SNV in the input is then an error, because it would be
  scored without them.
- `run`: they are always read, as in a normal run.

SNVs are not meant for this mode: look them up in the precomputed scores. The comparator table is
not affected.
`perlof-variant-scoring` runs the pipeline in this mode for the indels it is given (main README).

`small_run` lowers the memory requests for small inputs (default `auto`: at most 100,000 variants,
`small_run_max_variants`). The steps whose memory grows with the number of variants (VEP
consolidation, steps 1 and 3-5) then request 16 GB per attempt (step 1: 32 GB), set by
`small_run_mem_mb`. If a job runs out of memory, run with `--retries 2` so that the next attempt
gets more. The other steps keep their requests, because they load whole reference tables.

## External score files

Paths are set under `input_files` in `config/default.yaml`, or in your own config
(`$PERLOF_ANNOTATION_CONFIG`).

### NMDetective (`nmdetective` tool)

Precomputed NMD efficiency predictions for every stop-gain SNV along the
longest transcript of each gene, from NMDetective-AI and the rule-based
NMDetective-B+.

- Paper: <https://www.biorxiv.org/content/10.64898/2026.03.24.714003v1>
- Files: <https://github.com/Vejni/NMDetectiveAI/tree/3c04f010461de8dbc65a629a75dafdf06cae8ca1/manuscript/predictions> (commit pinned in `rules/download.smk`)

```bash
DEST=$PERLOF_DATA/external/nmdetective
URL=https://github.com/Vejni/NMDetectiveAI/raw/3c04f010461de8dbc65a629a75dafdf06cae8ca1/manuscript/predictions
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

The files are hg38, one row per codon and stop codon; `prepare_nmdetective` converts each row to a
genomic SNV and matches it on `(chrom, pos, ref, alt, gene)`. `prediction` is rescaled so that
-0.5 = complete NMD escape and +0.5 = full NMD.

### GeneBayes s_het (`genebayes_shet` tool)

Per-gene selection against heterozygous LoF variants (s_het), estimated with
GeneBayes from gnomAD LoF counts plus gene features.

- Paper: Zeng et al. 2024 Nat Genet, <https://doi.org/10.1038/s41588-024-01820-9>
- Code: <https://github.com/tkzeng/GeneBayes>
- Files: <https://doi.org/10.5281/zenodo.7939767> (latest version: record 10403680)

```bash
DEST=$PERLOF_DATA/external/genebayes
mkdir -p $DEST
curl -fsSL --retry 5 -o $DEST/s_het_estimates.genebayes.tsv \
    https://zenodo.org/api/records/10403680/files/s_het_estimates.genebayes.tsv/content
```


One row per gene (19,071 genes); `post_mean` is the s_het estimate, joined on the gene.

### Benchmark comparators: REVEL, popEVE, MisFit, RovHer (step 2k)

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
