# One rule per score source (steps 1a-2m). Each writes {PTMP}/<tool>... for the variants of
# vep_processed; the merge (merge.smk) of a target joins the ones of its tools.

# ── Step 1a: AlphaMissense ────────────────────────────────────────────────
# Scored from the AlphaMissense TSV directly instead of the VEP plugin, which
# misses variants. AM rows are mapped to Ensembl genes via the UniProt
# idmapping file (uniprot_id, with transcript_id as fallback).

# Use input_files.uniprot_idmap_file if set, otherwise download it into TMP_DIR.
UNIPROT_IDMAP = IN.get("uniprot_idmap_file") or f"{TMP_DIR}/HUMAN_9606_idmapping.dat.gz"

if not IN.get("uniprot_idmap_file"):

    rule download_uniprot_idmap:
        output:
            UNIPROT_IDMAP
        localrule: True
        params:
            url = (
                "https://ftp.uniprot.org/pub/databases/uniprot/current_release/"
                "knowledgebase/idmapping/by_organism/HUMAN_9606_idmapping.dat.gz"
            ),
        resources:
            mem_mb = 2_000,
        # UniProt serves current_release only (old releases come as the whole knowledgebase): the
        # release downloaded is recorded in <file>.uniprot_release
        shell:
            "mkdir -p $(dirname {output}) && "
            "curl -fsSL --retry 5 -o {output}.part {params.url} && mv {output}.part {output} && "
            "curl -fsSL --retry 5 -o {output}.relnotes "
            "https://ftp.uniprot.org/pub/databases/uniprot/current_release/relnotes.txt && "
            "head -1 {output}.relnotes > {output}.uniprot_release && rm {output}.relnotes"


# ginfo_file under resources/: Ensembl 113 BioMart (= GENCODE 47), the canonical transcripts' genes
# and their UniProtKB gene-name ids. A query on the submitting machine (compute nodes may be offline).
if _res(IN["ginfo_file"]):

    rule download_ginfo:
        output:
            IN["ginfo_file"]
        localrule: True
        resources:
            mem_mb = 4_000,
        run:
            from annotation_functions import download_biomart_genes
            download_biomart_genes(output[0])


# CPT-1's UniProt accession -> entry name map: input_files.uniprot_map_file if set, otherwise
# built from the idmapping into TMP_DIR.
UNIPROT_MAP = IN.get("uniprot_map_file") or f"{TMP_DIR}/uniprot_entry_names.csv"

if not IN.get("uniprot_map_file"):

    rule build_uniprot_map:
        input:
            UNIPROT_IDMAP
        output:
            UNIPROT_MAP
        resources:
            mem_mb = 8_000,
        run:
            from annotation_functions import build_uniprot_entry_map
            build_uniprot_entry_map(input[0], output[0])


rule step1a_alphamissense:
    input:
        vep    = f"{PTMP}/vep_processed.parquet",
        am_tsv = IN["am_tsv"],
        idmap  = UNIPROT_IDMAP,
    output:
        f"{PTMP}/alphamissense_scores.parquet"
    threads: 8
    resources:
        mem_mb = lambda wildcards, attempt: 64_000 * (attempt + 1)
    run:
        from annotation_functions import prepare_alphamissense
        prepare_alphamissense(
            vep_processed_path = input.vep,
            am_tsv_path        = input.am_tsv,
            idmap_path         = input.idmap,
            output_path        = output[0],
        )


# ── Step 1b: VESM++ ───────────────────────────────────────────────────────
# Per-transcript VESM scores, mapped to genes via the VEP transcripts and the
# UniProt idmapping (uniprot_id, transcript); minimum over a gene's transcripts.
# vesm = VESM++ and vesm3 = VESM3 (ESM3-Open: non-commercial), vesm3b = VESM_3B (MIT).

VESM = {"vesm": "vesm_file", "vesm3b": "vesm3b_file", "vesm3": "vesm3_file"}

rule step1b_vesm:
    input:
        vep   = f"{PTMP}/vep_processed.parquet",
        vesm  = lambda wc: IN[VESM[wc.tool]],
        idmap = UNIPROT_IDMAP,
    output:
        f"{PTMP}/{{tool}}_scores.parquet"
    wildcard_constraints:
        tool = "|".join(VESM)
    threads: 8
    resources:
        mem_mb = lambda wildcards, attempt: 64_000 * (attempt + 1)
    run:
        from annotation_functions import prepare_vesm
        prepare_vesm(
            vep_processed_path = input.vep,
            vesm_path          = input.vesm,
            output_path        = output[0],
            idmap_path         = input.idmap,
            out_col            = wildcards.tool,
        )


# ── Step 2a: AbSplice2 ────────────────────────────────────────────────────
# Reads per-gene parquet files from absp_dir, one job for all genes, `threads` at a time.

rule step2_absplice2:
    input:
        vep = f"{PTMP}/vep_processed.parquet",
    output:
        f"{PTMP}/absplice2_scores.parquet"
    threads: 16
    resources:
        mem_mb  = 32_000 + 32_000,  # for loading VEP + absplice2 scores
    run:
        from annotation_functions import merge_absplice2
        merge_absplice2(
            vep_processed_path = input.vep,
            absp_dir           = IN["absp_dir"],
            output_path        = output[0],
            n_workers          = threads,
        )


# ── Step 2b: GPN-MSA ──────────────────────────────────────────────────────
# Processes all chromosomes in one job.

rule step2_gpn_msa:
    input:
        vm = f"{ANNOTATION_DIR}/variant_metadata.parquet",
    output:
        f"{TMP_DIR}/gpn_msa_merged.parquet"
    threads: 8
    resources:
        mem_mb  = 256_000,
    run:
        from annotation_functions import merge_gpn_msa
        merge_gpn_msa(
            variant_metadata_path = input.vm,
            scores_gpn_msa_file   = IN["scores_gpn_msa_file"],
            output_path           = output[0],
        )


# ── Step 2g: GPN-Star ─────────────────────────────────────────────────────
# Calibrated LLRs of the GPN-Star models in `gpn_star_models`, read from
# <gpn_star_dir>/<model>/*.parquet: the files of the Hugging Face dataset songlab/gpn-star-scores
# (data/<model>/llr/).

rule step2_gpn_star:
    input:
        vep = f"{PTMP}/vep_processed.parquet",
    output:
        f"{PTMP}/gpn_star_scores.parquet"
    params:
        gpn_star_dir = IN.get("gpn_star_dir", ""),
        models       = config.get("gpn_star_models"),
    threads: 8
    resources:
        mem_mb = lambda wildcards, attempt: 64_000 * (attempt + 1)
    run:
        from annotation_functions import prepare_gpn_star
        prepare_gpn_star(
            vep_processed_path = input.vep,
            gpn_star_dir       = params.gpn_star_dir,
            output_path        = output[0],
            models             = params.models,
        )


# ── Step 2h: AlphaGenome AVI ──────────────────────────────────────────────
# Tabix lookup in the AlphaGenome variant impact score file (SNVs only).

rule step2_alphagenome_avi:
    input:
        vep = f"{PTMP}/vep_processed.parquet",
        avi = IN.get("alphagenome_avi_file", ""),
    output:
        f"{PTMP}/alphagenome_avi_scores.parquet"
    params:
        tabix_bin = config.get("tabix_bin"),
        work_dir  = lambda wc, output: os.path.join(os.path.dirname(output[0]), "alphagenome_avi_work"),
    threads: 8
    resources:
        mem_mb = lambda wildcards, attempt: 32_000 * (attempt + 1)
    run:
        from annotation_functions import prepare_alphagenome_avi
        prepare_alphagenome_avi(
            vep_processed_path = input.vep,
            avi_file           = input.avi,
            output_path        = output[0],
            tabix_bin          = params.tabix_bin,
            work_dir           = params.work_dir,
        )


# ── Step 2i: AlphaGenome splicing ─────────────────────────────────────────
# Tabix lookup in the AlphaGenome splicing score file (SNVs only).

rule step2_alphagenome_splicing:
    input:
        vep      = f"{PTMP}/vep_processed.parquet",
        splicing = IN.get("alphagenome_splicing_file", ""),
    output:
        f"{PTMP}/alphagenome_splicing_scores.parquet"
    params:
        tabix_bin = config.get("tabix_bin"),
        work_dir  = lambda wc, output: os.path.join(os.path.dirname(output[0]), "alphagenome_splicing_work"),
    threads: 8
    resources:
        mem_mb = lambda wildcards, attempt: 32_000 * (attempt + 1)
    run:
        from annotation_functions import prepare_alphagenome_splicing
        prepare_alphagenome_splicing(
            vep_processed_path = input.vep,
            splicing_file      = input.splicing,
            output_path        = output[0],
            tabix_bin          = params.tabix_bin,
            work_dir           = params.work_dir,
        )


# ── Step 2k: conservation (bigWig) ────────────────────────────────────────
# Zoonomia Cactus 241-way phyloP and phastCons 470-way from the UCSC bigWigs.

CONSERVATION = {
    "cactus241":    ("cactus241_file",    "cactus241_phylop"),
    "phastcons470": ("phastcons470_file", "phastcons470"),
}

rule step2_conservation:
    input:
        vep = f"{PTMP}/vep_processed.parquet",
        bw  = lambda wc: IN[CONSERVATION[wc.tool][0]],
    output:
        f"{PTMP}/{{tool}}_scores.parquet"
    wildcard_constraints:
        tool = "|".join(CONSERVATION)
    threads: 8
    resources:
        mem_mb = lambda wildcards, attempt: 32_000 * (attempt + 1)
    run:
        from annotation_functions import prepare_bigwig_score
        prepare_bigwig_score(
            vep_processed_path = input.vep,
            bigwig_file        = input.bw,
            out_col            = CONSERVATION[wildcards.tool][1],
            output_path        = output[0],
            work_dir           = os.path.join(os.path.dirname(output[0]), f"{wildcards.tool}_work"),
            n_workers          = threads,
        )


# ── Step 2j: NMDetective ──────────────────────────────────────────────────
# Precomputed NMD efficiency of stop-gain SNVs (NMDetective-AI and the
# rule-based NMDetective-B+), matched per gene via the GTF transcript ids.

rule step2_nmdetective:
    input:
        vep = f"{PTMP}/vep_processed.parquet",
        gtf = IN["gtf_path"],
        beds = list(IN["nmdetective_files"].values()),
    output:
        f"{PTMP}/nmdetective_scores.parquet"
    resources:
        mem_mb = lambda wildcards, attempt: 64_000 * (attempt + 1)
    run:
        from annotation_functions import prepare_nmdetective
        prepare_nmdetective(
            vep_processed_path = input.vep,
            gtf_path           = input.gtf,
            bed_files          = IN["nmdetective_files"],
            output_path        = output[0],
        )


# ── Step 2k: REVEL, popEVE, MisFit, RovHer ────────────────────────────────
# Benchmark comparators (not PERLoF inputs): REVEL and MisFit per (variant, gene),
# popEVE and RovHer per variant. Each reads its genome-wide file, semi-joined to the
# dataset's SNVs.

rule step2_revel:
    input:
        vep   = f"{PTMP}/vep_processed.parquet",
        revel = IN["revel_file"],
        gtf   = IN["gtf_path"],
    output:
        f"{PTMP}/revel_scores.parquet"
    resources:
        mem_mb = lambda wildcards, attempt: 64_000 * (attempt + 1)
    run:
        from annotation_functions import prepare_revel
        prepare_revel(
            vep_processed_path = input.vep,
            revel_path         = input.revel,
            gtf_path           = input.gtf,
            output_path        = output[0],
        )


rule step2_popeve:
    input:
        vep    = f"{PTMP}/vep_processed.parquet",
        popeve = IN["popeve_file"],
    output:
        f"{PTMP}/popeve_scores.parquet"
    resources:
        mem_mb = lambda wildcards, attempt: 32_000 * (attempt + 1)
    run:
        from annotation_functions import prepare_popeve
        prepare_popeve(
            vep_processed_path = input.vep,
            popeve_path        = input.popeve,
            output_path        = output[0],
        )


rule step2_misfit:
    input:
        vep    = f"{PTMP}/vep_processed.parquet",
        misfit = IN["misfit_file"],
    output:
        f"{PTMP}/misfit_scores.parquet"
    resources:
        mem_mb = lambda wildcards, attempt: 64_000 * (attempt + 1)
    run:
        from annotation_functions import prepare_misfit
        prepare_misfit(
            vep_processed_path = input.vep,
            misfit_path        = input.misfit,
            output_path        = output[0],
        )


rule step2_rovher:
    input:
        vep    = f"{PTMP}/vep_processed.parquet",
        rovher = IN["rovher_file"],
    output:
        f"{PTMP}/rovher_scores.parquet"
    resources:
        mem_mb = lambda wildcards, attempt: 32_000 * (attempt + 1)
    run:
        from annotation_functions import prepare_rovher
        prepare_rovher(
            vep_processed_path = input.vep,
            rovher_path        = input.rovher,
            output_path        = output[0],
        )


# ── Step 2c: AbExp ────────────────────────────────────────────────────────
# Processes all chromosomes in one job.

rule step2_abexp:
    input:
        vep = f"{PTMP}/vep_processed.parquet",
    output:
        f"{PTMP}/abexp_all_dataset_vars.parquet"
    resources:
        mem_mb  = 64_000,
        runtime = 480,
    run:
        from annotation_functions import merge_abexp
        merge_abexp(
            vep_processed_path = input.vep,
            abexp_dir          = IN["abexp_dir"],
            output_path        = output[0],
        )


# ── Step 2d: Protein domains ──────────────────────────────────────────────
# Loads MobiDB, TED, low-complexity domain files – independent of step 1.

rule step2_protein_domains:
    input:
        ginfo = IN["ginfo_file"],
        ted   = IN["ted_file"],
        lc    = IN["lc_file"],
    output:
        f"{TMP_DIR}/protein_domain_annotations.parquet"
    resources:
        mem_mb  = 16_000,
    run:
        from annotation_functions import prepare_protein_domains
        prepare_protein_domains(
            ginfo_file   = input.ginfo,
            ted_file     = input.ted,
            lc_file      = input.lc,
            output_path  = output[0],
        )


# ── Step 2e: ENCODE cCRE ─────────────────────────────────────────────────
# PyRanges overlap join of variant positions with ENCODE cCRE BED file.
# Independent of step 1 (uses variant_metadata directly).

rule step2_encode:
    input:
        vm  = f"{ANNOTATION_DIR}/variant_metadata.parquet",
        bed = IN["encode_bed_file"],
    output:
        f"{TMP_DIR}/encode_annotations.parquet"
    resources:
        mem_mb  = 128_000,
    run:
        from annotation_functions import prepare_encode
        prepare_encode(
            variant_metadata_path = input.vm,
            encode_bed_file       = input.bed,
            output_path           = output[0],
        )


# ── Step 2f: CPT-1 ───────────────────────────────────────────────────────
# Depends on step 1 to restrict to regions present in the dataset.

rule step2_cpt1:
    input:
        vep         = f"{PTMP}/vep_processed.parquet",
        ginfo       = IN["ginfo_file"],
        uniprot_map = UNIPROT_MAP,
        downloaded  = CPT1_READY,  # the Zenodo download, if cpt1_dir is under resources/
    output:
        f"{PTMP}/cpt1_scores.parquet"
    resources:
        mem_mb  = 32_000 + 32_000,  # for loading VEP + CPT-1 scores
    run:
        from annotation_functions import merge_cpt1
        merge_cpt1(
            vep_processed_path = input.vep,
            cpt1_dir           = IN["cpt1_dir"],
            uniprot_map_file   = input.uniprot_map,
            ginfo_file         = input.ginfo,
            output_path        = output[0],
        )


# ── Step 2l: ESM-C ───────────────────────────────────────────────────────
# Per-substitution ESM-C LLRs of the canonical transcripts, precomputed by
# utils/annotation/esmc/precompute_esmc_scores.py + prepare_esmc_scores.py.

rule step2_esmc:
    input:
        vep  = f"{PTMP}/vep_processed.parquet",
        esmc = IN.get("esmc_file", ""),
    output:
        f"{PTMP}/esmc_scores.parquet"
    threads: 8
    resources:
        mem_mb = lambda wildcards, attempt: 64_000 * (attempt + 1)
    run:
        from annotation_functions import prepare_esmc
        prepare_esmc(
            vep_processed_path = input.vep,
            esmc_file          = input.esmc,
            output_path        = output[0],
        )


# ── Step 2m: AlphaFold pLDDT ─────────────────────────────────────────────
# Per-residue pLDDT is extracted once from the AlphaFold human-proteome tar
# (input_files.alphafold_plddt_file if set, else built into TMP_DIR from
# input_files.alphafold_tar), then looked up at each variant's protein position
# and thresholded into plddt_ordered (pLDDT > 70).

ALPHAFOLD_PLDDT = IN.get("alphafold_plddt_file") or f"{TMP_DIR}/alphafold_plddt_residues.parquet"

if not IN.get("alphafold_plddt_file"):

    rule extract_alphafold_plddt:
        input:
            tar = IN.get("alphafold_tar", ""),
        output:
            ALPHAFOLD_PLDDT
        resources:
            mem_mb = 32_000,
        run:
            from annotation_functions import extract_alphafold_plddt
            extract_alphafold_plddt(
                alphafold_tar = input.tar,
                output_path   = output[0],
            )


rule step2_plddt:
    input:
        vep    = f"{PTMP}/vep_processed.parquet",
        plddt  = ALPHAFOLD_PLDDT,
        idmap  = UNIPROT_IDMAP,
    output:
        f"{PTMP}/plddt_scores.parquet"
    threads: 8
    resources:
        mem_mb = lambda wildcards, attempt: 64_000 * (attempt + 1)
    run:
        from annotation_functions import prepare_plddt
        prepare_plddt(
            vep_processed_path  = input.vep,
            plddt_residues_path = input.plddt,
            idmap_path          = input.idmap,
            output_path         = output[0],
        )


if PARTITION_ROWS:

    # dataset-wide tables keyed by id, restricted to one part's variants
    rule step2_slice_global:
        input:
            table = f"{TMP_DIR}/{{gtable}}.parquet",
            vep   = f"{PTMP}/vep_processed.parquet",
        output:
            f"{PTMP}/{{gtable}}_slice.parquet"
        wildcard_constraints:
            gtable = "gpn_msa_merged|encode_annotations"
        resources:
            mem_mb = 32_000,
        run:
            from annotation_functions import slice_by_ids
            slice_by_ids(
                table_path         = input.table,
                vep_processed_path = input.vep,
                output_path        = output[0],
            )
