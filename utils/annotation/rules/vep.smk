# VEP (step 0) and its processing (step 1); in partitioned mode also the split into parts.

# ── Step 0: VEP chunking, annotation, consolidation ──────────────────────
# NOTE: the vep_v113 conda environment must be active / on PATH for step0_run_vep.

if not skip_vep:

    checkpoint step0_chunk_variants:
        input:
            vm = f"{ANNOTATION_DIR}/variant_metadata.parquet",
        output:
            directory(f"{TMP_DIR}/vep_chunks/vcf")
        params:
            lines_per_chunk = VEP_CFG.get("lines_per_chunk", 500_000),
        resources:
            mem_mb  = 16_000,
        run:
            from annotation_functions import chunk_variant_metadata
            chunk_variant_metadata(
                variant_metadata_path = input.vm,
                vcf_output_dir        = output[0],
                lines_per_chunk       = params.lines_per_chunk,
            )


    rule step0_run_vep:
        input:
            vcf = f"{TMP_DIR}/vep_chunks/vcf/variant_metadata_chunk_{{chunk}}.vcf",
            ready = lambda wc: VEP_READY,  # downloaded VEP resources (download.smk), if any
        output:
            f"{TMP_DIR}/vep_chunks/annotated/variant_annotated_chunk_{{chunk}}.txt"
        params:
            vep_dir        = VEP_CFG.get("vep_dir", ""),
            # CADD and SpliceAI (licensed precomputed scores) are optional: an empty path
            # leaves the plugin out, and its columns (comparators only) out of the tables
            cadd_plugin    = (
                f'--plugin "CADD,{VEP_CFG["cadd_snv"]},{VEP_CFG["cadd_indel"]}"'
                if VEP_CFG.get("cadd_snv") and VEP_CFG.get("cadd_indel") else ""
            ),
            spliceai_plugin = (
                f'--plugin SpliceAI,snv={VEP_CFG["spliceai_snv"]},indel={VEP_CFG["spliceai_indel"]}'
                if VEP_CFG.get("spliceai_snv") and VEP_CFG.get("spliceai_indel") else ""
            ),
            am_tsv         = VEP_CFG.get("am_tsv", ""),
            loftee_data    = VEP_CFG.get("loftee_data_dir", ""),
            loftee_src     = VEP_CFG.get("loftee_src_path", ""),
            utr_file       = VEP_CFG.get("utr_annotator_file", ""),
            fasta          = IN["fasta_path"],
            vep_env        = VEP_CFG.get("conda_env", ""),
        # VEP runs on about one core despite --fork (one perl process at 100%), so 16 threads
        # only blocked 14 idle cores per job; 2 threads fit 8x as many jobs on a node.
        threads: 2
        resources:
            mem_mb  = 8_000,
        shell:
            """
            export PATH={params.vep_env}/bin:$PATH
            LOFTEE_SRC=$(realpath {params.loftee_src})
            VEP_SCRIPT=$(realpath $(which vep))
            SCRIPT_DIR=$(dirname "$VEP_SCRIPT")
            export PERL5LIB="$LOFTEE_SRC:$SCRIPT_DIR:$SCRIPT_DIR/modules"
            mkdir -p $(dirname {output})
            # VEP writes to {output}.tmp, renamed only on success: a preempted or cancelled
            # job never leaves a partial output that a later run would take as finished
            vep \
            --input_file {input.vcf} \
            --output_file {output}.tmp \
            --species homo_sapiens \
            --assembly GRCh38 \
            --format vcf \
            --af_gnomadg \
            --af_gnomade \
            --offline \
            --cache \
            --dir_cache {params.vep_dir} \
            --dir_plugins {params.vep_dir}/Plugins/ \
            --fasta {params.fasta} \
            --tab \
            --total_length \
            --no_escape \
            --canonical \
            --protein \
            --biotype \
            --polyphen s \
            --sift s \
            --force_overwrite \
            --no_stats \
            --per_gene \
            --pick_order biotype,mane_select,canonical,appris,tsl,ccds,rank,length,ensembl,refseq \
            {params.cadd_plugin} \
            {params.spliceai_plugin} \
            --plugin "LoF,data_path:{params.loftee_data},loftee_path:$LOFTEE_SRC,gerp_bigwig:{params.loftee_data}/gerp_conservation_scores.homo_sapiens.GRCh38.bw,human_ancestor_fa:{params.loftee_data}/human_ancestor.fa.gz,conservation_file:{params.loftee_data}/loftee.sql" \
            --plugin "UTRannotator,{params.utr_file}" \
            --check_ref \
            --dont_skip
            mv {output}.tmp {output}
            """
                        # --plugin "AlphaMissense,file={params.am_tsv}" \


    def get_vep_annotated_chunks(wildcards):
        # try:
        vcf_dir = checkpoints.step0_chunk_variants.get().output[0]

        chunks = glob_wildcards(
            vcf_dir + "/variant_metadata_chunk_{chunk}.vcf"
        ).chunk
        return expand(
            f"{TMP_DIR}/vep_chunks/annotated/variant_annotated_chunk_{{chunk}}.txt",
            chunk=chunks,
        )
        # except: # can be deleted in future, only used for handling old file naming
        #     vcf_dir = "tmp/vep_chunks/vcf/"

        #     chunks = glob_wildcards(
        #         vcf_dir + "/variant_metadata_chunk_{chunk}.vcf"
        #     ).chunk
        #     return expand(
        #         f"{TMP_DIR}/vep_chunks/annotated/vep_annotated_chunk_{{chunk}}.txt",
        #         chunk=chunks,
        #     )


    rule step0_consolidate_vep:
        input:
            annotated = get_vep_annotated_chunks,
        output:
            f"{ANNOTATION_DIR}/annotations_vep.parquet"
        params:
            vcf_dir       = f"{TMP_DIR}/vep_chunks/vcf",
            annotated_dir = f"{TMP_DIR}/vep_chunks/annotated",
        resources:
            mem_mb  = scaled_mem(256_000),
        run:
            from annotation_functions import consolidate_vep
            consolidate_vep(
                vcf_dir       = params.vcf_dir,
                annotated_dir = params.annotated_dir,
                output_path   = output[0],
            )

# ── Step 1: VEP processing + local annotations ────────────────────────────
# Inputs: VEP parquet, variant metadata, FASTA, GTF
# Outputs: tmp/vep_processed.parquet

rule step1_process_vep:
    input:
        vep   = VEP_TABLE,
        vm    = f"{ANNOTATION_DIR}/variant_metadata.parquet",
        fasta = IN["fasta_path"],
        gtf   = IN["gtf_path"],
        blosum = IN["blosum62_file"],
    output:
        f"{PTMP}/vep_processed.parquet"
    message:
        "step1_process_vep | process_vep(annotation_file={input.vep}, variant_metadata_file={input.vm}, fasta_path={input.fasta}, gtf_path={input.gtf}, output_path={output})"
    threads: 8
    resources:
        # generous memory for loading VEP + metadata + FASTA + GTF; a part of 15M rows
        # needs a fraction (2.8M rows peaked at ~14 GB)
        mem_mb  = scaled_mem(lambda wildcards, attempt: (
            128_000 * attempt if PARTITION_ROWS else 256_000 + 128_000
        ), small=32_000),  # in a small run: the GTF and the FASTA index dominate
    run:
        from annotation_functions import process_vep
        process_vep(
            annotation_file      = input.vep,
            variant_metadata_file= input.vm,
            fasta_path           = input.fasta,
            gtf_path             = input.gtf,
            blosum_path          = input.blosum,
            output_path          = output[0],
            gene_filters         = config.get("gene_filters", None),
            n_samples            = config.get("n_samples", None),
        )


# ── Partitioned mode (config partition_rows): split, slice ──────────────────────

if PARTITION_ROWS:

    checkpoint step0b_partition_vep:
        input:
            f"{ANNOTATION_DIR}/annotations_vep.parquet"
        output:
            directory(f"{ANNOTATION_DIR}/parts/vep")
        resources:
            mem_mb = 64_000,
        run:
            from annotation_functions import partition_vep
            partition_vep(
                annotation_file = input[0],
                out_dir         = output[0],
                max_rows        = PARTITION_ROWS,
            )
