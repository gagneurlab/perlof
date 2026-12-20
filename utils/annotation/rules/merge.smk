# Steps 3-5 (and 6 in partitioned mode) of one target, `{stem}`: the merge of its tools' sources,
# the optional CADD join, fill + column selection. TARGETS (Snakefile) says which tools, columns
# and rows each target has.


# ── Comparators: SNVs only ────────────────────────────────────────────────
# Every benchmark the comparators enter is SNV-only, so their table is built on the SNV rows.

rule step1c_snv_rows:
    input:
        f"{PTMP}/vep_processed.parquet"
    output:
        f"{PTMP}/vep_processed_snvs.parquet"
    resources:
        mem_mb = 32_000,
    run:
        from annotation_functions import snv_rows
        snv_rows(vep_processed_path=input[0], output_path=output[0])


# ── Step 3: Merge the target's sources (pre-CADD) ─────────────────────────

rule step3_merge_all_pre_cadd:
    input:
        unpack(pre_cadd_inputs)
    output:
        f"{PART_DIR}/{{stem}}_nonan_nocadd.parquet"
    threads: 8
    resources:
        # genebass (7.6M variants, 19 sources) peaked at 53 GB; a 15M-row exonic part
        # 43 GB (PromoterAI / PrimateAI-3D pre-filtered to the part's variants)
        mem_mb = scaled_mem(lambda wildcards, attempt: 64_000 + (32_000 * attempt))
    run:
        from annotation_functions import merge_all_pre_cadd, assert_no_snvs
        if target_of(wildcards.stem)["null_columns"]:  # indel-only mode
            assert_no_snvs(input.vep_processed_path)
        merge_all_pre_cadd(
            output_path = output[0],
            **{name: getattr(input, name) for name in input.keys()},
        )


# ── Step 4: finalize (optional CADD join) ─────────────────────────────────
# Lowercases column names and casts float64 -> float32; with the `cadd` tool on (an extra of
# the comparators) it first joins the CADD whole-genome table, which is very large, hence a
# step of its own after step 3 (that frees the memory of all intermediate joins).

rule step4_finalize:
    input:
        unpack(finalize_inputs)
    output:
        f"{PART_DIR}/{{stem}}_nonan_cadd.parquet"
    params:
        cadd = lambda wc: uses_cadd(wc.stem),
        columns = lambda wc: target_of(wc.stem)["columns"],
    threads: 8
    resources:
        # genebass (7.6M variants) peaked at 167 GB with CADD
        mem_mb = lambda wildcards, attempt: (
            (160_000 if uses_cadd(wildcards.stem) else 64_000) + (64_000 * attempt)
            if uses_cadd(wildcards.stem) or not SMALL_RUN else SMALL_RUN_MEM_MB * attempt
        )
    run:
        from annotation_functions import finalize_annotations
        finalize_annotations(
            nocadd_path        = input.nocadd,
            cadd_file          = input.cadd if params.cadd else None,
            annotation_columns = params.columns,
            output_path        = output[0],
        )


# ── Step 5: Fill nulls + column selection ────────────────────────────────
# Fills missing values with annotation_specs; consequence columns (only in the PERLoF table)
# with 0. Every other filled column gets a <col>_is_na indicator.

rule step5_fill_nulls:
    input:
        f"{PART_DIR}/{{stem}}_nonan_cadd.parquet"
    output:
        f"{PART_DIR}/{{stem}}_cadd_fill_na.parquet"
    params:
        columns = lambda wc: target_of(wc.stem)["columns"],
        consequences = lambda wc: target_of(wc.stem)["consequences"],
        null_columns = lambda wc: target_of(wc.stem)["null_columns"],
    resources:
        mem_mb = scaled_mem(64_000),
    run:
        from annotation_functions import fill_nulls
        fill_nulls(
            input_path        = input[0],
            annotation_specs  = config["annotation_specs"],
            cols_to_keep      = params.columns,
            output_path       = output[0],
            keep_consequences = params.consequences,
            null_columns      = params.null_columns,
        )


# ── Step 6 (partitioned mode): concatenate the parts ──────────────────────

if PARTITION_ROWS:

    def partition_outputs(wildcards):
        parts_dir = checkpoints.step0b_partition_vep.get().output[0]
        parts = glob_wildcards(os.path.join(parts_dir, "part_{part}.parquet")).part
        return expand(
            f"{ANNOTATION_DIR}/parts/{{part}}/{wildcards.stem}_cadd_fill_na.parquet",
            part=sorted(parts),
        )


    rule step6_concat_parts:
        input:
            partition_outputs
        output:
            f"{ANNOTATION_DIR}/{{stem}}_cadd_fill_na.parquet"
        resources:
            mem_mb = 64_000,
        run:
            from annotation_functions import concat_parts
            concat_parts(parts=list(input), output_path=output[0])
