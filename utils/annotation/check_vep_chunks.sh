#!/bin/bash
# Finds VEP chunk outputs that are missing or truncated: the last variant of the output is
# not the last variant of its input VCF chunk (e.g. a job preempted or cancelled mid-run).
# With --delete, removes the truncated outputs and their snakemake incomplete markers, so the
# next snakemake run sees them as missing and reruns them.
#
#   bash check_vep_chunks.sh ANNOTATION_DIR [--delete]

set -euo pipefail
dir=$1
delete=${2:-}
vcf_dir=$dir/tmp/vep_chunks/vcf
out_dir=$dir/tmp/vep_chunks/annotated
n_ok=0; n_missing=0; bad=()

for vcf in "$vcf_dir"/variant_metadata_chunk_*.vcf; do
    chunk=${vcf##*_}; chunk=${chunk%.vcf}
    out=$out_dir/variant_annotated_chunk_$chunk.txt
    if [ ! -s "$out" ]; then
        n_missing=$((n_missing + 1)); continue
    fi
    if [ "$(tail -n 1 "$vcf" | cut -f3)" == "$(tail -n 1 "$out" | cut -f1)" ]; then
        n_ok=$((n_ok + 1))
    else
        bad+=("$out")
    fi
done

echo "complete: $n_ok, missing: $n_missing, truncated: ${#bad[@]}"
[ ${#bad[@]} -eq 0 ] && exit 0
printf '%s\n' "${bad[@]}" | sed 's/.*chunk_//; s/\.txt//' | sort -n | tr '\n' ' '; echo

if [ "$delete" == "--delete" ]; then
    for out in "${bad[@]}"; do
        rm -f "$out"
        # markers are named by the base64-encoded output path
        for m in "$dir"/.snakemake/incomplete/*; do
            [ "$(basename "$m" | base64 -d 2>/dev/null)" == "$out" ] && rm -f "$m"
        done
    done
    echo "deleted ${#bad[@]} truncated outputs and their incomplete markers"
fi
