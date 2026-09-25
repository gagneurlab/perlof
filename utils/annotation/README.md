# Annotation pipeline: external data

How to obtain score files that are not produced by the pipeline itself.
Paths are set in `annotation_config_general.yaml` under `input_files`.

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

