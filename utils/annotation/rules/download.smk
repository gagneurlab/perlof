# Downloads of the public inputs. A rule exists only for an input whose configured path is under
# resources/ (config/default.yaml); an input whose path a config of your own (PERLOF_ANNOTATION_CONFIG)
# sets elsewhere is used from there and not downloaded. Inputs that cannot be downloaded (licence, login, built by hand) have no rule:
# README.md, "Inputs", says where they come from. Downloads run on the submitting machine
# (localrule), since compute nodes may have no internet.

RES = "resources/"


def _res(path):
    return isinstance(path, str) and path.startswith(RES)


def _curl(url, out):
    return f"curl -fsSL --retry 5 --retry-delay 10 -o {out} '{url}'"


def _fetch(url, out):
    """download to out, via out.part (never a partial file under the final name)"""
    return f"mkdir -p $(dirname {out}) && {_curl(url, out + '.part')} && mv {out}.part {out}"


def _fetch_gunzip(url, out):
    return (f"mkdir -p $(dirname {out}) && curl -fsSL --retry 5 '{url}' | gunzip -c > {out}.part "
            f"&& mv {out}.part {out}")


def _fetch_zip_member(url, member, out):
    return (f"mkdir -p $(dirname {out}) && {_curl(url, out + '.zip')} && "
            f"unzip -p {out}.zip '{member}' > {out}.part && mv {out}.part {out} && rm {out}.zip")


GENCODE = "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_40"
ZENODO = "https://zenodo.org/api/records"
# Sources that live on a branch are pinned to a commit (the branch's head on 2026-12-18), so a
# new run downloads the same files; change a pin on purpose, and its flag file / name changes with it.
VESM_HF_REVISION = "ca6a89b84c7f62cd384aa8dd286ead476655a2b3"            # ntranoslab/vesm_scores main
NMD_COMMIT = "3c04f010461de8dbc65a629a75dafdf06cae8ca1"                  # Vejni/NMDetectiveAI main
VEP_PLUGINS_COMMIT = "10054085053745b62ab20129f13cd02f06f7e183"          # Ensembl/VEP_plugins release/113
LOFTEE_COMMIT = "a46b502a68c812c8ae0c5a5721c0603fe81cae8d"               # konradjk/loftee grch38
UTR_ANNOTATOR_COMMIT = "3d9d466e356752aa69d61b62da493edddf374363"        # ImperialCardioGenetics/UTRannotator master
VESM_HF = f"https://huggingface.co/datasets/ntranoslab/vesm_scores/resolve/{VESM_HF_REVISION}"
NMD = f"https://github.com/Vejni/NMDetectiveAI/raw/{NMD_COMMIT}/manuscript/predictions"


def _git_checkout(repo, commit, out):
    """A shell command: `out` holds the files of `repo` at `commit` (shallow; GitHub serves any commit)."""
    return (f"rm -rf {out} && git init -q {out} && git -C {out} fetch -q --depth 1 {repo} {commit} "
            f"&& git -C {out} checkout -q FETCH_HEAD")
LOFTEE_DATA = "https://personal.broadinstitute.org/konradk/loftee_data/GRCh38"
CADD = "https://kircherlab.bihealth.org/download/CADD/v1.7/GRCh38"

# input_files key -> (url, how): how is "plain", "gunzip" or ("zip", member)
INPUT_DOWNLOADS = {
    # PERLoF inputs
    "fasta_path":   (f"{GENCODE}/GRCh38.primary_assembly.genome.fa.gz", "gunzip"),
    "gtf_path":     (f"{GENCODE}/gencode.v40.annotation.gtf.gz", "plain"),
    "vesm3b_file":  (f"{VESM_HF}/hg38_VESM_3B_scores.parquet.gzip", "plain"),
    "alphafold_tar": ("https://ftp.ebi.ac.uk/pub/databases/alphafold/v6/UP000005640_9606_HUMAN_v6.tar", "plain"),
    "blosum62_file": ("https://ftp.ncbi.nlm.nih.gov/repository/blocks/unix/blosum/BLOSUM/blosum62.sij", "plain"),
    # comparators
    "am_tsv":       ("https://storage.googleapis.com/dm_alphamissense/AlphaMissense_hg38.tsv.gz", "plain"),
    "revel_file":   ("https://rothsj06.dmz.hpc.mssm.edu/revel-v1.3_all_chromosomes.zip", ("zip", "revel_with_transcript_ids")),
    "misfit_file":  (f"{ZENODO}/15230898/files/MisFit_v1.5.zip/content", ("zip", "MisFit_V1.5_SNV.txt.gz")),
    "rovher_file":  (f"{ZENODO}/21908110/files/All_RovHer_Scores_final_80M.txt/content", "plain"),
    # extra tools
    "genebayes_shet_file": (f"{ZENODO}/10403680/files/s_het_estimates.genebayes.tsv/content", "plain"),
    "vesm_file":    (f"{VESM_HF}/hg38_VESM++_scores.parquet.gzip", "plain"),
    "vesm3_file":   (f"{VESM_HF}/hg38_VESM3_scores.parquet.gzip", "plain"),
    "cactus241_file": ("https://hgdownload.soe.ucsc.edu/goldenPath/hg38/cactus241way/cactus241way.phyloP.bw", "plain"),
    "phastcons470_file": ("https://hgdownload.soe.ucsc.edu/goldenPath/hg38/phastCons470way/hg38.phastCons470way.bw", "plain"),
    "encode_bed_file": ("https://www.encodeproject.org/files/ENCFF420VPZ/@@download/ENCFF420VPZ.bed.gz", "gunzip"),
}
NMD_DOWNLOADS = {
    "nmdetective_ai":    f"{NMD}/NMDetectiveAI_stopgain_predictions.bed.gz",
    "nmdetective_bplus": f"{NMD}/NMDetectiveBPlus_stopgain_predictions.bed.gz",
}

DOWNLOADS = []  # (rule name, outputs, shell command)
for key, (url, how) in INPUT_DOWNLOADS.items():
    out = IN.get(key)
    if not _res(out):
        continue
    if how == "plain":
        cmd = _fetch(url, out)
    elif how == "gunzip":
        cmd = _fetch_gunzip(url, out)
    else:
        cmd = _fetch_zip_member(url, how[1], out)
    DOWNLOADS.append((key, [out], cmd))
for key, url in NMD_DOWNLOADS.items():
    out = IN.get("nmdetective_files", {}).get(key)
    if _res(out):
        DOWNLOADS.append((key, [out], _fetch(url, out)))

# CPT-1 (Zenodo 8140323, CC BY 4.0): 18,602 proteins as <ENTRY>_HUMAN.csv.gz in three zips (2.4 GB),
# each unpacked into its own folder under cpt1_dir (merge_cpt1 searches below cpt1_dir). The
# directory is marked done by a flag file in it; step2_cpt1 needs the flag (CPT1_READY).
CPT1_ZIPS = ["CPT1_score_EVE_set.zip", "CPT1_score_no_EVE_set_1.zip", "CPT1_score_no_EVE_set_2.zip"]
CPT1_READY = []
_cpt1_dir = IN.get("cpt1_dir")
if _res(_cpt1_dir):
    flag = f"{_cpt1_dir}/.zenodo_8140323.done"
    DOWNLOADS.append(("cpt1", [flag], " && ".join(
        [f"mkdir -p {_cpt1_dir}"]
        + [f"{_fetch(f'{ZENODO}/8140323/files/{z}/content', f'{_cpt1_dir}/{z}')} && "
           f"unzip -q -o {_cpt1_dir}/{z} -d {_cpt1_dir} && rm {_cpt1_dir}/{z}" for z in CPT1_ZIPS]
        + [f"touch {flag}"])))
    CPT1_READY.append(flag)

# Protein domains (PERLoF's ted_domain, low_complexity_domain):
# - TED (Lau et al. 2024, Zenodo 13908086, CC BY 4.0): the domain summary of all 365M AlphaFold DB
#   v4 chains (19.9 GB gzipped), reduced to the reviewed (Swiss-Prot) human proteins: rows whose
#   proteome (column 13) is one of the human ones (proteome-tax_id-9606-<n>_v4) and whose UniProt
#   accession is in UniProt's list of reviewed human proteins (UP000005640). All confidence levels
#   are kept. The summary is downloaded to disk (a long stream breaks off; curl resumes it) and
#   deleted after filtering, so ~20 GB of free space are needed while the rule runs.
# - low-complexity domains: Table S3 of LCD-Composer (Cascarina & Ross 2021, NAR Genom Bioinform
#   3:lqab048, CC BY), from the PMC open-access copy of its supplement.
# The BioMart gene table (ginfo_file) is a query, not a file: rule download_ginfo in sources.smk.
TED_SUMMARY = f"{ZENODO}/13908086/files/ted_365m.domain_summary.cath.globularity.taxid.tsv.gz/content"
TED_HUMAN_PROTEOMES = "proteome-tax_id-9606-"
UNIPROT_REVIEWED_HUMAN = "https://rest.uniprot.org/uniprotkb/stream?query=proteome:UP000005640+AND+reviewed:true&format=list"
LCD_COMPOSER_SUPPLEMENT = "https://pmc-oa-opendata.s3.amazonaws.com/PMC8153834.1/lqab048_supplemental_files.zip"
# keep a TED row if its proteome is human and its accession (AF-<accession>-F1-...) is reviewed;
# the first file awk reads is the accession list
TED_FILTER_AWK = (
    "NR == FNR { reviewed[$1]; next } "
    "index($13, \"" + TED_HUMAN_PROTEOMES + "\") == 1 { split($1, id, \"-\"); if (id[2] in reviewed) print }"
)


def _ted_command(out):
    summary, reviewed = out + ".summary.tsv.gz", out + ".reviewed.list"
    return " && ".join([
        f"mkdir -p $(dirname {out})",
        # UniProt serves only its current release (old ones only as the whole knowledgebase): the
        # release used is recorded next to the output (<ted_file>.uniprot_release)
        f"curl -fsSL --retry 5 -D {out}.headers -o {reviewed} '{UNIPROT_REVIEWED_HUMAN}'",
        f"{{ grep -i '^x-uniprot-release' {out}.headers || true; }} | tr -d '\\r' > {out}.uniprot_release.part",
        # resume the 20 GB download until complete (at most 20 tries), then check the gzip is whole
        f"n=0; until curl -fsSL --retry 5 -C - -o {summary} '{TED_SUMMARY}'; do n=$((n + 1)); "
        f"[ $n -lt 20 ] || exit 1; sleep 60; done",
        f"gzip -t {summary}",
        f"gunzip -c {summary} | awk -F '\\t' '{TED_FILTER_AWK}' {reviewed} - > {out}.part",
        f"mv {out}.part {out} && mv {out}.uniprot_release.part {out}.uniprot_release",
        f"rm {summary} {reviewed} {out}.headers",
    ])


_ted = IN.get("ted_file")
if _res(_ted):
    DOWNLOADS.append(("ted_file", [_ted], _ted_command(_ted)))
_lc = IN.get("lc_file")
if _res(_lc):
    DOWNLOADS.append(("lc_file", [_lc], (
        f"mkdir -p $(dirname {_lc}) && {_curl(LCD_COMPOSER_SUPPLEMENT, _lc + '.zip')} && "
        f"unzip -p {_lc}.zip 'Supplementary Tables_NARGAB Final.zip' > {_lc}.tables.zip && "
        f"unzip -p {_lc}.tables.zip TableS3.tsv > {_lc}.part && mv {_lc}.part {_lc} && "
        f"rm {_lc}.zip {_lc}.tables.zip")))

# VEP: cache, plugins, LOFTEE, UTRannotator, and CADD's files for its plugin (if set). A directory
# is marked done by a flag file in it.
VEP_READY = []
_vep_dir = VEP_CFG.get("vep_dir")
if _res(_vep_dir):
    flag = f"{_vep_dir}/.cache_113_GRCh38.done"
    DOWNLOADS.append(("vep_cache", [flag], (
        f"mkdir -p {_vep_dir} && curl -fsSL --retry 5 "
        "'https://ftp.ensembl.org/pub/release-113/variation/indexed_vep_cache/homo_sapiens_vep_113_GRCh38.tar.gz' "
        f"| tar -xz -C {_vep_dir} && touch {flag}")))
    plugins = f"{_vep_dir}/Plugins/.{VEP_PLUGINS_COMMIT[:12]}.done"
    DOWNLOADS.append(("vep_plugins", [plugins], (
        _git_checkout("https://github.com/Ensembl/VEP_plugins.git", VEP_PLUGINS_COMMIT, f"{_vep_dir}/Plugins")
        + f" && touch {plugins}")))
    VEP_READY += [flag, plugins]
_loftee_src = VEP_CFG.get("loftee_src_path")
if _res(_loftee_src):
    flag = f"{_loftee_src}/.{LOFTEE_COMMIT[:12]}.done"
    DOWNLOADS.append(("loftee_src", [flag], (
        _git_checkout("https://github.com/konradjk/loftee.git", LOFTEE_COMMIT, _loftee_src) + f" && touch {flag}")))
    VEP_READY.append(flag)
_loftee_data = VEP_CFG.get("loftee_data_dir")
if _res(_loftee_data):
    flag = f"{_loftee_data}/.done"
    files = ["human_ancestor.fa.gz", "human_ancestor.fa.gz.fai", "human_ancestor.fa.gz.gzi",
             "gerp_conservation_scores.homo_sapiens.GRCh38.bw"]
    DOWNLOADS.append(("loftee_data", [flag], " && ".join(
        [f"mkdir -p {_loftee_data}"]
        + [_fetch(f"{LOFTEE_DATA}/{f}", f"{_loftee_data}/{f}") for f in files]
        + [_fetch_gunzip(f"{LOFTEE_DATA}/loftee.sql.gz", f"{_loftee_data}/loftee.sql"), f"touch {flag}"])))
    VEP_READY.append(flag)
_utr = VEP_CFG.get("utr_annotator_file")
if _res(_utr):
    DOWNLOADS.append(("utr_annotator", [_utr], _fetch(
        f"https://raw.githubusercontent.com/ImperialCardioGenetics/UTRannotator/{UTR_ANNOTATOR_COMMIT}/"
        "uORF_5UTR_GRCh38_PUBLIC.txt", _utr)))
    VEP_READY.append(_utr)
for key, name in [("cadd_snv", "whole_genome_SNVs.tsv.gz"), ("cadd_indel", "gnomad.genomes.r4.0.indel.tsv.gz")]:
    out = VEP_CFG.get(key)
    if _res(out):  # ~87 GB and ~1.3 GB: only if set (config/default.yaml leaves them empty)
        DOWNLOADS.append((key, [out, out + ".tbi"],
                          _fetch(f"{CADD}/{name}", out) + " && " + _fetch(f"{CADD}/{name}.tbi", out + ".tbi")))
        VEP_READY += [out, out + ".tbi"]

for _name, _outputs, _cmd in DOWNLOADS:
    rule:
        name: f"download_{_name}"
        output: _outputs
        localrule: True
        resources: mem_mb = 2_000
        # the command is a param: a `shell: _cmd` would be looked up when the job runs, i.e.
        # every rule would run the loop's last command
        params: cmd = _cmd
        shell: "{params.cmd}"


rule download_all:
    """every input that has a download rule (snakemake ... download_all)"""
    input:
        [o for _, outs, _ in DOWNLOADS for o in outs]
