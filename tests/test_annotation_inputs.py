"""Inputs of the annotation pipeline that come from public downloads (utils/annotation): the CPT-1
files in either layout and the UniProt entry-name map built from the idmapping. Needs the
`annotation` extra (annotation_functions imports pyranges)."""

import gzip
import sys
from pathlib import Path

import polars as pl
import pytest

pytest.importorskip("pyranges")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils" / "annotation"))
from annotation_functions import build_uniprot_entry_map, cpt1_files, merge_cpt1  # noqa: E402

IDMAP = [
    ("P38398", "UniProtKB-ID", "BRCA1_HUMAN"),
    ("P38398", "Gene_Name", "BRCA1"),
    ("P38398", "Ensembl", "ENSG00000012048"),
    ("Q9Y6K1", "UniProtKB-ID", "DNM3A_HUMAN"),
    ("A0A024R161", "UniProtKB-ID", "A0A024R161_HUMAN"),
    ("P00001", "UniProtKB-ID", "CYC_BOVIN"),  # not human: dropped
]


def _write_cpt1(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        fh.write("mutant,CPT1_score\n" + "".join(f"{m},{s}\n" for m, s in rows))


def test_uniprot_entry_map(tmp_path):
    idmap = tmp_path / "HUMAN_9606_idmapping.dat.gz"
    with gzip.open(idmap, "wt") as fh:
        fh.write("".join("\t".join(r) + "\n" for r in IDMAP))
    out = tmp_path / "tmp" / "uniprot_entry_names.csv"
    build_uniprot_entry_map(idmap, out)
    got = pl.read_csv(out)
    assert got.columns == ["id", "gene"]
    assert got.rows() == [("A0A024R161", "A0A024R161"), ("P38398", "BRCA1"), ("Q9Y6K1", "DNM3A")]


@pytest.mark.parametrize("layout", ["one_folder", "zenodo"])
def test_cpt1_files_in_either_layout(tmp_path, layout):
    folders = {"one_folder": ["CPT1_all_proteins"] * 2,
               "zenodo": ["CPT1_score_EVE_set", "CPT1_score_no_EVE_set_2"]}[layout]
    for folder, entry in zip(folders, ["BRCA1", "DNM3A"]):
        _write_cpt1(tmp_path / folder / f"{entry}_HUMAN.csv.gz", [("M1A", 0.1)])
    (tmp_path / "README.txt").write_text("not a score file")
    files = cpt1_files(tmp_path)
    assert sorted(files) == ["BRCA1", "DNM3A"]
    assert files["DNM3A"].parent.name == folders[1]


def test_merge_cpt1_with_the_zenodo_layout(tmp_path):
    cpt1 = tmp_path / "cpt1"
    _write_cpt1(cpt1 / "CPT1_score_EVE_set" / "BRCA1_HUMAN.csv.gz", [("M1A", 0.5), ("R1699W", 0.9)])
    _write_cpt1(cpt1 / "CPT1_score_no_EVE_set_1" / "DNM3A_HUMAN.csv.gz", [("R882H", 0.7)])
    vep = tmp_path / "vep_processed.parquet"
    pl.DataFrame({"region": ["ENSG00000012048", "ENSG00000119772"]}).write_parquet(vep)
    ginfo = tmp_path / "genes_info_biomart.parquet"
    pl.DataFrame({
        "gene_stable_id": ["ENSG00000012048", "ENSG00000119772", "ENSG00000119772"],
        "uniprotkb_gene_name_id": ["P38398", "Q9Y6K1", "Q9Y6K1"],
        "ensembl_canonical": [1, 1, 0],
    }).write_parquet(ginfo)
    umap = tmp_path / "uniprot_entry_names.csv"
    pl.DataFrame({"id": ["P38398", "Q9Y6K1"], "gene": ["BRCA1", "DNM3A"]}).write_csv(umap)
    out = tmp_path / "cpt1_scores.parquet"
    merge_cpt1(vep, cpt1, umap, ginfo, out)
    got = pl.read_parquet(out).sort("region", "prot_pos")
    assert got.columns == ["region", "amino_acids", "prot_pos", "cpt1_llr"]
    assert got.rows() == [
        ("ENSG00000012048", "M/A", "1", 0.5),
        ("ENSG00000012048", "R/W", "1699", 0.9),
        ("ENSG00000119772", "R/H", "882", 0.7),
    ]


# --- protein domains from public sources (PR 4) ---------------------------------------------

from annotation_functions import BIOMART_GENE_COLUMNS, download_biomart_genes, prepare_protein_domains  # noqa: E402

GINFO = pl.DataFrame({
    "gene_stable_id": ["ENSG00000012048", "ENSG00000141510", "ENSG00000000001"],
    "gene_name": ["BRCA1", "TP53", "LNC1"],
    "uniprotkb_gene_name_id": ["P38398", "P04637", None],
    "uniprotkb_gene_name_symbol": ["BRCA1", "TP53", None],
    "gene_type": ["protein_coding", "protein_coding", "lncRNA"],
    "ensembl_canonical": [1, 1, 1],
})
# TED: the 21-column domain summary of Zenodo 13908086, human proteome rows
TED_ROWS = [
    ["AF-P38398-F1-model_v4_TED01", "md5", "high", "1-100", "100", "1", "90.1", "1", "1", "1", "1", "1",
     "proteome-tax_id-9606-0_v4", "3.30.40.10", "H", "foldseek", "11.0", "0.3", "-", "Homo_sapiens", "lineage"],
    ["AF-P04637-F1-model_v4_TED01", "md5", "medium", "94-150_200-290", "150", "2", "85.0", "1", "1", "1", "1", "1",
     "proteome-tax_id-9606-0_v4", "-", "-", "-", "10.8", "0.4", "-", "Homo_sapiens", "lineage"],
]
LC_ROWS = (
    "Organism\tLCD Class\tProtein ID\tDomain Sequence\tDomain Boundaries\tAA Used in Search\t"
    "Final Comp of Search AA\tFinal Dispersion of Search AA\n"
    "H. sapiens\tS\tP04637\tSSSS\t(300-320)\tS\t40\t0.5\n"
    "M. musculus\tS\tP02340\tSSSS\t(1-20)\tS\t40\t0.5\n"
)


def _domain_inputs(tmp_path):
    ginfo = tmp_path / "genes_info_biomart.parquet"
    GINFO.write_parquet(ginfo)
    ted = tmp_path / "ted_human_proteome_domains.tsv"
    ted.write_text("".join("\t".join(r) + "\n" for r in TED_ROWS))
    lc = tmp_path / "LCD-Composer_TableS3.tsv"
    lc.write_text(LC_ROWS)
    return ginfo, ted, lc


def test_protein_domains_without_mobidb(tmp_path):
    ginfo, ted, lc = _domain_inputs(tmp_path)
    out = tmp_path / "domains.parquet"
    prepare_protein_domains(ginfo, None, ted, lc, out)
    got = pl.read_parquet(out).sort("region", "domain_start")
    assert {"mobi_full_disorder_priority", "mobi_curated_disorder_priority", "mobi_full_lip_priority"} <= set(got.columns)
    assert not got.select(pl.col("^mobi_.*$").any()).row(0)[0]
    ted_rows = got.filter("ted_domain").select("region", "domain_start", "domain_end").rows()
    assert ted_rows == [("ENSG00000012048", 1, 100), ("ENSG00000141510", 94, 150), ("ENSG00000141510", 200, 290)]
    # only the human low-complexity domain, of a gene in ginfo
    assert got.filter("low_complexity_domain").select("region", "domain_start", "domain_end").rows() == [
        ("ENSG00000141510", 300, 320)]


def test_protein_domains_with_mobidb(tmp_path):
    ginfo, ted, lc = _domain_inputs(tmp_path)
    mobi = tmp_path / "mobidb.tsv"
    mobi.write_text("P38398\tcurated-disorder-priority\t10..20,30..40\t0.1\t2\t1863\n"
                    "P04637\tprediction-lip-priority\t5..9\t0.01\t1\t393\n")
    out = tmp_path / "domains.parquet"
    prepare_protein_domains(ginfo, mobi, ted, lc, out)
    got = pl.read_parquet(out)
    assert got.filter("mobi_curated_disorder_priority").select("domain_start").to_series().sort().to_list() == [10, 30]
    assert got.filter("mobi_full_lip_priority").height == 1


class _Response:
    def __init__(self, text):
        self.text = text

    def read(self):
        return self.text.encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_download_biomart_genes(tmp_path, monkeypatch):
    import urllib.request

    body = ("ENSG00000012048\tBRCA1\tP38398\tBRCA1\tprotein_coding\t1\n"
            "ENSG00000000001\tLNC1\t\t\tlncRNA\t1\n"
            "ENSG00000012048\tBRCA1\tP38398\tBRCA1\tprotein_coding\t1\n")
    seen = {}

    def urlopen(req, timeout=None):
        seen["query"] = req.data.decode()
        return _Response(body + "[success]\n")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    out = tmp_path / "genes_info_biomart.parquet"
    download_biomart_genes(out)
    got = pl.read_parquet(out)
    assert got.columns == list(BIOMART_GENE_COLUMNS.values())
    assert got.schema["ensembl_canonical"] == pl.Int64
    assert got.rows() == [("ENSG00000000001", "LNC1", None, None, "lncRNA", 1),
                          ("ENSG00000012048", "BRCA1", "P38398", "BRCA1", "protein_coding", 1)]
    assert "transcript_is_canonical" in seen["query"] and "completionStamp" in seen["query"]

    # a response BioMart cut short (no completion stamp) is an error, not a smaller table
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _Response(body))
    with pytest.raises(RuntimeError, match="incomplete"):
        download_biomart_genes(tmp_path / "cut.parquet")
    assert not (tmp_path / "cut.parquet").exists()
