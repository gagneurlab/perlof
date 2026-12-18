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
