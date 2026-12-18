"""perlof-variant-scoring (perlof.variant_scoring) on a synthetic release: a registry pointing at
local files, so nothing is downloaded. The test against the real release on Hugging Face runs only
with PERLOF_TEST_NETWORK=1."""

import gzip
import os

import polars as pl
import pytest
import yaml

from perlof import variant_scoring as vs

GENE_A, GENE_B, GENE_T = "ENSG00000000001", "ENSG00000000002", "ENSG00000000003"
# chr1:1000-1010 = ACGTACGTAC (the synthetic genome of the FASTA tests)
GENOME = {"chr1": "N" * 999 + "ACGTACGTAC" + "N" * 100}


@pytest.fixture
def release(tmp_path):
    tables = tmp_path / "tables"
    tables.mkdir()
    pl.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1", "chr2"],
            "pos": [1001, 1001, 1003, 5000],
            "ref": ["C", "C", "T", "G"],
            "alt": ["T", "T", "A", "A"],
            "gene_id": [GENE_A, GENE_B, GENE_A, GENE_T],
            "perlof_score": [0.5, 0.25, 0.75, 0.9],
        },
        schema_overrides={"chrom": pl.Categorical, "pos": pl.Int32, "gene_id": pl.Categorical,
                          "perlof_score": pl.Float32},
    ).write_parquet(tables / "snvs.parquet")
    pl.DataFrame(
        {"chrom": ["chr1"], "pos": [1004], "ref": ["A"], "alt": ["AC"], "gene_id": [GENE_A],
         "perlof_score": [0.95]},
        schema_overrides={"pos": pl.Int32, "perlof_score": pl.Float32},
    ).write_parquet(tables / "indels.parquet")
    model = tmp_path / "model"
    model.mkdir()
    # GENE_T is a training gene (fold 2); chr2:5000:G:A one of its training rows
    pl.DataFrame({"id": ["chr2:5000:G:A", "chr9:1:A:C"], "region": [GENE_T, GENE_T], "fold": [2, 2]}).write_parquet(
        model / "routing.parquet")
    registry = {
        "release": "test",
        "model": {"path": str(model)},
        "tables": [{"name": "coding_snvs", "path": str(tables), "file": "snvs.parquet", "classes": ["snv"],
                    "complete": True}],
    }
    path = tmp_path / "release.yaml"
    path.write_text(yaml.safe_dump(registry))
    return path, registry, tables


def _run(tmp_path, release_path, rows, *args, columns=("chrom", "pos", "ref", "alt")):
    inp, out = tmp_path / "in.tsv", tmp_path / "out.parquet"
    inp.write_text("\t".join(columns) + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows))
    vs.main(["--variants", str(inp), "--output", str(out), "--registry", str(release_path), *args])
    return pl.read_parquet(out)


def _norm(rows):
    df = pl.DataFrame(rows, schema=["chrom", "pos", "ref", "alt"], orient="row")
    return vs.normalise(vs.read_variants_frame(df))


def test_normalising():
    got = _norm([("1", 100, "c", "t"), ("chrx", 100, "GCAT", "GCT"), ("MT", 100, "AT", "GT"),
                 ("chr1", 100, "A", "AT"), ("chr1", 100, "AT", "A"), ("chr1", 100, "AC", "GT"),
                 ("chr1", 100, "AC", "G"), ("chr1", 100, "A", "<DEL>"), ("chr1", 100, "A", "A"),
                 ("chr1", 100, "A", "-"), ("chr1", 100, "GCAT", "GCATT")])
    assert got.select("chrom", "pos", "ref", "alt", "variant_type").rows() == [
        ("chr1", 100, "C", "T", "snv"),
        ("chrX", 101, "CA", "C", "deletion"),   # GCAT>GCT: shared end T, then shared start G
        ("chrM", 100, "A", "G", "snv"),         # AT>GT: shared end T
        ("chr1", 100, "A", "AT", "insertion"),
        ("chr1", 100, "AT", "A", "deletion"),
        ("chr1", 100, "AC", "GT", "mnv"),
        ("chr1", 100, "AC", "G", "complex"),
        ("chr1", 100, "A", "<DEL>", "invalid"),
        ("chr1", 100, "A", "A", "invalid"),
        ("chr1", 100, "A", "-", "invalid"),
        ("chr1", 102, "A", "AT", "insertion"),  # end T, then two passes of the start trim
    ]
    assert got["id"].to_list()[:2] == ["chr1:100:C:T", "chrX:101:CA:C"]
    assert got["id"][7] is None


def test_left_alignment_from_alleles():
    # shiftable iff the anchor equals the last indel base
    got = _norm([("chr1", 100, "TT", "T"), ("chr1", 100, "A", "ACA"), ("chr1", 100, "AT", "A"),
                 ("chr1", 100, "A", "AC")])
    assert got["reason"].to_list() == ["not_left_normalised", "not_left_normalised", None, None]


def test_statuses_reasons_and_order(tmp_path, release):
    path, _, _ = release
    rows = [
        ("1", 1001, "c", "T"),            # 0 two genes
        ("chr1", 1003, "T", "A,G"),       # 1 multi-allelic: A scored, G not coding
        ("chr1", 1004, "A", "AC"),        # 2 indel: pending
        ("chr1", 1004, "A", "A,AA"),      # 3 ref == alt: invalid; A>AA can shift left
        ("chrM", 10, "A", "G"),           # 4
        ("chr1", 1001, "CA", "TG"),       # 5 mnv
        ("chr1", 1001, "C" + "A" * 40, "C"),   # 6 40 bp deletion: too long
        ("chr1", 1001, "GCAT", "GCT"),    # 7 trimmed to chr1:1002:CA:C
        ("chr2", 5000, "G", "A"),         # 8 training row of a training gene
    ]
    got = _run(tmp_path, path, rows)
    assert list(got.schema.items()) == list(vs.OUTPUT_SCHEMA.items())
    summary = got.select("input_index", "alt", "gene_id", "perlof_score", "status", "reason").rows()
    assert summary == [
        (0, "T", GENE_A, 0.5, "scored", None),
        (0, "T", GENE_B, 0.25, "scored", None),
        (1, "A", GENE_A, 0.75, "scored", None),
        (1, "G", None, None, "not_scored", "not_coding"),
        (2, "AC", None, None, "pending", "pending_annotation"),
        (3, "A", None, None, "not_scored", "invalid_allele"),
        (3, "AA", None, None, "not_scored", "not_left_normalised"),
        (4, "G", None, None, "not_scored", "unsupported_contig"),
        (5, "TG", None, None, "not_scored", "mnv_or_complex"),
        (6, "C", None, None, "not_scored", "indel_too_long"),
        (7, "C", None, None, "pending", "pending_annotation"),
        (8, "A", GENE_T, pytest.approx(0.9), "scored", None),
    ]
    assert got.row(0, named=True)["input_chrom"] == "1" and got.row(0, named=True)["id"] == "chr1:1001:C:T"
    assert got.filter(input_index=7)["id"].item() == "chr1:1002:CA:C"
    routing = got.filter(pl.col("status") == "scored").select("gene_id", *vs.ROUTING_COLUMNS).rows()
    assert routing[0] == (GENE_A, "full", False, False, False)
    assert routing[-1] == (GENE_T, "fold2", True, True, True)
    assert got.filter(pl.col("status") != "scored")["model"].null_count() == got.filter(
        pl.col("status") != "scored").height
    meta = pl.read_parquet_metadata(tmp_path / "out.parquet")
    assert meta["perlof_release"] == "test" and "coding_snvs" in meta["tables"]


def test_gene_id_given(tmp_path, release):
    path, _, _ = release
    rows = [("chr1", 1001, "C", "T", GENE_B), ("chr1", 1003, "T", "A", GENE_B)]
    got = _run(tmp_path, path, rows, columns=("chrom", "pos", "ref", "alt", "gene_id"))
    assert got.select("gene_id", "perlof_score", "status", "reason").rows() == [
        (GENE_B, 0.25, "scored", None),
        (GENE_B, None, "not_scored", "not_coding_for_gene"),
    ]


def test_vcf_input_and_tsv_output(tmp_path, release):
    path, _, _ = release
    vcf = tmp_path / "in.vcf.gz"
    with gzip.open(vcf, "wt") as f:
        f.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
                "chr1\t1003\t.\tT\tA,G\t.\t.\t.\n1\t1001\trs1\tC\tT\t.\t.\t.\n")
    out = tmp_path / "out.tsv"
    vs.main(["--variants", str(vcf), "--output", str(out), "--registry", str(path)])
    got = pl.read_csv(out, separator="\t")
    assert got.select("input_index", "alt", "status").rows() == [
        (0, "A", "scored"), (0, "G", "not_scored"), (1, "T", "scored"), (1, "T", "scored")]


def _fasta(tmp_path):
    pytest.importorskip("pyfaidx")
    fa = tmp_path / "genome.fa"
    fa.write_text("".join(f">{c}\n{s}\n" for c, s in GENOME.items()))
    return fa


def test_fasta_checks_ref(tmp_path, release):
    path, _, _ = release
    fa = _fasta(tmp_path)
    got = _run(tmp_path, path, [("chr1", 1001, "C", "T"), ("chr1", 1001, "G", "T")], "--fasta", str(fa))
    assert got.select("input_index", "status", "reason").unique(maintain_order=True).rows() == [
        (0, "scored", None), (1, "not_scored", "invalid_allele")]


def test_complete_indel_table(tmp_path, release):
    """A complete indel table (D13): a hit is scored; a miss is not_coding with a FASTA, and
    pending / unverified_ref without one (a wrong REF would also miss)."""
    path, registry, tables = release
    registry["tables"].append({"name": "small_indels", "path": str(tables), "file": "indels.parquet",
                               "classes": ["insertion", "deletion"], "complete": True})
    path.write_text(yaml.safe_dump(registry))
    rows = [("chr1", 1004, "A", "AC"), ("chr1", 1006, "G", "GA")]
    got = _run(tmp_path, path, rows)
    assert got.select("perlof_score", "status", "reason", "source").rows() == [
        (pytest.approx(0.95), "scored", None, "small_indels"), (None, "pending", "unverified_ref", None)]
    got = _run(tmp_path, path, rows, "--fasta", str(_fasta(tmp_path)))
    assert got.select("status", "reason").rows() == [("scored", None), ("not_scored", "not_coding")]


def test_shipped_registry_is_pinned():
    registry = vs.load_registry()
    for entry in [registry["model"], *registry["tables"]]:
        assert len(entry["revision"]) == 40, entry


@pytest.mark.skipif(not os.environ.get("PERLOF_TEST_NETWORK"), reason="needs the network (PERLOF_TEST_NETWORK=1)")
def test_real_release(tmp_path):
    """The released coding-SNV table and the model's routing, at the pinned revisions."""
    inp, out = tmp_path / "in.tsv", tmp_path / "out.tsv"
    inp.write_text("chrom\tpos\tref\talt\nchr17\t43045713\tA\tC\nchr17\t43045713\tA\tG\nchr1\t100000\tA\tC\n")
    vs.main(["--variants", str(inp), "--output", str(out), "--remote"])
    got = pl.read_csv(out, separator="\t")
    assert got.select("gene_id", "status", "model").rows() == [
        ("ENSG00000012048", "scored", "full"), ("ENSG00000012048", "scored", "full"), (None, "not_scored", None)]
    assert got["perlof_score"].to_list()[:2] == pytest.approx([0.686513, 0.294014], abs=1e-6)
