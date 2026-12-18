"""Indel-only mode of the annotation pipeline (utils/annotation, config snv_only_sources): the
SNV-only sources are not read, and fill_nulls gives their columns the fill value and _is_na = 1, as
every training indel had. Needs the `annotation` extra; the dry runs also need snakemake."""

import os
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
import yaml

pytest.importorskip("pyranges")
ANNOTATION = Path(__file__).resolve().parents[1] / "utils" / "annotation"
sys.path.insert(0, str(ANNOTATION))
from annotation_functions import (  # noqa: E402
    SNV_ONLY_SOURCE_COLUMNS,
    add_next_in_frame,
    assert_no_snvs,
    count_variants,
    has_snvs,
    fill_nulls,
)

DEFAULT = yaml.safe_load((ANNOTATION / "config" / "default.yaml").read_text())
NULL_COLUMNS = [c for cols in SNV_ONLY_SOURCE_COLUMNS.values() for c in cols]


def _variants(rows):
    return pl.DataFrame(rows, schema=["chrom", "pos", "ref", "alt"], orient="row").with_columns(
        id=pl.concat_str(["chrom", pl.col("pos").cast(pl.Utf8), "ref", "alt"], separator=":")
    )


INDELS = [("chr17", 43045705, "AT", "A"), ("chr17", 43045760, "A", "AG"), ("chr13", 32340300, "GA", "G")]
SNV = ("chr17", 43045713, "A", "C")


def test_snv_only_columns_are_perlof_inputs_with_constant_fills():
    specs = DEFAULT["annotation_specs"]
    for col in NULL_COLUMNS:
        assert col in DEFAULT["perlof_columns"], col
        assert specs[col][0] not in ("min", "max"), col


def test_count_and_guard(tmp_path):
    vm = tmp_path / "variant_metadata.parquet"
    _variants(INDELS).write_parquet(vm)
    assert count_variants(vm) == 3
    assert not has_snvs(vm)
    assert_no_snvs(vm)

    _variants(INDELS + [SNV]).write_parquet(vm)
    assert count_variants(vm) == 4
    assert has_snvs(vm)
    with pytest.raises(ValueError, match="chr17:43045713:A:C"):
        assert_no_snvs(vm)


def test_fill_nulls_adds_skipped_columns(tmp_path):
    # the step-4 table of an indel-only run: no column of the skipped sources
    table = _variants(INDELS).with_columns(
        region=pl.lit("ENSG00000012048"),
        plddt_ordered=pl.Series([1.0, None, 0.0], dtype=pl.Float32),
        consequence_frameshift_variant=pl.Series([1, 1, 0], dtype=pl.Int8),
    )
    src, out = tmp_path / "cadd.parquet", tmp_path / "fill.parquet"
    table.write_parquet(src)
    keep = ["id", "region", "plddt_ordered"] + NULL_COLUMNS
    fill_nulls(src, DEFAULT["annotation_specs"], keep, out, null_columns=NULL_COLUMNS)
    got = pl.read_parquet(out)

    assert got.height == 3
    assert "consequence_frameshift_variant" in got.columns
    for col in NULL_COLUMNS:
        fill = DEFAULT["annotation_specs"][col][0]
        assert got[col].to_list() == pytest.approx([fill] * 3), col
        assert got[f"{col}_is_na"].to_list() == [1, 1, 1], col
    # a source that was read keeps its values and flags
    assert got["plddt_ordered_is_na"].to_list() == [0, 1, 0]


def test_fill_nulls_rejects_a_present_null_column(tmp_path):
    src = tmp_path / "cadd.parquet"
    _variants(INDELS).with_columns(cpt1_llr=pl.lit(-1.0)).write_parquet(src)
    with pytest.raises(ValueError, match="already in"):
        fill_nulls(src, DEFAULT["annotation_specs"], ["id", "cpt1_llr"], tmp_path / "o.parquet",
                   null_columns=["cpt1_llr"])


def _dry_run(tmp_path, rows, *config):
    pytest.importorskip("snakemake")
    _variants(rows).write_parquet(tmp_path / "variant_metadata.parquet")
    env = {**os.environ, "XDG_CACHE_HOME": str(tmp_path / "xdg")}
    cmd = [sys.executable, "-m", "snakemake", "-s", str(ANNOTATION / "Snakefile"), "-n", "perlof"]
    if config:
        cmd += ["--config", *config]
    return subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)


SNV_ONLY_RULES = ["step2_absplice2", "step2_gpn_star", "step2_cpt1", "step2_esmc", "step1b_vesm",
                  "step2_nmdetective", "download_cpt1", "download_nmdetective", "download_vesm3b_file"]


def test_dry_run_indels_skips_snv_only_sources(tmp_path):
    r = _dry_run(tmp_path, INDELS)
    log = r.stdout + r.stderr
    assert r.returncode == 0, log[-3000:]
    assert "SNV-only sources: skipped" in log
    for rule in ["step2_protein_domains", "step2_plddt", "step5_fill_nulls"]:
        assert f"rule {rule}:" in log, rule
    for rule in SNV_ONLY_RULES:
        assert f"rule {rule}" not in log, rule


def test_dry_run_skip_with_an_snv_fails(tmp_path):
    r = _dry_run(tmp_path, INDELS + [SNV], "snv_only_sources=skip")
    assert r.returncode != 0
    assert "has SNVs (chr17:43045713:A:C" in r.stdout + r.stderr


@pytest.mark.parametrize("start_lost", [None, "indel"])
def test_next_in_frame_without_start_lost_snvs(tmp_path, start_lost):
    """No start_lost variant at all, or only a start_lost indel: next_in_frame_relative is still a
    column (null), so fill_nulls gives it 0 and _is_na = 1 instead of dropping it (the model needs
    it). The FASTA is not read."""
    annos = pl.DataFrame({"id": ["chr1:100:AT:A", "chr1:200:A:AG"], "gene": ["G1", "G1"],
                          "region": ["G1", "G1"], "pos": [100, 200], "chrom": ["chr1", "chr1"],
                          "cds_position": ["1-2/900", "50/900"], "codons": ["-", "-"], "strand": ["1", "1"],
                          "allele": ["-", "G"]})
    if start_lost == "indel":
        annos = annos.with_columns(consequence_start_lost=pl.Series([1, 0], dtype=pl.Int8))
    got = add_next_in_frame(annos.lazy(), fasta_path="/nonexistent.fa").collect()
    assert got["next_in_frame_relative"].null_count() == 2

    src, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
    got.write_parquet(src)
    fill_nulls(src, DEFAULT["annotation_specs"], ["id", "region", "next_in_frame_relative"], out)
    filled = pl.read_parquet(out)
    assert filled["next_in_frame_relative"].to_list() == [0, 0]
    assert filled["next_in_frame_relative_is_na"].to_list() == [1, 1]


def test_annotation_config_from_environment(tmp_path, monkeypatch):
    """PERLOF_ANNOTATION_CONFIG is loaded after config/default.yaml; the command line overrides it."""
    own = tmp_path / "own.yaml"
    own.write_text("snv_only_sources: run\n")
    monkeypatch.setenv("PERLOF_ANNOTATION_CONFIG", str(own))
    r = _dry_run(tmp_path, INDELS)  # the sources are read again: fails at ESM-C's input (put by hand)
    assert f"annotation config: config/default.yaml + {own}" in r.stdout + r.stderr
    assert "SNV-only sources: run" in r.stdout + r.stderr

    r = _dry_run(tmp_path, INDELS, "snv_only_sources=skip")
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    assert "SNV-only sources: skipped" in r.stdout + r.stderr

    monkeypatch.setenv("PERLOF_ANNOTATION_CONFIG", str(tmp_path / "missing.yaml"))
    r = _dry_run(tmp_path, INDELS)
    assert r.returncode != 0 and "no such file" in r.stdout + r.stderr
