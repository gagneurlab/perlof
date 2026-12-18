"""Where the model bundle comes from (`perlof.release.resolve_bundle`): a local directory, or a
Hugging Face model repo. No network: `huggingface_hub` is replaced by a fake that records its calls."""

import sys
from types import SimpleNamespace

import pytest

from perlof.release import DEFAULT_MODEL, parse_hf_spec, resolve_bundle


@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    """A stand-in `huggingface_hub` whose `snapshot_download` returns `tmp_path / "snapshot"`."""
    calls = []
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(snapshot)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download))
    return SimpleNamespace(calls=calls, snapshot=snapshot)


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("slondhe/PERLoF", ("slondhe/PERLoF", None)),
        ("slondhe/PERLoF@v1.0", ("slondhe/PERLoF", "v1.0")),
        ("hf://slondhe/PERLoF@3f2a9c1", ("slondhe/PERLoF", "3f2a9c1")),
        ("org-name/model.v2_x", ("org-name/model.v2_x", None)),
        ("slondhe/PERLoF@", None),  # empty revision
        ("perlof_model", None),  # no owner
        ("a/b/c", None),
        ("/abs/dir", None),
        ("./perlof_model", None),
        ("../models/perlof", None),
        ("~/perlof", None),
    ],
)
def test_parse_hf_spec(spec, expected):
    assert parse_hf_spec(spec) == expected


def test_default_model_is_a_repo():
    assert parse_hf_spec(DEFAULT_MODEL) is not None


def test_local_directory_is_used_as_it_is(fake_hub, tmp_path, monkeypatch):
    # an existing directory wins, even when its relative path reads like owner/name
    monkeypatch.chdir(tmp_path)
    (tmp_path / "owner" / "name").mkdir(parents=True)
    assert resolve_bundle("owner/name") == tmp_path.joinpath("owner", "name").relative_to(tmp_path)
    assert resolve_bundle(tmp_path / "owner" / "name") == tmp_path / "owner" / "name"
    assert fake_hub.calls == []


def test_repo_is_downloaded(fake_hub):
    assert resolve_bundle("slondhe/PERLoF@v1.0") == fake_hub.snapshot
    assert fake_hub.calls == [{"repo_id": "slondhe/PERLoF", "revision": "v1.0", "repo_type": "model"}]


def test_default_is_the_released_model(fake_hub):
    resolve_bundle()
    assert fake_hub.calls[0]["repo_id"] == DEFAULT_MODEL


def test_hf_prefix_skips_a_local_directory(fake_hub, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "owner" / "name").mkdir(parents=True)
    assert resolve_bundle("hf://owner/name") == fake_hub.snapshot
    assert fake_hub.calls[0]["repo_id"] == "owner/name"


@pytest.mark.parametrize("spec", ["no_such_dir", "./no/such", "/no/such/dir"])
def test_missing_directory_is_an_error(fake_hub, spec):
    with pytest.raises(FileNotFoundError, match="neither a bundle directory nor a Hugging Face repo"):
        resolve_bundle(spec)
    assert fake_hub.calls == []
