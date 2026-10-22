"""The training data (`perlof.sumstats_data`: the training table, the held-out fold, the val split,
the annotation scaling and the batches) and `perlof.train.train_once` with its callbacks."""

import numpy as np
import polars as pl
import pytest
import pytorch_lightning as lt
import torch

from perlof.models import PerlofModel, load_model
from perlof.sumstats_data import (
    TABLE_COLUMNS,
    GeneBatches,
    annotation_columns,
    drop_heldout,
    load_training_table,
    make_batches,
    smart_standardize,
    split_train_val,
    standardize_batches,
)
from perlof.train import DelayedEarlyStopping, WeightEMA, train_once

from conftest import ANNOTATIONS, training_table


# --- the training table ------------------------------------------------------------------------
def test_annotations_are_the_columns_after_the_table_columns(table_path, tmp_path):
    df, annotations = load_training_table(table_path)
    assert annotations == ANNOTATIONS == annotation_columns(table_path)
    assert df.columns == [*TABLE_COLUMNS, *ANNOTATIONS]
    df.drop("beta1").write_parquet(tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match="beta1"):
        annotation_columns(tmp_path / "bad.parquet")


def test_drop_heldout_drops_shared_variant_ids():
    """A variant id in a held-out gene is dropped under every other gene too."""
    df = training_table()
    shared = df.filter(pl.col("region") == "ENSG00000")["id"][0]
    df = df.with_columns(id=pl.when((pl.col("region") == "ENSG00001") & (pl.col("id") == 1000)).then(shared).otherwise("id"))
    rest = drop_heldout(df, ["ENSG00000"])
    assert "ENSG00000" not in rest["region"] and shared not in rest["id"]
    assert rest.height == df.height - df.filter(pl.col("region") == "ENSG00000").height - 1


def test_val_split_keeps_a_gene_together():
    df = training_table()
    split = split_train_val(df, 0.3)
    gene = lambda units: {u.split("|")[0] for u in units}  # noqa: E731
    assert not gene(split["train"]) & gene(split["val"])
    assert set(split["train"]) | set(split["val"]) == set(df["unit"])
    assert 0.15 < len(gene(split["val"])) / df["region"].n_unique() < 0.45
    # every trait on both sides
    trait = lambda units: {u.split("|")[1] for u in units}  # noqa: E731
    assert trait(split["train"]) == trait(split["val"]) == set(df["phenotype"])


def test_batches(table_path):
    df, annotations = load_training_table(table_path)
    roles = split_train_val(df)
    batch_dict, betas, standardize_dict = make_batches(df, roles, annotations)
    train, val = batch_dict["train"], batch_dict["val"]
    assert train["genes"] == sorted(roles["train"]) and val["genes"] == sorted(roles["val"])
    assert betas.shape[0] == train["n_genes"]
    # the train mask holds w_k / W_j: it sums to 1 per unit; the val mask is boolean
    assert train["phenotype_mask"].dtype == torch.float32
    torch.testing.assert_close(train["phenotype_mask"].sum(0), torch.ones(train["n_genes"]))
    assert val["phenotype_mask"].dtype == torch.bool and val["phenotype_mask"].sum() == val["n_samples"]
    # the scaling is fitted on the train batch, the binary columns are left alone
    assert "am_pathogenicity" in standardize_dict and "loftee_hc" not in standardize_dict
    raw = df.filter(pl.col("unit").is_in(roles["train"])).sort("unit", "id").select(annotations).to_numpy()
    expected, _ = smart_standardize(raw, annotations, standardize_dict)
    np.testing.assert_allclose(train["annotations"].numpy(), expected, rtol=1e-6, atol=1e-6)


def test_standardize_ignores_flagged_fill_values():
    """The fill of a value whose `_is_na` flag is set does not enter the fitted factors."""
    cols = ["am_pathogenicity", "am_pathogenicity_is_na"]
    values = torch.tensor([[0.1, 0.0], [0.2, 0.0], [0.3, 0.0], [0.4, 0.0], [-50.0, 1.0], [-50.0, 1.0], [-50.0, 1.0]])
    batches, _ = standardize_batches({"train": {"annotations": values.clone()}, "val": {"annotations": values.clone()}}, cols)
    observed, _ = standardize_batches(
        {"train": {"annotations": values[:4].clone()}, "val": {"annotations": values[:4].clone()}}, cols
    )
    torch.testing.assert_close(batches["train"]["annotations"][:4, 0], observed["train"]["annotations"][:, 0])


def test_gene_batches_deal_every_unit_once(table_path):
    df, annotations = load_training_table(table_path)
    batch_dict, _, _ = make_batches(df, split_train_val(df), annotations)
    full = batch_dict["train"]
    torch.manual_seed(0)
    batches = list(GeneBatches(full, 4))
    assert len(batches) == -(-full["n_genes"] // 4)
    units = torch.cat([b["variant_gene_idx"].unique() for b in batches])
    assert sorted(units.tolist()) == list(range(full["n_genes"]))
    assert sum(b["n_samples"] for b in batches) == full["n_samples"]
    # the unit axis stays whole, the rows are the batch's units' variants
    b = batches[0]
    assert b["phenotypes"].shape == (b["n_samples"], full["n_genes"])
    assert torch.equal(b["variant_sample_idx"], torch.arange(b["n_samples"]))


# --- train_once ----------------------------------------------------------------------------
def _train(config, model_dir):
    df, annotations = load_training_table(config["training_table"])
    batch_dict, betas, standardize_dict = make_batches(df, split_train_val(df), annotations)
    best = train_once(config, batch_dict, betas, annotations, standardize_dict, model_dir)
    return best, betas, standardize_dict


def test_train_once(config, tmp_path):
    """Gene batches, the weight EMA, no checkpoint before start_epoch; the checkpoint loads with
    `load_model` and carries the scaling; the metrics go to a CSV file."""
    config["training"]["pl_trainer"].update(max_epochs=4, min_epochs=4)
    config["training"]["checkpoint"]["start_epoch"] = 2
    best, betas, standardize_dict = _train(config, tmp_path / "m")
    ckpt = torch.load(tmp_path / "m" / "best_model.ckpt", weights_only=False)
    assert ckpt["epoch"] >= 2 and ckpt["hyper_parameters"]["model_class"] == "perlof"
    model = load_model(tmp_path / "m" / "best_model.ckpt")
    assert isinstance(model, PerlofModel) and model.hparams.annotation_standardize_dict.keys() == standardize_dict.keys()
    assert model.beta1.shape == betas.shape
    metrics = pl.read_csv(tmp_path / "m" / "logs" / "metrics.csv")
    assert {"val_avg_correlation", "val_free_rms", "val_beta1_rel_change", "train_MSE_epoch",
            "train_free_l2_epoch", "train_anchor_penalty_epoch"} <= set(metrics.columns)
    assert best == pytest.approx(float(ckpt["callbacks"][next(k for k in ckpt["callbacks"] if "ModelCheckpoint" in k)]["best_model_score"]))


@pytest.mark.parametrize("warmup, moves", [(10, False), (1, True)])
def test_beta1_warmup(config, tmp_path, warmup, moves):
    """beta1_warmup_epochs: β1 stays at the anchors for that many epochs (3 epochs in all here),
    then trains."""
    config["model"]["beta1_warmup_epochs"] = warmup
    config["training"]["ema_decay"] = None
    _, betas, _ = _train(config, tmp_path / "w")
    model = load_model(tmp_path / "w" / "best_model.ckpt")
    assert torch.equal(model.beta1.detach(), betas) != moves


def test_checkpoint_start_epoch_after_min_epochs_is_an_error(config, tmp_path):
    config["training"]["checkpoint"]["start_epoch"] = 3  # min_epochs is 2
    with pytest.raises(ValueError, match="start_epoch .* must be <= pl_trainer.min_epochs"):
        _train(config, tmp_path / "late")


def test_weight_ema_average_and_swap():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

    class T:
        sanity_checking = False

    m, ema = Tiny(), WeightEMA(0.5)
    for value in (1.0, 3.0):  # ema: 1, then 0.5 · 1 + 0.5 · 3 = 2
        with torch.no_grad():
            m.w.fill_(value)
        ema.on_train_batch_end(T(), m, None, None, 0)
    ema.on_validation_start(T(), m)
    assert float(m.w) == 2.0
    ema.on_train_batch_start(T(), m, None, 0)
    assert float(m.w) == 3.0
    ema.on_train_end(T(), m)
    assert float(m.w) == 2.0
    with pytest.raises(ValueError, match="ema_decay"):
        WeightEMA(1.0)


class _Scripted(lt.LightningModule):
    """Logs `values[epoch]` as "m" at the end of each training epoch."""

    def __init__(self, values):
        super().__init__()
        self.values = values
        self.w = torch.nn.Parameter(torch.zeros(1))

    def training_step(self, batch, batch_idx):
        return (self.w**2).sum()

    def on_train_epoch_end(self):
        self.log("m", self.values[self.current_epoch])

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)

    def train_dataloader(self):
        return torch.utils.data.DataLoader(torch.zeros(1, 1))


def test_delayed_early_stopping_forgets_the_peak_before_start_epoch():
    """A peak at epoch 0, then a rise from start_epoch 2 on that never reaches it: the run stops
    `patience` epochs after the best epoch since start_epoch (4), not at start_epoch + patience − 1
    (3), where the early peak would still be the reference."""
    values = [10.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0]
    es = DelayedEarlyStopping(start_epoch=2, monitor="m", mode="max", patience=2, check_on_train_epoch_end=True)
    trainer = lt.Trainer(
        max_epochs=len(values), callbacks=[es], logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False, accelerator="cpu",
    )
    trainer.fit(_Scripted(values))
    assert es.stopped_epoch == 6 and float(es.best_score) == 3.0
