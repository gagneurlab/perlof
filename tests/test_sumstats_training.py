import torch

from deeprvat2_sumstats.model import DeepSet
from deeprvat2_sumstats.sumstats_data import prepare_data_sumstats
from deeprvat2_sumstats.train_wes_hyperopt import train_once

from conftest import ANNOTATIONS


def test_batches(sumstats_config):
    batch_dict, betas, standardize_dict, variant_df, scales = prepare_data_sumstats(
        sumstats_config, ANNOTATIONS, seed_gene_val_frac=0.3
    )
    train, val = batch_dict["train"], batch_dict["val"]
    assert not set(train["genes"]) & set(val["genes"])
    assert betas.shape[0] == train["n_genes"]
    # float w_k / W_j mask on train sums to one per gene; boolean mask on val
    assert train["phenotype_mask"].dtype == torch.float32
    assert torch.isclose(
        train["phenotype_mask"].sum(), torch.tensor(float(train["n_genes"]))
    )
    assert val["phenotype_mask"].dtype == torch.bool
    # one trait per gene
    assert (
        variant_df.select("gene_id", "phenotype").unique()["gene_id"].is_unique().all()
    )


def test_batch_layout_encodes_sumstat_objective(sumstats_config):
    """Notebook cell 31: DeepSet.training_step's loss equals L_SumStat exactly."""
    batch_dict, betas, *_ = prepare_data_sumstats(sumstats_config, ANNOTATIONS)
    batch = batch_dict["train"]
    model = DeepSet(
        config=sumstats_config["model"]["config"],
        n_annotations=len(ANNOTATIONS),
        n_genes=batch["n_genes"],
        betas=betas,
        phi_only=True,
    )
    with torch.no_grad():
        scores = model.agg_model(batch)
        y_hat = scores * model.gene_weights_beta + model.bias_single_gene
        mask = batch["phenotype_mask"]
        stock = (((batch["phenotypes"] - y_hat) ** 2) * mask).sum() / mask.sum().clamp(
            min=1
        )

        gi = batch["variant_gene_idx"]
        phi = model.agg_model.score_variants(batch["annotations"]).reshape(-1)
        pred = batch["beta1"][gi] * phi + model.bias_single_gene[gi]
        w = batch["weight"]
        num = torch.zeros(batch["n_genes"]).index_add_(
            0, gi, w * (batch["target"] - pred) ** 2
        )
        den = torch.zeros(batch["n_genes"]).index_add_(0, gi, w)
        tex = (num / den).mean()

    assert torch.allclose(stock, tex, rtol=1e-5)


def test_train_once_smoke(sumstats_config, tmp_path):
    batch_dict, betas, standardize_dict, *_ = prepare_data_sumstats(
        sumstats_config, ANNOTATIONS
    )
    sumstats_config["run_name"] = "smoke"
    train_once(
        config=sumstats_config,
        batch_dict_all=batch_dict,
        betas=betas,
        anno_cols_all=ANNOTATIONS,
        log_dir=tmp_path / "logs",
        feature_groups=None,
        feature_group_sets=None,
        arch_presets=None,
        standardize_dict=standardize_dict,
        checkpoint_dir=tmp_path / "smoke",
        this_run=None,
    )
    assert (tmp_path / "smoke" / "best_model.ckpt").exists()
