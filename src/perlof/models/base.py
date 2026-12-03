"""The summary-statistic objective, shared by the PERLoF model and anything built on its φ.

Variant k in unit j (a gene-trait pair) has an estimated effect β̂_k from the summary statistics
(stored under the batch key "phenotypes"). The model predicts it as

    ŷ_k = β1_j · φ_k,

with β1_j the unit's pLoF anchor (so φ is in pLoF-equivalent units): fixed at the mean effect of
the unit's pLoF variants, or, with `beta1_free`, a learned parameter that starts there (which then
needs a penalty that fixes the scale of φ, `PerlofModel`'s `anchor_penalty`). A subclass of
`SumStatModelBase` computes φ_k from the variant's annotations (`_score`); the base does the rest
(loss, pooling to units, validation metric, optimizer).

`perlof.sumstats_data.make_batch` lays the batch out so that the masked MSE in `training_step`
is exactly the inverse-variance-weighted summary-statistic loss (see docs/method.md).
"""

import logging

import pytorch_lightning as lt
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# the validation metric that selects the checkpoint and stops training (maximised)
OBJECTIVE = "val_avg_correlation"


class SumStatModelBase(lt.LightningModule):
    """Training, validation and optimizer of a sumstat model; φ comes from `_score`.

    A subclass calls, in its `__init__`, `save_hyperparameters` (with `optimizer` among its
    arguments) and, after its own modules, `_init_gene_level`. It implements

    * `_score(annotations) -> (phi, penalties, extras)`: φ [V]; the penalties as
      {name: (weight, value)}, added to the loss as weight·value in order and logged
      unweighted as `train_<name>`; extras, per-variant tensors [V, ...] collected over the
      validation batches.
    * `_epoch_metrics(cat, keys) -> dict`: the model's own validation metrics from the
      extras (`cat(key)` concatenates one over the batches, `keys` are the extras' keys),
      logged as `val_<name>`. Scalars only.
    * `_param_groups(weight_decay) -> list`: the AdamW parameter groups.
    * optionally `_batch_penalties(phi, batch) -> dict`: penalties that need the batch.
    """

    def _init_gene_level(self, n_genes: int, betas=None, beta1_free: bool = False, beta1_warmup_epochs: int = 0):
        """β1_j: a buffer, restored from the checkpoint's weights; with `beta1_free` a parameter
        without weight decay, initialised at `betas`, under the same state-dict key. A free β1
        stays at its init for the first `beta1_warmup_epochs` epochs (`_beta1`)."""
        self._beta1_warmup_epochs = beta1_warmup_epochs
        init = torch.zeros(n_genes) if betas is None else torch.as_tensor(betas, dtype=torch.float32).clone()
        if beta1_free:
            self.beta1 = nn.Parameter(init)
            # the data anchors, for val_beta1_rel_change; not in the checkpoint
            self.register_buffer("beta1_init", init.clone(), persistent=False)
        else:
            self.register_buffer("beta1", init)
        self.validation_step_outputs = []

    def _beta1(self) -> torch.Tensor:
        """β1 as the loss sees it: detached (no gradient, so the optimizer leaves it at
        its init) during a free β1's warm-up epochs."""
        warmup = getattr(self, "_beta1_warmup_epochs", 0)
        # _trainer: `self.trainer` raises outside a Trainer (training_step called directly)
        if warmup and getattr(self, "_trainer", None) is not None and self.current_epoch < warmup:
            return self.beta1.detach()
        return self.beta1

    # --- to implement ----------------------------------------------------------
    def _score(self, annotations: torch.Tensor):
        raise NotImplementedError

    def _epoch_metrics(self, cat, keys) -> dict:
        return {}

    def _batch_penalties(self, phi: torch.Tensor, batch: dict) -> dict:
        """Penalties that need the batch (unit index, weights), as `_score`'s:
        {name: (weight, value)}. None by default."""
        return {}

    def _param_groups(self, weight_decay: float) -> list:
        raise NotImplementedError

    # --- shared ----------------------------------------------------------------
    def _scatter_to_genes(self, phi: torch.Tensor, batch: dict) -> torch.Tensor:
        """φ in its unit's column, [V, U]: one row per variant, as `phenotypes`."""
        S, G = batch["phenotypes"].shape
        flat_idx = batch["variant_sample_idx"].long() * G + batch["variant_gene_idx"].long()
        return phi.new_zeros(S * G).index_add_(0, flat_idx, phi).view(S, G)

    def gene_scores(self, batch: dict) -> torch.Tensor:
        phi, _, _ = self._score(batch["annotations"])
        return self._scatter_to_genes(phi, batch)

    def forward(self, batch: dict) -> torch.Tensor:
        return self.gene_scores(batch)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        phi, penalties, _ = self._score(batch["annotations"])
        penalties = {**penalties, **self._batch_penalties(phi, batch)}
        # the mask carries the weights w_k / W_j
        y_hat = self._scatter_to_genes(phi, batch) * self._beta1()
        mask = batch["phenotype_mask"]
        squared_error = (batch["phenotypes"] - y_hat) ** 2
        mse = (squared_error * mask).sum() / mask.sum().clamp(min=1)
        loss = mse
        for weight, value in penalties.values():
            loss = loss + weight * value
        if torch.isnan(loss):
            raise RuntimeError("NaNs found in training loss")
        n = batch["n_samples"]
        # the MSE alone, and the penalties unweighted
        self.log("train_MSE", mse, on_step=True, on_epoch=True, prog_bar=True, batch_size=n)
        for name, (_, value) in penalties.items():
            self.log(f"train_{name}", value, on_step=True, on_epoch=True, batch_size=n)
        return loss

    def configure_optimizers(self):
        """AdamW over `_param_groups`; the lr is multiplied by "lr_decay" every
        "lr_decay_every" steps (no warmup)."""
        cfg = self.hparams.optimizer
        optimizer = torch.optim.AdamW(self._param_groups(cfg["weight_decay"]), lr=cfg["lr"])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg["lr_decay_every"], gamma=cfg["lr_decay"])
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def validation_step(self, batch: dict, batch_idx: int):
        phi, _, extras = self._score(batch["annotations"])
        self.validation_step_outputs.append(
            {
                "scores": self._scatter_to_genes(phi, batch),
                "y_true": batch["phenotypes"],
                "mask": batch["phenotype_mask"],
                # the val units' pLoF anchors; they orient y_true
                "beta1": batch["beta1"],
                # w_k, one per row, for val_MSE
                "weight": batch["weight"],
                "extras": extras,
            }
        )

    def on_validation_epoch_end(self):
        """val_avg_correlation, the checkpoint and early-stopping metric: the mean over the val
        units of Pearson r(β̂_k·sign(β1_j), φ_k), the effect sign-aligned with the unit's pLoF
        effect, so a unit where φ ranks variants against the direction of its pLoF effect counts
        negatively. Units with a NaN value (constant scores) are left out. Also val_MSE, the
        training loss's MSE on the val units (`avg_mse`, with the units' data anchors as β1),
        and the model's own val metrics, see the subclass's `_epoch_metrics`."""
        outputs = self.validation_step_outputs
        cat = lambda k: torch.cat([o[k] for o in outputs])  # noqa: E731
        metrics = {
            "avg_correlation": avg_correlation(cat("scores"), cat("y_true"), cat("mask"), outputs[0]["beta1"]),
            "MSE": avg_mse(cat("scores"), cat("y_true"), cat("mask"), outputs[0]["beta1"], cat("weight")),
        }
        cat_extra = lambda k: torch.cat([o["extras"][k] for o in outputs])  # noqa: E731
        metrics.update(self._epoch_metrics(cat_extra, outputs[0]["extras"].keys()))
        outputs.clear()
        for name, value in metrics.items():
            self.log(f"val_{name}", value)


def avg_correlation(scores, y_true, mask, beta1) -> torch.Tensor:
    """Mean over units of Pearson r(β̂_k·sign(β1_j), φ_k) (see `on_validation_epoch_end`); units
    with fewer than 2 variants are left out. All units at once, with segment sums."""
    rows, gene = (mask > 0).nonzero(as_tuple=True)
    # float32: under bf16-mixed the scores arrive as bf16
    y = y_true[rows, gene].float()
    s = scores[rows, gene].float()
    counts = torch.bincount(gene, minlength=y_true.shape[1])
    ok = counts >= 2
    if not ok.all():
        logger.warning(f"{int((~ok).sum())} unit(s) with fewer than 2 variants; skipped")
    y_rel = y * beta1.float().sign()[gene]
    return _segment_pearson(y_rel, s, gene, counts)[ok].nanmean()


def avg_mse(scores, y_true, mask, beta1, weight) -> torch.Tensor:
    """The training loss's MSE on other units: per unit the w-weighted mean of (β̂_k − β1_j·φ_k)²
    (the weights w_k / W_j of `perlof.sumstats_data.train_mask`), averaged over the units.
    `weight` [V] is w_k of each row of `scores`."""
    rows, gene = (mask > 0).nonzero(as_tuple=True)
    y = y_true[rows, gene].float()
    s = scores[rows, gene].float()
    w = weight[rows].float()
    G = y_true.shape[1]
    seg_sum = lambda v: y.new_zeros(G).index_add_(0, gene, v)  # noqa: E731
    total_w = seg_sum(w)
    err = seg_sum(w * (y - beta1.float()[gene] * s) ** 2) / total_w
    return err[total_w > 0].mean()


def _segment_pearson(a, b, group, counts) -> torch.Tensor:
    """Pearson r(a, b) within each group, [G]; NaN for a constant group."""
    G = counts.numel()
    n = counts.clamp(min=1).to(a.dtype)
    seg_sum = lambda v: a.new_zeros(G).index_add_(0, group, v)  # noqa: E731
    a = a - (seg_sum(a) / n)[group]
    b = b - (seg_sum(b) / n)[group]
    r = seg_sum(a * b) / torch.sqrt(seg_sum(a * a) * seg_sum(b * b))
    return r.clamp(-1, 1)  # as torch.corrcoef; NaN stays NaN
