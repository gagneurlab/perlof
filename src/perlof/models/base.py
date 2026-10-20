"""The model-independent part of the summary-statistic models.

Variant k in gene j has an estimated effect β̂_k from the summary statistics (stored
under the batch key "phenotypes", a name inherited from the WES code). Every model
predicts it as

    ŷ_k = β1_j · φ_k + b_j,

with β1_j the gene's pLoF anchor (so φ is in pLoF-equivalent units) and b_j a
learned per-gene bias. β1_j is fixed at the mean effect of the gene's pLoF variants, or,
with `beta1_free`, a learned parameter that starts there (a model that offers it then
needs a penalty that fixes the scale of φ, e.g. `PerLoFModel`'s `anchor_penalty`). Models differ only in how they compute φ_k from the variant's
annotations: a subclass of `SumStatModelBase` implements `_score`, and the base does
the rest (loss, pooling to genes, validation metrics, optimizer).

`prepare_data_sumstats` lays the batch out so that the masked MSE in `training_step`
is exactly the inverse-variance-weighted summary-statistic loss (see docs/method.md).
"""

import logging
from typing import Optional

import pytorch_lightning as lt
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class _GeneMetricsMixin:
    """Pooling to genes and the per-gene validation metrics, shared by
    every sumstat model (`SumStatModelBase`) and `VariantScoreModelV1`."""

    def _scatter_to_genes(self, phi: torch.Tensor, batch: dict) -> torch.Tensor:
        """Sum of the variant scores per (sample, gene), [S, G].

        In the summary-statistic batches one sample is one variant, so each row holds
        a single variant's φ in its gene's column.
        """
        S, G = batch["phenotypes"].shape
        flat_idx = (
            batch["variant_sample_idx"].long() * G + batch["variant_gene_idx"].long()
        )
        scores = phi.new_zeros(S * G).index_add_(0, flat_idx, phi)
        return scores.view(S, G)

    def _gene_metrics(self, scores, y_true, mask, beta1) -> dict:
        """The per-gene metrics of `on_validation_epoch_end`, without the prefix.

        `mask` may be the val batch's bool mask or the train batch's float weights.
        All genes are computed at once with segment sums over the variants; genes
        with fewer than 2 variants are left out.
        """
        rows, gene = (mask > 0).nonzero(as_tuple=True)
        # float32: under bf16-mixed the scores arrive as bf16
        y = y_true[rows, gene].float()
        s = scores[rows, gene].float()
        G = y_true.shape[1]
        counts = torch.bincount(gene, minlength=G)
        ok = counts >= 2
        if not ok.all():
            logger.warning(f"{int((~ok).sum())} gene(s) with fewer than 2 variants; skipped")

        metrics = {
            "avg_abs_correlation": _segment_pearson(y, s, gene, counts)[ok].abs().mean()
        }
        if beta1 is None:
            return metrics
        beta1 = beta1.float()
        # Sign-aligned with the score and comparable across genes
        y_rel = y * beta1.sign()[gene]
        y_beta_rel = y / beta1[gene]
        metrics["avg_correlation"] = _segment_pearson(y_rel, s, gene, counts)[ok].nanmean()
        metrics["avg_spearman"] = _segment_pearson(
            _segment_rank(y_rel, gene, counts), _segment_rank(s, gene, counts), gene, counts
        )[ok].nanmean()

        top_k = self.hparams.val_top_k
        big = counts > top_k  # with <= k variants this is just the gene mean
        if big.any():
            # the k top-scored variants of each gene; ties broken by row order
            order = _sort_by_group(-s, gene)
            top = _position_in_group(gene[order], counts) < top_k
            g_top = gene[order][top]
            for key, values in [("effect", y_rel), ("rel_effect", y_beta_rel)]:
                mean = y.new_zeros(G).index_add_(0, g_top, values[order][top]) / top_k
                metrics[f"avg_top{top_k}_{key}"] = mean[big].mean()
        return metrics


class SumStatModelBase(_GeneMetricsMixin, lt.LightningModule):
    """Training, validation and optimizer of a sumstat model; φ comes from `_score`.

    A subclass calls, in its `__init__`, `save_hyperparameters` (with at least
    `optimizer` and `val_top_k` among its arguments, and `gene_bias`, `gene_bias_l2`
    if it offers them) and, after its own modules, `_init_gene_level`. It implements

    * `_score(annotations, q=None) -> (phi, penalties, extras)`: φ [V]; the penalties
      as {name: (weight, value)}, added to the loss as weight·value in order and
      logged unweighted as `train_<name>`; extras, per-variant tensors [V, ...]
      collected over the validation batches.
    * `_epoch_metrics(cat, keys) -> dict`: the model's own validation metrics from the
      extras (`cat(key)` concatenates one over the batches, `keys` are the extras'
      keys), logged as `val_<name>`. Scalars only.
    * `_param_groups(weight_decay) -> list`: the AdamW parameter groups.
    * optionally `_batch_penalties(phi, batch) -> dict`: penalties that need the batch.
    """

    def _init_gene_level(self, n_genes: int, betas=None, gene_bias: str = "free", beta1_free: bool = False,
                         beta1_warmup_epochs: int = 0):
        """β1_j (a buffer, restored from the checkpoint's weights; with `beta1_free` a
        parameter without weight decay, initialised at `betas`, under the same state-dict
        key) and b_j: learned ("free", "shrunk") or fixed at 0 ("zero"). A free β1 stays at
        its init for the first `beta1_warmup_epochs` epochs (`_beta1`). Call last in
        `__init__`: b_j's init draws from the global RNG."""
        self._beta1_warmup_epochs = beta1_warmup_epochs
        init = torch.zeros(n_genes) if betas is None else torch.as_tensor(betas, dtype=torch.float32).clone()
        if beta1_free:
            self.beta1 = nn.Parameter(init)
            # the data anchors, for the val_beta1_* metrics; not in the checkpoint
            self.register_buffer("beta1_init", init.clone(), persistent=False)
        else:
            self.register_buffer("beta1", init)
        if gene_bias == "zero":
            self.register_buffer("b_j", torch.zeros(n_genes))
        else:
            self.b_j = nn.Parameter(torch.randn(n_genes) * 0.01)
        self.validation_step_outputs = []
        # set by `train_once` from the batch dict's "calib" entry, if any
        self.calib_batch = None
        # the train batches of the current epoch (one with full-batch training, one
        # per gene batch otherwise), scored in eval mode for the train_* metrics
        self._train_batches = []

    def _beta1(self) -> torch.Tensor:
        """β1 as the loss sees it: detached (no gradient, so the optimizer leaves it at
        its init) during a free β1's warm-up epochs."""
        warmup = getattr(self, "_beta1_warmup_epochs", 0)
        # _trainer: `self.trainer` raises outside a Trainer (training_step called directly)
        if warmup and getattr(self, "_trainer", None) is not None and self.current_epoch < warmup:
            return self.beta1.detach()
        return self.beta1

    @classmethod
    def needs_gene_features(cls, config: dict) -> bool:
        """Whether a model built from `config` (constructor kwargs, or a checkpoint's
        hparams) reads the gene features q_j, i.e. whether `train_once` has to attach
        them to the batches and `run_burdens vep` has to look them up by gene id."""
        return config.get("gene_term", "none") != "none"

    # --- to implement ----------------------------------------------------------
    def _score(self, annotations: torch.Tensor, q: Optional[torch.Tensor] = None):
        raise NotImplementedError

    def _epoch_metrics(self, cat, keys) -> dict:
        return {}

    def _batch_penalties(self, phi: torch.Tensor, batch: dict) -> dict:
        """Penalties that need the batch (gene index, weights), as `_score`'s:
        {name: (weight, value)}. None by default."""
        return {}

    def _param_groups(self, weight_decay: float) -> list:
        raise NotImplementedError

    # --- shared ----------------------------------------------------------------
    def gene_scores(self, batch: dict) -> torch.Tensor:
        """Sum of the variant scores per (sample, gene), [S, G]."""
        phi, _, _ = self._score(batch["annotations"], q=batch.get("gene_features"))
        return self._scatter_to_genes(phi, batch)

    def forward(self, batch: dict) -> torch.Tensor:
        return self.gene_scores(batch)

    def on_train_epoch_start(self):
        self._train_batches = []

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        # a batch seen again starts a new epoch (the full-batch loader returns the same
        # dict every step, also when training_step is called outside Lightning)
        if any(b is batch for b in self._train_batches):
            self._train_batches = []
        self._train_batches.append(batch)
        phi, penalties, _ = self._score(batch["annotations"], q=batch.get("gene_features"))
        penalties = {**penalties, **self._batch_penalties(phi, batch)}
        # ŷ = β1·φ + b per gene; the mask carries the weights w_k / W_j
        beta1 = self._beta1()
        y_hat = self._scatter_to_genes(phi, batch) * beta1 + self.b_j
        mask = batch["phenotype_mask"]
        squared_error = (batch["phenotypes"] - y_hat) ** 2
        mse = (squared_error * mask).sum() / mask.sum().clamp(min=1)
        loss = mse
        if "beta1_var" in batch:
            # Errors in variables: with beta1 = b1 + e, Var(e) = v1, the expected squared
            # error is that of the true anchor plus v1·φ². Taking it off makes the loss
            # unbiased for the true anchor's, with the minimiser Σ w β̂ β1 / Σ w (β1² − v1)
            # (the pooled ratio of the calibration metrics) instead of the attenuated
            # Σ w β̂ β1 / Σ w β1². Not on the anchor's own variants: β1 is their mean, so
            # their uncorrected minimiser is already 1. v1 is capped at ANCHOR_VAR_CAP·β1²,
            # which keeps the loss bounded below for a gene whose anchor is mostly noise.
            v1 = torch.minimum(batch["beta1_var"], ANCHOR_VAR_CAP * beta1**2)
            off_anchor = (~batch["anchor_row"]).to(mask.dtype)[:, None]
            scores = self._scatter_to_genes(phi, batch)
            correction = (v1 * scores**2 * mask * off_anchor).sum() / mask.sum().clamp(min=1)
            loss = loss - correction
            self.log("train_anchor_var_correction", correction, on_step=True, on_epoch=True, batch_size=batch["n_samples"])
        for weight, value in penalties.values():
            loss = loss + weight * value
        n = batch["n_samples"]
        if self.hparams.get("gene_bias", "free") == "shrunk":
            gene_bias_penalty = self.b_j.pow(2).sum()
            loss = loss + self.hparams.gene_bias_l2 * gene_bias_penalty
            self.log(
                "train_gene_bias_penalty",
                gene_bias_penalty,
                on_step=True,
                on_epoch=True,
                batch_size=n,
            )
        if torch.isnan(loss):
            raise RuntimeError("NaNs found in training loss")
        # Same two names as the original DeepSet model, so the wandb panels of earlier
        # runs line up. Do not rename. Both are the MSE alone, without the penalties.
        self.log("train_L_Single_MSE", mse, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_MSE", mse, on_step=True, on_epoch=True, batch_size=n)
        # the penalties unweighted
        for name, (_, value) in penalties.items():
            self.log(f"train_{name}", value, on_step=True, on_epoch=True, batch_size=n)
        return loss

    def configure_optimizers(self):
        """AdamW over `_param_groups`; the lr is multiplied by "lr_decay" every
        "lr_decay_every" steps (no warmup)."""
        cfg = self.hparams.optimizer or {}
        optimizer = torch.optim.AdamW(
            self._param_groups(cfg.get("weight_decay", 0.01)), lr=cfg.get("lr", 1e-4)
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=cfg.get("lr_decay_every", 300),
            gamma=cfg.get("lr_decay", 0.99),
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def validation_step(self, batch: dict, batch_idx: int):
        phi, _, extras = self._score(batch["annotations"], q=batch.get("gene_features"))
        self.validation_step_outputs.append(
            {
                "scores": self._scatter_to_genes(phi, batch),
                "y_true": batch["phenotypes"],
                "mask": batch["phenotype_mask"],
                # the val genes' pLoF anchors; they orient y_true for the rank metrics
                "beta1": batch.get("beta1"),
                # per-variant φ, effects and weights, for val_MSE_epoch
                "phi": phi,
                "target": batch.get("target"),
                "weight": batch.get("weight"),
                "gene_idx": batch["variant_gene_idx"],
                "extras": extras,
            }
        )

    def on_validation_epoch_end(self):
        """Per-gene agreement between the variant scores and the measured effects,
        on the val genes (`val_*`) and, once training has started, on the train genes
        (`train_*`, scored in eval mode, so without dropout).

        Per gene j, β̂_k·sign(β1_j) is the effect sign-aligned with the gene's pLoF
        effect, and β̂_k / β1_j the effect as a fraction of it. Each metric is a mean
        over genes; genes with a NaN value (constant scores) are left out of the
        signed correlations.

        * avg_abs_correlation: |Pearson r(β̂_k, φ_k)|.
        * avg_correlation: Pearson r(β̂_k·sign(β1_j), φ_k), signed: a gene where φ ranks
          variants against the direction of its pLoF effect counts negatively.
        * avg_spearman: Spearman r(β̂_k·sign(β1_j), φ_k).
        * avg_top{k}_effect: mean β̂_k·sign(β1_j) of the gene's k top-scored variants,
          in the (per-trait standardised) units of the effects.
        * avg_top{k}_rel_effect: mean β̂_k / β1_j of the gene's k top-scored variants,
          i.e. as a fraction of the gene's pLoF effect, comparable across genes.
        * val_MSE_epoch: the training objective on the val genes, the IVW-weighted
          per-gene MSE of ŷ = β1_j·φ + b̂_j. Val genes have no learned b_j, so b̂_j
          is the closed-form optimum, the weighted mean residual of the gene.

        Plus the model's own val metrics, see the subclass's `_epoch_metrics`. The two
        top-k metrics are computed only for genes with more than k variants.
        """
        outputs = self.validation_step_outputs
        cat = lambda k: torch.cat([o[k] for o in outputs])  # noqa: E731
        metrics = self._gene_metrics(
            cat("scores"), cat("y_true"), cat("mask"), outputs[0]["beta1"]
        )
        cat_extra = lambda k: torch.cat([o["extras"][k] for o in outputs])  # noqa: E731
        metrics.update(self._epoch_metrics(cat_extra, outputs[0]["extras"].keys()))
        if outputs[0]["target"] is not None and outputs[0]["weight"] is not None:
            metrics["MSE_epoch"] = _ivw_mse_free_bias(
                cat("phi"), cat("target"), cat("weight"), cat("gene_idx"),
                outputs[0]["beta1"],
            )
        outputs.clear()

        if self.calib_batch is not None:
            metrics.update(self._calibration_metrics())

        for name, value in metrics.items():
            self.log(f"val_{name}", value)

        if self._train_batches:
            # every row is one variant in its gene's column, so the batches of an
            # epoch concatenate to the full training set (in some row order)
            batches = self._train_batches
            with torch.no_grad():
                scores = torch.cat([self.gene_scores(b) for b in batches])
            train_metrics = self._gene_metrics(
                scores,
                torch.cat([b["phenotypes"] for b in batches]),
                torch.cat([b["phenotype_mask"] for b in batches]),
                batches[0].get("beta1"),
            )
            for name, value in train_metrics.items():
                self.log(f"train_{name}", value)


    def _calibration_metrics(self) -> dict:
        """calib_crit and calib_ece_<group> of the calibration batch (see
        `calibration_criterion`), scored in eval mode with the weights being validated."""
        batch = {
            k: v.to(self.device) if torch.is_tensor(v) else v for k, v in self.calib_batch.items()
        }
        self.calib_batch = batch  # moved once
        with torch.no_grad():
            phi, _, _ = self._score(batch["annotations"])
        crit, ece = calibration_criterion(
            phi, batch["y"], batch["ww"], batch["wc"], batch["gene_idx"], batch["groups"]
        )
        metrics = {"calib_crit": crit}
        for name, value in zip(batch["group_names"], ece):
            metrics[f"calib_ece_{name}"] = value
        return metrics


# cap of the anchor's sampling variance in the corrected loss, as a share of beta1²
ANCHOR_VAR_CAP = 0.5

# score bins of the calibration criterion: < 0, ten of width 0.1, >= 1
CALIB_EDGES = tuple(round(0.1 * i, 1) for i in range(11))
CALIB_MIN_GENES = 20


def calibration_criterion(phi, y, ww, wc, gene_idx, groups):
    """(crit, ece [n_groups]): calibration of φ against y = β̂/β1 over equal-width score
    bins, every bin counted equally.

    Per group (a column of `groups` [V, n_groups], bool) and score bin: predicted =
    Σ ww φ / Σ ww, observed = Σ ww y / Σ wc (ww = w β1², wc = w (β1² − v1), the pooled
    ratio with its correction for the sampling variance of β1); ece = the mean
    |observed − predicted| over the bins with at least CALIB_MIN_GENES genes (NaN for a
    group with none); crit = the mean ece of the groups that have one.
    """
    phi, y, ww, wc = phi.double(), y.double(), ww.double(), wc.double()
    edges = torch.tensor(CALIB_EDGES, dtype=phi.dtype, device=phi.device)
    n_bins = edges.numel() + 1
    bins = torch.bucketize(phi, edges, right=True)
    n_genes = int(gene_idx.max()) + 1 if gene_idx.numel() else 0
    ece = []
    for k in range(groups.shape[1]):
        m = groups[:, k]
        b = bins[m]
        seg = lambda v: phi.new_zeros(n_bins).index_add_(0, b, v[m])  # noqa: E731
        present = torch.zeros(n_genes, n_bins, dtype=torch.bool, device=phi.device)
        present[gene_idx[m], b] = True
        valid = present.sum(0) >= CALIB_MIN_GENES
        err = (seg(ww * y) / seg(wc) - seg(ww * phi) / seg(ww)).abs()
        ece.append(err[valid].mean() if valid.any() else phi.new_tensor(float("nan")))
    ece = torch.stack(ece).float()
    return ece.nanmean(), ece


def _ivw_mse_free_bias(phi, target, weight, gene_idx, beta1) -> torch.Tensor:
    """Mean over genes of Σ_k w_k (β̂_k − β1_j·φ_k − b̂_j)² / Σ_k w_k, where b̂_j is
    the gene's weighted mean residual (the b_j that minimises the gene's term)."""
    phi, target, weight = phi.float(), target.float(), weight.float()
    gene_idx = gene_idx.long()
    G = beta1.shape[0]
    resid = target - beta1[gene_idx].float() * phi
    total_w = weight.new_zeros(G).index_add_(0, gene_idx, weight)
    b_hat = weight.new_zeros(G).index_add_(0, gene_idx, weight * resid) / total_w
    sq = weight * (resid - b_hat[gene_idx]) ** 2
    per_gene = weight.new_zeros(G).index_add_(0, gene_idx, sq) / total_w
    return per_gene[total_w > 0].mean()


def _sort_by_group(values: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
    """Permutation that sorts by group, then by value within the group (stable)."""
    order = torch.argsort(values, stable=True)
    return order[torch.argsort(group[order], stable=True)]


def _position_in_group(sorted_group: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """0-based position of each element within its group, for elements sorted by
    group; `counts` are the group sizes."""
    starts = counts.cumsum(0) - counts
    return torch.arange(sorted_group.numel(), device=sorted_group.device) - starts[sorted_group]


def _segment_pearson(a, b, group, counts) -> torch.Tensor:
    """Pearson r(a, b) within each group, [G]; NaN for a constant group."""
    G = counts.numel()
    n = counts.clamp(min=1).to(a.dtype)
    seg_sum = lambda v: a.new_zeros(G).index_add_(0, group, v)  # noqa: E731
    a = a - (seg_sum(a) / n)[group]
    b = b - (seg_sum(b) / n)[group]
    r = seg_sum(a * b) / torch.sqrt(seg_sum(a * a) * seg_sum(b * b))
    return r.clamp(-1, 1)  # as torch.corrcoef; NaN stays NaN


def _segment_rank(x: torch.Tensor, group: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """1-based ranks within each group, ties averaged (scipy's
    `rankdata(method="average")` per group).

    Ties matter here: variants with identical annotations get identical scores.
    """
    order = _sort_by_group(x, group)
    xs, gs = x[order], group[order]
    new_tie = torch.ones_like(xs, dtype=torch.bool)
    new_tie[1:] = (gs[1:] != gs[:-1]) | (xs[1:] != xs[:-1])
    tie_id = new_tie.cumsum(0) - 1
    pos = _position_in_group(gs, counts).to(x.dtype)
    # every member of a tie group gets the mean of the group's positions
    n_ties = int(tie_id[-1]) + 1 if xs.numel() else 0
    tie_sum = x.new_zeros(n_ties).index_add_(0, tie_id, pos)
    tie_n = x.new_zeros(n_ties).index_add_(0, tie_id, torch.ones_like(pos))
    ranks = torch.empty_like(x)
    ranks[order] = (tie_sum / tie_n)[tie_id] + 1
    return ranks
