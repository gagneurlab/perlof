"""`PerlofBinaryModel`: PERLoF's φ trained on a binary variant objective (AVI's rare vs common,
CADD's simulated vs human-derived) instead of the Genebass summary statistics.

Everything that turns annotations into φ is `PerlofModel`'s, unchanged: the annotation classes,
the monotone score tower with its context gates, the head, `free_skip` with its l2, the score
clamp, the dropouts, and the score signs (given: PERLoF's, `score_signs` in the configs). What
changes is what φ is fitted to:

    logit_k = φ_k,   L = mean_k BCE(σ(φ_k), y_k) + λ_free · mean φ_free²

- every variant weighs the same (the training sets are class-balanced by resampling);
- φ's head has a free bias, the intercept;
- no genes: no β1, no b_j, no anchor penalty, so φ is a log-odds, not a fraction of a pLoF effect;
- the learning rate rises linearly from 0 over `warmup_steps` optimizer steps, then is multiplied
  by `optimizer.lr_decay` every `optimizer.lr_decay_every` steps (AVI: 75, 0.99, 300).

Validation (the whole val set at each epoch end), logged as val_<name>: bce, auprc (average
precision), auroc, auroc_<class> per consequence class (`CONSEQUENCE_CLASSES`) with both labels,
and PerlofModel's own, free_rms.

Importing this module registers the class in `perlof.models.MODEL_REGISTRY` as "perlof_binary",
so `perlof.scoring` loads its checkpoints like a PerlofModel's.
"""

from collections.abc import Mapping, Sequence
from typing import Optional

import torch
import torch.nn.functional as F

from perlof.models import MODEL_REGISTRY
from perlof.models.perlof import PerlofModel

# the consequence classes of val_auroc_<class>: a variant is in the first class one of whose
# columns is set, "other" if none is
CONSEQUENCE_CLASSES = {
    "plof": (
        "consequence_stop_gained",
        "consequence_frameshift_variant",
        "consequence_splice_acceptor_variant",
        "consequence_splice_donor_variant",
    ),
    "missense": ("consequence_missense_variant",),
    "inframe_indel": ("consequence_inframe_insertion", "consequence_inframe_deletion"),
    "splice_region": ("consequence_splice_region_variant",),
    "synonymous": ("consequence_synonymous_variant",),
}
OTHER = "other"


def _sort_by_group(values: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
    """Permutation that sorts by group, then by value within the group (stable)."""
    order = torch.argsort(values, stable=True)
    return order[torch.argsort(group[order], stable=True)]


def _position_in_group(sorted_group: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """0-based position of each element within its group, for elements sorted by
    group; `counts` are the group sizes."""
    starts = counts.cumsum(0) - counts
    return torch.arange(sorted_group.numel(), device=sorted_group.device) - starts[sorted_group]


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


def average_precision(score: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Average precision (AUPRC) of `score` for `label` == 1: the mean, over the positives, of
    the precision at their rank (ties: the precision at the end of the tie group, as
    sklearn's `average_precision_score`)."""
    score, label = score.double(), label.double()
    order = torch.argsort(score, descending=True, stable=True)
    s, y = score[order], label[order]
    tp = torch.cumsum(y, 0)
    # the end of each tie group: precision and recall are only defined there
    last = torch.ones_like(s, dtype=torch.bool)
    last[:-1] = s[1:] != s[:-1]
    tp, n = tp[last], torch.nonzero(last).squeeze(-1).double() + 1
    precision = tp / n
    recall_step = torch.diff(tp, prepend=tp.new_zeros(1)) / tp[-1].clamp(min=1)
    return (precision * recall_step).sum()


def auroc(score: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Area under the ROC curve (Mann-Whitney, ties counted half); NaN without both labels."""
    label = label.bool()
    n1, n0 = label.sum().double(), (~label).sum().double()
    if n1 == 0 or n0 == 0:
        return score.new_tensor(float("nan"), dtype=torch.float64)
    group = torch.zeros_like(label, dtype=torch.long)
    ranks = _segment_rank(score.double(), group, torch.tensor([label.numel()], device=score.device))
    return (ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


class PerlofBinaryModel(PerlofModel):
    model_class_name = "perlof_binary"

    def __init__(
        self,
        annotations: Sequence[str],
        n_genes: int = 0,
        betas: Optional[torch.Tensor] = None,
        sign_batch: Optional[dict] = None,
        score_signs: Optional[Mapping[str, float]] = None,
        warmup_steps: int = 0,
        beta1_free: bool = False,
        beta1_warmup_epochs: int = 0,
        anchor_penalty: Optional[float] = None,
        model_class: str = "perlof_binary",
        **kwargs,
    ):
        """PerlofModel's arguments (see there), with these differences:

        score_signs: required, {score: ±1}: the signs come from the PERLoF model whose architecture
            this is, not from this objective's data.
        sign_batch: {"annotations": the (standardised) training annotations}, for lo / hi of the
            monotone scores where `score_transform_stats` is not given.
        warmup_steps: the linear learning-rate warm-up (AVI: 75).
        n_genes, betas, beta1_free, beta1_warmup_epochs, anchor_penalty: no genes, so 0 / None /
            False / 0 / None; anything else is refused.
        """
        if score_signs is None:
            raise ValueError("PerlofBinaryModel needs score_signs (PERLoF's)")
        if n_genes or betas is not None or beta1_free or beta1_warmup_epochs or anchor_penalty is not None:
            raise ValueError(
                "PerlofBinaryModel has no genes: n_genes 0, no betas, beta1_free false, beta1_warmup_epochs 0, "
                "anchor_penalty null"
            )
        if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int) or warmup_steps < 0:
            raise ValueError(f"warmup_steps must be an integer >= 0, not {warmup_steps!r}")
        super().__init__(
            annotations,
            n_genes=0,
            betas=None,
            sign_batch=sign_batch,
            score_signs=score_signs,
            beta1_free=False,
            beta1_warmup_epochs=0,
            anchor_penalty=None,
            model_class=model_class,
            **kwargs,
        )
        # PerlofModel's save_hyperparameters does not see this class's own argument
        self.hparams["warmup_steps"] = warmup_steps
        # the consequence class of each variant, for val_auroc_<class>
        annotations = list(annotations)
        self.class_names = [*CONSEQUENCE_CLASSES, OTHER]
        for k, columns in enumerate(CONSEQUENCE_CLASSES.values()):
            self.register_buffer(
                f"class_idx_{k}",
                torch.tensor([annotations.index(c) for c in columns if c in annotations], dtype=torch.long),
                persistent=False,
            )

    def consequence_class(self, annotations: torch.Tensor) -> torch.Tensor:
        """[V] long: the index in `class_names` of each variant's consequence class."""
        cls = torch.full(
            (annotations.shape[0],), len(CONSEQUENCE_CLASSES), dtype=torch.long, device=annotations.device
        )
        # the first matching class wins, so assign from the last one up
        for k in reversed(range(len(CONSEQUENCE_CLASSES))):
            idx = getattr(self, f"class_idx_{k}")
            if idx.numel():
                cls[(annotations[:, idx] > 0.5).any(-1)] = k
        return cls

    # --- training ------------------------------------------------------------
    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        phi, penalties, _ = self._score(batch["annotations"])
        bce = F.binary_cross_entropy_with_logits(phi.float(), batch["label"].float())
        loss = bce
        for weight, value in penalties.values():
            loss = loss + weight * value
        if torch.isnan(loss):
            raise RuntimeError("NaNs found in training loss")
        n = batch["label"].numel()
        self.log("train_bce", bce, on_step=True, on_epoch=True, prog_bar=True, batch_size=n)
        for name, (_, value) in penalties.items():
            self.log(f"train_{name}", value, on_step=True, on_epoch=True, batch_size=n)
        return loss

    def configure_optimizers(self):
        """AdamW over PerlofModel's parameter groups; lr · (step + 1) / warmup_steps during the
        warm-up, then lr · lr_decay ** ⌊(step − warmup_steps) / lr_decay_every⌋."""
        cfg = self.hparams.optimizer or {}
        optimizer = torch.optim.AdamW(self._param_groups(cfg.get("weight_decay", 0.01)), lr=cfg.get("lr", 1e-3))
        warmup = self.hparams.warmup_steps
        decay, every = cfg.get("lr_decay", 1.0), cfg.get("lr_decay_every", 1000)

        def factor(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            return decay ** ((step - warmup) // every)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    # --- validation ----------------------------------------------------------
    def validation_step(self, batch: dict, batch_idx: int):
        phi, _, extras = self._score(batch["annotations"])
        self.validation_step_outputs.append(
            {"phi": phi.float(), "label": batch["label"], "cons_class": self.consequence_class(batch["annotations"]),
             "extras": extras}
        )

    def on_validation_epoch_end(self):
        outputs = self.validation_step_outputs
        cat = lambda k: torch.cat([o[k] for o in outputs])  # noqa: E731
        cat_extra = lambda k: torch.cat([o["extras"][k] for o in outputs])  # noqa: E731
        phi, label = cat("phi"), cat("label")
        metrics = {
            "bce": F.binary_cross_entropy_with_logits(phi, label.float()),
            "auprc": average_precision(phi, label),
            "auroc": auroc(phi, label),
        }
        cls = cat("cons_class")
        for k, name in enumerate(self.class_names):
            sel = cls == k
            if sel.any():
                value = auroc(phi[sel], label[sel])
                if not torch.isnan(value):
                    metrics[f"auroc_{name}"] = value
        metrics.update(self._epoch_metrics(cat_extra, outputs[0]["extras"].keys()))
        outputs.clear()
        for name, value in metrics.items():
            self.log(f"val_{name}", torch.as_tensor(value, dtype=torch.float32))


MODEL_REGISTRY[PerlofBinaryModel.model_class_name] = PerlofBinaryModel
