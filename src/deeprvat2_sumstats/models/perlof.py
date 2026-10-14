"""`PerLoFModel`: φ monotone in the variant scores, each score scaled by a context gate.

The released configuration of `GatedMonoModel` (gated_mono.py) on its own, without the
options that configuration leaves off, and with a missing score at the true benign end
(`score_clamp`, see below). `PerLoFModel.from_gated_mono` turns a trained
`GatedMonoModel` of that configuration into this class with the same φ.

Variant k in gene j: ŷ_k = β1_j · φ_k (no per-gene bias); β1_j fixed at the gene's pLoF
anchor, or learned from there (`beta1_free`, see below). The config decides the
annotation classes (`partition_annotations`): c the consequence flags
(`consequence_columns`), s the monotone scores (`score_columns`), f the continuous
context features (`context_columns`), m all their NA flags, and m_s the NA flags of the
monotone scores (a zero column for a score without a flag):

    g     = T_ctx([c, m, f])                MLP (Linear → Dropout → activation per layer), no output Linear
    z_i   = clamp((sign_i s_i − lo_i) / (hi_i − lo_i), score_clamp), 0 where s_i is missing
    gate  = softplus(Γ [g, m_s] + γ)        [V, d_s], > 0; Γ = 0, γ = log(e − 1) at init, so gate ≡ 1; without m_s with na_in_gate: false
    x     = gate ⊙ z
    X_s   = T_s(x)                          tanh / mono_gelu hidden layers, all weights |W|, linear output of width score_dim; X_s = x with score_tower: false
    h     = H(g; X_s)                       every hidden layer: act(A_l g + |W_l| h_{l−1} + e_l), A_l unconstrained
    φ     = |w|ᵀ h_L + b  [+ |v|ᵀ x]        output layer: positive weights, no context; the skip |v|ᵀ x with score_skip
                                            (free_skip: an unconstrained φ_free([x, g]) instead, see below)

The scores arrive standardised by the data prep; lo_i / hi_i are the 0.1% / 99.9%
quantiles of the oriented score sign_i · s_i over the training variants where it is
observed, so z_i ≈ [0, 1] there. `score_clamp` [0, 1.5] bounds it (no path
extrapolates far; [0, .inf] leaves the top open: z > 1.5 is rare, ~2e-7 of the observed
genebass values) and puts 0, the value of a missing score, at the benign end: no observed
value counts as more benign than "missing". ([−0.5, 1.5] is `GatedMonoModel`'s clamp,
under which the lowest 0.1% of the observed values lie below a missing one.)

Monotonicity: φ is non-decreasing in sign_i · s_i for every observed score i, in every
context (every c, m and f), because

1. z_i is non-decreasing in sign_i · s_i (an increasing affine map, clamped);
2. the gate is > 0 and neither g nor m_s depends on s, so ∂x_i/∂z_i = gate_i > 0;
3. every weight on a path from x to φ is used as |W| (T_s, the h-path of every layer
   of H, H's output and the skip; `positive_parameters`);
4. every activation on that path is increasing (tanh, and `mono_gelu`), and dropout
   rescales by a non-negative factor.

sign_i is the sign of the pooled within-gene covariance of s_i with β̂_k/β1_j on the
training variants where score i is observed (`_score_signs`), unless `score_signs`
fixes it. The signs and lo / hi are stored in the hparams, so a checkpoint needs no
data.

Soft monotonicity (`mono_constraint: none`, perlof_search round 23): every weight is
used as it is (no |W|), so φ is not monotone by construction, and `mono_penalty` adds

    λ · mean over points p and observed scores i of relu(−D_i φ(p))²

to the loss, D_i φ the slope of φ in z_i: ∂φ/∂z_i ("grad", double backprop) or the
finite difference (φ(z + δ/2 e_i) − φ(z − δ/2 e_i)) / δ, z clamped to score_clamp ("fd").
In z, not in the raw score, so the scores share one scale; the gate is part of the slope
(a gate near 0 also satisfies it). The points: `n_points` of the batch's variants, and
as many of the same variants with each observed z_i drawn uniformly from score_clamp
(off the data, where the sweeps of notebooks/monotonicity_behaviour.ipynb look). A
missing score stays at 0 and is not penalised. The penalty's φ is computed without
the dropout of T_s and H (the network that scores variants) and in float32. "gelu"
(not monotone) is a valid activation of T_s and H only without the constraint.

Monotone core plus a free part (`free_skip`, perlof_search round 23b): the skip |v|ᵀ x is
replaced by a small unconstrained MLP over the gated scores and the context,

    φ = φ_mono + φ_free,   φ_free = MLP_free([x, g])   (GELU hidden layers, linear output)

φ_mono, everything else, keeps the hard constraint; φ_free can decrease in a score. The
penalty λ_free · mean φ_free² over the batch's variants (`train_free_l2`, logged also at λ_free
0) and the weight decay shrink it, so a departure from monotone has to pay for itself; its
size on the validation variants (`val_free_rms`, `val_free_rel_rms`) shows how much the data
wants one. Its output layer starts at out_scale · N(0, 1/d_in), as H's.

Free anchors (`beta1_free`, perlof_search round 26): β1_j is a parameter, initialised at
the anchor (the IVW mean β̂ of the gene's LOFTEE HC variants) and trained with φ (no
weight decay; the weight EMA averages it too). ŷ = β1 · φ then only fixes φ up to a common
factor (φ·c with β1/c fits as well), so the scale comes from `anchor_penalty`,

    "gene":   λ · mean_j (φ̄_j − 1)²        φ̄_j = Σ_k w_k φ_k / Σ_k w_k over gene j's anchor
    "global": λ · (mean_j φ̄_j − 1)²        variants k (`column`, sumstats.plof_col) in the batch
    "pooled": λ · (φ̄ − 1)²                 φ̄ = Σ_k w_k φ_k / Σ_k w_k over all anchor variants k
                                            of the batch, whatever their gene (round 27)

over the batch's genes that have anchor variants: per gene, every gene's LOFTEE HC
variants score 1 on average; global, only their mean over genes does; pooled, their mean
over variants (a gene with more anchor variants counts more). With `beta1_warmup_epochs`
β1 stays at the anchor for that many epochs, so φ is fitted first and β1 freed after. Also usable with
fixed anchors (round 14's `anchor_l2` of `GatedMonoModel` is "gene" with β1 fixed).
`val_beta1_rel_change` (mean |β1_j / β1_j^init − 1|) and `val_beta1_ratio_median` show
how far the anchors moved.

The weight EMA (`training.ema_decay`) averages the raw W, also of the
`positive_parameters`: a raw weight that keeps changing sign averages towards 0, which
shrinks the noisiest positive weights. `training.ema_abs_positive` averages |W|, the
weights the model computes with, instead; that gave scores about 4% more spread out and
lower calibration slopes at AC > 1 (perlof_search round 16).
"""

import logging
import math
from typing import Optional, Union
from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from deeprvat2_sumstats.models.annotation_classes import (
    mask_scores,
    partition_annotations,
    score_na_flags,
)
from deeprvat2_sumstats.models.base import SumStatModelBase

logger = logging.getLogger(__name__)

# consequence classes of the gate metrics: a variant is in the first class one of
# whose columns is set, "other" if none is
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

# a unit counts as saturated (tanh) or linear (mono_gelu) beyond this |pre-activation|
SATURATION = 3.0
# H's output weights and the skip's start at out_scale · N(0, 1/d_in): φ ≈ 0 at init
# instead of a sum of positive terms of order one (not exactly 0: |w| has no gradient there)
HEAD_OUT_SCALE = 0.01
LOG2 = math.log(2.0)
OPTIMIZER_KEYS = {"lr", "weight_decay", "lr_decay", "lr_decay_every"}
# lo_i / hi_i: these quantiles of each score's oriented observed training values
RANGE_QUANTILES = (0.001, 0.999)
# `GatedMonoModel`'s clamp of the range-scaled scores (`from_gated_mono`)
GATED_MONO_CLAMP = (-0.5, 1.5)


def mono_gelu(z: torch.Tensor) -> torch.Tensor:
    """softplus(z) − log 2 on the first ⌊w/2⌋ units, −softplus(−z) + log 2 on the
    rest: both increasing and 0 at 0, one convex and one concave, so the layer can
    bend either way."""
    k = z.shape[-1] // 2
    return torch.cat([F.softplus(z[..., :k]) - LOG2, LOG2 - F.softplus(-z[..., k:])], -1)


ACTIVATIONS = {"tanh": torch.tanh, "mono_gelu": mono_gelu, "gelu": F.gelu}
# the increasing ones; "gelu" dips below 0 for z < −0.75, so only with mono_constraint: none
MONOTONE_ACTIVATIONS = {"tanh", "mono_gelu"}
MONO_CONSTRAINTS = ("hard", "none")
# `mono_penalty`: its keys and their defaults ("type" and "weight" have none)
MONO_PENALTY_DEFAULTS = {"n_points": 4096, "delta": 0.1}
MONO_PENALTY_TYPES = ("grad", "fd")
# T_ctx's activation: it never sees the monotone scores, so any activation keeps φ monotone
CTX_ACTIVATIONS = {"leaky_relu": nn.LeakyReLU, "gelu": nn.GELU}
# `free_skip`: its keys and their defaults; the activations of its hidden layers
FREE_SKIP_DEFAULTS = {"hidden": [16], "activation": "gelu", "l2": 0.0}
FREE_ACTIVATIONS = {"gelu": nn.GELU, "tanh": nn.Tanh}
# `anchor_penalty`: its keys and their defaults ("weight" and "mode" have none); its modes
ANCHOR_PENALTY_DEFAULTS = {"column": "loftee_hc"}
ANCHOR_PENALTY_MODES = ("gene", "global", "pooled")


def _range(values: torch.Tensor) -> list:
    """[lo, hi] of one score's oriented values: its `RANGE_QUANTILES`, else (a point
    mass holding both) its min and max, else (a constant) a unit interval around it."""
    values = values.double()
    lo, hi = torch.quantile(values, torch.tensor(RANGE_QUANTILES, dtype=torch.float64)).tolist()
    if not hi > lo:
        lo, hi = float(values.min()), float(values.max())
    if not hi > lo:
        lo, hi = lo - 0.5, lo + 0.5
    return [lo, hi]


def _score_signs(
    s: torch.Tensor,
    observed: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    beta1: torch.Tensor,
    gene_idx: torch.Tensor,
) -> list:
    """sign_i of the pooled within-gene covariance of s_i with β̂_k/β1_j, over the
    variants where score i is observed.

    Within each gene both are centred on their weighted mean over those variants, with
    the loss weights w_k, and the covariances are summed over genes. A zero or
    undefined covariance (a constant score) gives +1. `s` [V, d] must already be
    masked (no NaN where `observed` [V, d] is False).
    """
    s = s.double()
    gene_idx = gene_idx.long()
    G = beta1.shape[0]
    y = (target.double() / beta1.double()[gene_idx])[:, None]
    w = weight.double()[:, None] * observed.double()  # [V, d]
    total_w = torch.zeros(G, s.shape[1], dtype=torch.float64).index_add_(0, gene_idx, w)
    a = w / torch.where(total_w > 0, total_w, 1.0)[gene_idx]  # sums to 1 per gene and score
    seg = lambda v: torch.zeros(G, s.shape[1], dtype=torch.float64).index_add_(0, gene_idx, v)  # noqa: E731
    s_mean, y_mean = seg(a * s), seg(a * y)
    cov = (a * (s - s_mean[gene_idx]) * (y - y_mean[gene_idx])).sum(0)
    return torch.where(cov < 0, -1.0, 1.0).tolist()


def _ctx_mlp(d_in: int, hidden: Sequence[int], dropout: float, activation: str) -> nn.Sequential:
    """T_ctx: Linear → Dropout → activation per layer, PyTorch's default init, no output
    Linear."""
    layers, d = [], d_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.Dropout(dropout), CTX_ACTIVATIONS[activation]()]
        d = h
    return nn.Sequential(*layers)


class MonoMLP(nn.Module):
    """y = MLP(x_free; x_mono) [V, d_out], non-decreasing in every x_mono column.

    Hidden layer l: z_l = dropout(act_l(|W_l| z_{l−1} + e_l + A_l x_free)), z_0 =
    x_mono; output y = |W_out| z_L + b. W_l and W_out are raw weights in `nn.Linear`s,
    used as |W| in `forward`. A_l, the free input's own Linear (no bias) of every hidden
    layer, is unconstrained; x_free does not enter the output layer. Activations are
    "tanh" or "mono_gelu", one per hidden layer. Raw weights start at N(0, 1/d_in) (d_in
    the layer's inputs, x_free included), the output layer's at N(0, out_scale²/d_in),
    biases at 0.
    """

    def __init__(
        self,
        d_free: int,
        d_mono: int,
        hidden: Sequence[int],
        d_out: int,
        activations: Sequence[str],
        dropout: float = 0.0,
        out_scale: float = 1.0,
        positive: bool = True,
    ):
        """positive=False: W_l and W_out are used as they are (no |W|), so y is not
        monotone by construction."""
        super().__init__()
        self.d_free = d_free
        self.positive = positive
        self.activations = list(activations)
        dims = [d_mono, *hidden]
        self.mono = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.free = nn.ModuleList(nn.Linear(d_free, h, bias=False) for h in hidden) if d_free else None
        self.out = nn.Linear(dims[-1], d_out)
        for l, layer in enumerate(self.mono):
            std = (layer.in_features + d_free) ** -0.5
            nn.init.normal_(layer.weight, std=std)
            nn.init.zeros_(layer.bias)
            if self.free is not None:
                nn.init.normal_(self.free[l].weight, std=std)
        nn.init.normal_(self.out.weight, std=out_scale * self.out.in_features**-0.5)
        nn.init.zeros_(self.out.bias)
        self.drop = nn.Dropout(dropout)

    def positive_parameters(self) -> list:
        """The raw weights used as |W| (none with positive=False)."""
        return [layer.weight for layer in [*self.mono, self.out]] if self.positive else []

    def _w(self, layer: nn.Linear) -> torch.Tensor:
        return layer.weight.abs() if self.positive else layer.weight

    def forward(self, x_free: Optional[torch.Tensor], x_mono: torch.Tensor, dropout: bool = True):
        """x_free [V, d_free] (None when d_free == 0), x_mono [V, d_mono] -> y
        [V, d_out] and the pre-activations of the hidden layers, a list of [V, h_l].
        dropout=False skips the dropout also in training mode."""
        z, pre = x_mono, []
        for l, layer in enumerate(self.mono):
            a = F.linear(z, self._w(layer), layer.bias)
            if self.free is not None:
                a = a + self.free[l](x_free)
            pre.append(a)
            z = ACTIVATIONS[self.activations[l]](a)
            z = self.drop(z) if dropout else z
        return F.linear(z, self._w(self.out), self.out.bias), pre


def _int_list(name, value, non_empty=False) -> list:
    if isinstance(value, (int, str)) or any(not isinstance(h, int) or h < 1 for h in value):
        raise ValueError(f"{name} must be a list of integers >= 1, not {value!r}")
    if non_empty and not value:
        raise ValueError(f"{name} must have at least one layer")
    return list(value)


def _activations(name, value, hidden) -> list:
    """One activation per layer of `hidden`; a string stands for every layer."""
    value = [value] * len(hidden) if isinstance(value, str) else list(value)
    if len(value) != len(hidden) or any(a not in ACTIVATIONS for a in value):
        raise ValueError(
            f"{name} must be one of {list(ACTIVATIONS)}, or a list with one per layer ({hidden!r}), not {value!r}"
        )
    return value


class PerLoFModel(SumStatModelBase):
    model_class_name = "perlof"

    def __init__(
        self,
        annotations: Sequence[str],
        n_genes: int,
        betas: Optional[torch.Tensor] = None,
        sign_batch: Optional[dict] = None,
        consequence_columns: Sequence[str] = ("consequence_", "is_insertion", "is_deletion"),
        score_columns: Sequence[str] = (),
        context_columns: Sequence[str] = (),
        exclude_columns: Sequence[str] = (),
        na_suffix: str = "_is_na",
        score_signs: Optional[Mapping[str, float]] = None,
        score_transform_stats: Optional[Mapping[str, Sequence[float]]] = None,
        score_clamp: Sequence[float] = (0.0, 1.5),
        na_in_gate: bool = True,
        score_tower: bool = True,
        score_skip: bool = True,
        score_hidden: Sequence[int] = (32,),
        score_activation: Union[str, Sequence[str]] = "tanh",
        score_dim: int = 4,
        ctx_hidden: Sequence[int] = (8, 8, 8, 8),
        ctx_dropout: float = 0.2,
        ctx_activation: str = "gelu",
        head_hidden: Sequence[int] = (32, 32),
        head_activation: Union[str, Sequence[str]] = ("tanh", "mono_gelu"),
        mono_dropout: float = 0.2,
        mono_constraint: str = "hard",
        mono_penalty: Optional[Mapping] = None,
        free_skip: Optional[Mapping] = None,
        beta1_free: bool = False,
        beta1_warmup_epochs: int = 0,
        anchor_penalty: Optional[Mapping] = None,
        optimizer: Optional[dict] = None,
        metrics: Optional[dict] = None,
        annotation_standardize_dict: Optional[dict] = None,
        val_top_k: int = 5,
        model_class: str = "perlof",
    ):
        """
        annotations: names of the annotation columns, in batch order.
        n_genes: number of training genes.
        betas: the training genes' pLoF anchors β1_j ([n_genes]). Only needed for training; a loaded checkpoint restores them from its weights.
        sign_batch: the training batch, for the signs and lo / hi of the monotone scores where `score_signs` / `score_transform_stats` are not given. Not stored; the signs and lo / hi are.
        consequence_columns: name prefixes of the consequence flags c (NA flags of no score, e.g. `loftee2_is_na`, included where named), see `partition_annotations`.
        score_columns: name prefixes of the monotone scores s: φ is non-decreasing in sign_i · s_i for each. At least one.
        context_columns: name prefixes of the continuous context features f: inputs of T_ctx, unconstrained. A column can't be both a score and a context column.
        exclude_columns, na_suffix: columns dropped first, and the suffix of the NA flags m (of the scores and the context columns), see `partition_annotations`.
        score_signs: {score: ±1} for every monotone score; None: the data sign from `sign_batch`.
        score_transform_stats: {score: [lo, hi]} of the oriented score; None: from `sign_batch`.
        score_clamp: [low, high] bounds of the range-scaled score z, low <= 0 < high; high may be .inf (no upper bound, not with mono_penalty). A missing score is 0: with low = 0 no observed value lies below it.
        na_in_gate: feed the monotone scores' NA flags m_s to the gate (off: the gate sees g only; a missing score is 0, so its own gate has no effect either way, and g has seen every NA flag).
        score_tower: pass x through T_s before the head (off: the head reads x directly, no bottleneck of width score_dim).
        score_skip: add the direct path |v|ᵀ x from the gated scores to φ (v starts small, as H's output weights).
        score_hidden: widths of T_s's hidden layers.
        score_activation: their activation, "tanh" or "mono_gelu" ("gelu" with mono_constraint: none): one for every layer, or a list with one per layer.
        score_dim: width of X_s, T_s's output.
        ctx_hidden: widths of T_ctx's layers; g is the last one's output. At least one.
        ctx_dropout: dropout in T_ctx.
        ctx_activation: T_ctx's activation, "leaky_relu" or "gelu".
        head_hidden: widths of H's hidden layers. At least one.
        head_activation: the activation of each of H's hidden layers, "tanh" or "mono_gelu" ("gelu" with mono_constraint: none).
        mono_dropout: dropout after each activation of T_s and H.
        mono_constraint: "hard": the weights of T_s, of H's h-path and output and of the skip are used as |W|, φ monotone by construction; "none": as they are, φ monotone only as far as `mono_penalty` makes it (see the module docstring).
        free_skip: None, or {"hidden": widths (default [16]), "activation": "gelu" | "tanh" (default gelu), "l2": λ_free (default 0)}: replace the skip |v|ᵀ x by the unconstrained φ_free([x, g]) (needs score_skip: true; see the module docstring).
        beta1_free: learn β1_j, starting at `betas` (see the module docstring); needs `anchor_penalty` to fix the scale of φ.
        beta1_warmup_epochs: with beta1_free, keep β1 at the anchors (no gradient) for the first this many epochs.
        anchor_penalty: None, or {"weight": λ, "mode": "gene" | "global" | "pooled", "column": the anchor flag (default loftee_hc, the config's sumstats.plof_col)}: the penalty pulling the mean φ of the anchor variants to 1, added to the loss in training (`train_anchor_penalty`).
        mono_penalty: None, or {"type": "grad" | "fd", "weight": λ, "n_points": variants per batch (and as many random points; default 4096), "delta": the finite-difference step in z (fd; default 0.1)}: the penalty on decreasing slopes, added to the loss in training (`train_mono_penalty`).
        optimizer: AdamW settings: "lr", "weight_decay", and the schedule: the lr is multiplied by "lr_decay" every "lr_decay_every" steps (no warmup).
        metrics: {"objective": ..., "objective_mode": ...}, read by `train_once`.
        annotation_standardize_dict: the annotation scaling the model was trained with, stored so that `run_burdens vep` can apply the same one.
        val_top_k: k of the avg_top{k}_* validation metrics.
        model_class: the registry name, stored so `run_burdens vep` picks this class.
        """
        super().__init__()
        # everything but the anchors and the training batch goes into the checkpoint,
        # so `PerLoFModel.load_from_checkpoint(path)` needs no other arguments
        self.save_hyperparameters(ignore=["betas", "sign_batch"])
        score_hidden = _int_list("score_hidden", score_hidden)
        ctx_hidden = _int_list("ctx_hidden", ctx_hidden, non_empty=True)
        head_hidden = _int_list("head_hidden", head_hidden, non_empty=True)
        score_activation = _activations("score_activation", score_activation, score_hidden)
        head_activation = _activations("head_activation", head_activation, head_hidden)
        self._validate(locals())
        self.mono_penalty = None if mono_penalty is None else {**MONO_PENALTY_DEFAULTS, **mono_penalty}
        self.free_cfg = None if free_skip is None else {**FREE_SKIP_DEFAULTS, **free_skip}
        self.anchor_cfg = None if anchor_penalty is None else {**ANCHOR_PENALTY_DEFAULTS, **anchor_penalty}
        positive = mono_constraint == "hard"

        annotations = list(annotations)
        if self.anchor_cfg is not None and self.anchor_cfg["column"] not in annotations:
            raise ValueError(f"anchor_penalty.column {self.anchor_cfg['column']!r} is not among the annotations")
        self._anchor_idx = annotations.index(self.anchor_cfg["column"]) if self.anchor_cfg is not None else None
        # the context columns are partitioned with the scores (so that their NA flags
        # are paired with them) and told apart by name below
        part = partition_annotations(
            annotations, consequence_columns, [*score_columns, *context_columns], exclude_columns, na_suffix
        )
        # column indices, moved with the model but rebuilt from the names on load
        for key, name in [
            ("consequence", "c_idx"), ("score", "s_idx"), ("na", "m_idx"), ("flag_of_score", "flag_of_score")
        ]:
            self.register_buffer(name, torch.tensor(part[key], dtype=torch.long), persistent=False)
        score_names = [annotations[i] for i in part["score"]]
        self.free_names = [n for n in score_names if n.startswith(tuple(context_columns))]
        both = [n for n in self.free_names if n.startswith(tuple(score_columns))]
        if both:
            raise ValueError(f"in both score_columns and context_columns: {both}")
        self.monotone_names = [n for n in score_names if n not in self.free_names]
        if not self.monotone_names:
            raise ValueError("score_columns selects no column; the model needs at least one")
        logger.info(
            "c (%d): %s | s (%d): %s | f (%d): %s | m (%d): %s",
            len(part["consequence"]), [annotations[i] for i in part["consequence"]],
            len(self.monotone_names), self.monotone_names,
            len(self.free_names), self.free_names,
            len(part["na"]), [annotations[i] for i in part["na"]],
        )
        for name, names in [("mono_pos", self.monotone_names), ("free_pos", self.free_names)]:
            self.register_buffer(
                name, torch.tensor([score_names.index(n) for n in names], dtype=torch.long), persistent=False
            )

        # the consequence class of each variant, for the gate metrics
        self.class_names = [*CONSEQUENCE_CLASSES, OTHER]
        for k, columns in enumerate(CONSEQUENCE_CLASSES.values()):
            self.register_buffer(
                f"class_idx_{k}",
                torch.tensor([annotations.index(c) for c in columns if c in annotations], dtype=torch.long),
                persistent=False,
            )

        # sign_i and [lo_i, hi_i], into the checkpoint with the other hyperparameters
        signs = self._resolve_signs(score_signs, sign_batch)
        self.hparams["score_signs"] = signs
        self.register_buffer(
            "mono_sign", torch.tensor([signs[n] for n in self.monotone_names], dtype=torch.float32), persistent=False
        )
        stats = self._resolve_transform_stats(score_transform_stats, sign_batch)
        self.hparams["score_transform_stats"] = stats
        lo_hi = torch.tensor([stats[n] for n in self.monotone_names], dtype=torch.float32)
        self.register_buffer("r_lo", lo_hi[:, 0], persistent=False)
        self.register_buffer("r_hi", lo_hi[:, 1], persistent=False)
        width = max(len(n) for n in self.monotone_names)
        logger.info(
            "Monotone scores (sign %s; lo, hi):\n%s",
            "given" if score_signs is not None else "from the data, observed values",
            "\n".join(
                f"  {n:<{width}}  {signs[n]:+.0f}  {stats[n][0]:.3g}  {stats[n][1]:.3g}" for n in self.monotone_names
            ),
        )

        d_mono, d_g = len(self.monotone_names), ctx_hidden[-1]
        d_ctx = len(part["consequence"]) + len(part["na"]) + len(self.free_names)
        self.ctx_tower = _ctx_mlp(d_ctx, ctx_hidden, ctx_dropout, ctx_activation)
        # Γ = 0, softplus(γ) = 1: the gate starts at 1 for every variant
        self.gate = nn.Linear(d_g + (d_mono if na_in_gate else 0), d_mono)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, math.log(math.e - 1))
        if score_tower:
            self.score_tower = MonoMLP(
                0, d_mono, score_hidden, score_dim, score_activation, mono_dropout, positive=positive
            )
        else:
            self.score_tower = None
        self.head = MonoMLP(
            d_g, score_dim if score_tower else d_mono, head_hidden, 1, head_activation, mono_dropout,
            out_scale=HEAD_OUT_SCALE, positive=positive,
        )
        self.free_skip = None
        if score_skip and self.free_cfg is not None:
            layers, d = [], d_mono + d_g
            for h in self.free_cfg["hidden"]:
                layers += [nn.Linear(d, h), FREE_ACTIVATIONS[self.free_cfg["activation"]]()]
                d = h
            out = nn.Linear(d, 1)
            nn.init.normal_(out.weight, std=HEAD_OUT_SCALE * d**-0.5)
            nn.init.zeros_(out.bias)
            self.free_skip = nn.Sequential(*layers, out)
            self.skip = None
        elif score_skip:
            self.skip = nn.Linear(d_mono, 1, bias=False)
            nn.init.normal_(self.skip.weight, std=HEAD_OUT_SCALE * d_mono**-0.5)
        else:
            self.skip = None

        # gene level: β1_j (fixed, or learned with beta1_free); b_j = 0
        self._init_gene_level(n_genes, betas, "zero", beta1_free=beta1_free, beta1_warmup_epochs=beta1_warmup_epochs)

    @classmethod
    def from_gated_mono(cls, model) -> "PerLoFModel":
        """The `PerLoFModel` with the φ of `model`, a `GatedMonoModel` of the released
        configuration (range-scaled, masked scores with the gate, no per-gene bias, no
        offsets): the same weights, with `GatedMonoModel`'s clamp of the scores
        (`GATED_MONO_CLAMP`). Under that clamp an observed score below its lo_i has z < 0,
        so it does count as more benign than a missing one: the property of the default
        `score_clamp` does not hold for a converted model."""
        h = model.hparams
        required = {
            "score_transformation": "range", "mask_missing_scores": True, "score_gate": True,
            "score_asinh": False, "na_in_context": True, "gene_bias": "zero",
        }
        differs = {k: h.get(k) for k, v in required.items() if h.get(k) != v}
        if differs or list(h.get("offset_columns", ())):
            raise ValueError(
                f"not the PerLoF configuration of GatedMonoModel: {differs}, offset_columns {h.get('offset_columns')}"
            )
        same = (
            "annotations", "consequence_columns", "score_columns", "context_columns", "exclude_columns", "na_suffix",
            "score_signs", "score_transform_stats", "score_skip", "score_hidden", "score_activation", "score_dim",
            "ctx_hidden", "ctx_dropout", "ctx_activation", "head_hidden", "head_activation", "mono_dropout",
            "optimizer", "metrics", "annotation_standardize_dict", "val_top_k",
        )
        new = cls(
            n_genes=model.beta1.shape[0],
            score_clamp=GATED_MONO_CLAMP,
            na_in_gate=h.get("na_in_gate", True),
            **{k: h[k] for k in same},
        )
        new.load_state_dict(model.state_dict())
        return new.train(model.training)

    def _validate(self, args: dict):
        """Clear errors for the options that the modules would not check."""
        if args["model_class"] != self.model_class_name:
            raise ValueError(f"model_class must be {self.model_class_name!r}, not {args['model_class']!r}")
        clamp = args["score_clamp"]
        if isinstance(clamp, str) or len(list(clamp)) != 2 or not -math.inf < clamp[0] <= 0 < clamp[1]:
            raise ValueError(f"score_clamp must be [low, high] with finite low <= 0 < high (high may be .inf), not {clamp!r}")
        for name in ("na_in_gate", "score_tower", "score_skip"):
            if not isinstance(args[name], bool):
                raise ValueError(f"{name} must be true or false, not {args[name]!r}")
        if not isinstance(args["score_dim"], int) or args["score_dim"] < 1:
            raise ValueError(f"score_dim must be an integer >= 1, not {args['score_dim']!r}")
        if args["ctx_activation"] not in CTX_ACTIVATIONS:
            raise ValueError(f"ctx_activation must be one of {list(CTX_ACTIVATIONS)}, not {args['ctx_activation']!r}")
        for name in ("ctx_dropout", "mono_dropout"):
            if not 0.0 <= args[name] < 1.0:
                raise ValueError(f"{name} must be in [0, 1), not {args[name]}")
        extra = set(args["optimizer"] or {}) - OPTIMIZER_KEYS
        if extra:
            raise ValueError(f"unknown optimizer settings {sorted(extra)}; one of {sorted(OPTIMIZER_KEYS)}")
        if not isinstance(args["val_top_k"], int) or args["val_top_k"] < 1:
            raise ValueError(f"val_top_k must be an integer >= 1, not {args['val_top_k']!r}")
        if args["mono_constraint"] not in MONO_CONSTRAINTS:
            raise ValueError(f"mono_constraint must be one of {list(MONO_CONSTRAINTS)}, not {args['mono_constraint']!r}")
        if args["mono_constraint"] == "hard":
            for name in ("score_activation", "head_activation"):
                bad = [a for a in args[name] if a not in MONOTONE_ACTIVATIONS]
                if bad:
                    raise ValueError(f"{name} {bad} is not increasing: only with mono_constraint: none")
        free = args["free_skip"]
        if free is not None:
            if not isinstance(free, Mapping) or set(free) - set(FREE_SKIP_DEFAULTS):
                raise ValueError(f"free_skip must be null or a mapping of {list(FREE_SKIP_DEFAULTS)}, not {free!r}")
            if not args["score_skip"]:
                raise ValueError("free_skip replaces the skip: it needs score_skip: true")
            _int_list("free_skip.hidden", free.get("hidden", FREE_SKIP_DEFAULTS["hidden"]))
            if free.get("activation", "gelu") not in FREE_ACTIVATIONS:
                raise ValueError(f"free_skip.activation must be one of {list(FREE_ACTIVATIONS)}, not {free.get('activation')!r}")
            l2 = free.get("l2", 0.0)
            if not isinstance(l2, (int, float)) or l2 < 0:
                raise ValueError(f"free_skip.l2 must be a number >= 0, not {l2!r}")
        if not isinstance(args["beta1_free"], bool):
            raise ValueError(f"beta1_free must be true or false, not {args['beta1_free']!r}")
        warm = args["beta1_warmup_epochs"]
        if isinstance(warm, bool) or not isinstance(warm, int) or warm < 0:
            raise ValueError(f"beta1_warmup_epochs must be an integer >= 0, not {warm!r}")
        if warm and not args["beta1_free"]:
            raise ValueError("beta1_warmup_epochs needs beta1_free: true")
        anchor = args["anchor_penalty"]
        if anchor is not None:
            if not isinstance(anchor, Mapping) or set(anchor) - {"weight", "mode", *ANCHOR_PENALTY_DEFAULTS}:
                raise ValueError(f"anchor_penalty must be null or a mapping of weight, mode, column, not {anchor!r}")
            if anchor.get("mode") not in ANCHOR_PENALTY_MODES:
                raise ValueError(f"anchor_penalty.mode must be one of {list(ANCHOR_PENALTY_MODES)}, not {anchor.get('mode')!r}")
            if not isinstance(anchor.get("weight"), (int, float)) or anchor["weight"] < 0:
                raise ValueError(f"anchor_penalty.weight must be a number >= 0, not {anchor.get('weight')!r}")
        if args["beta1_free"] and not (anchor is not None and anchor["weight"] > 0):
            logger.warning("beta1_free without anchor_penalty: the scale of φ is not identified")
        penalty = args["mono_penalty"]
        if penalty is not None:
            if not isinstance(penalty, Mapping) or set(penalty) - {"type", "weight", *MONO_PENALTY_DEFAULTS}:
                raise ValueError(
                    f"mono_penalty must be null or a mapping of type, weight, {list(MONO_PENALTY_DEFAULTS)}, not {penalty!r}"
                )
            if penalty.get("type") not in MONO_PENALTY_TYPES:
                raise ValueError(f"mono_penalty.type must be one of {list(MONO_PENALTY_TYPES)}, not {penalty.get('type')!r}")
            if not isinstance(penalty.get("weight"), (int, float)) or penalty["weight"] < 0:
                raise ValueError(f"mono_penalty.weight must be a number >= 0, not {penalty.get('weight')!r}")
            n = penalty.get("n_points", MONO_PENALTY_DEFAULTS["n_points"])
            if not isinstance(n, int) or n < 1:
                raise ValueError(f"mono_penalty.n_points must be an integer >= 1, not {n!r}")
            delta = penalty.get("delta", MONO_PENALTY_DEFAULTS["delta"])
            if not isinstance(delta, (int, float)) or not 0 < delta <= args["score_clamp"][1]:
                raise ValueError(f"mono_penalty.delta must be in (0, score_clamp high], not {delta!r}")
            if not math.isfinite(args["score_clamp"][1]):
                raise ValueError("mono_penalty draws its random z uniformly from score_clamp: it needs a finite high")

    def _resolve_signs(self, score_signs, sign_batch) -> dict:
        """{monotone score: ±1.0}, from `score_signs` or the data sign of `sign_batch`
        on the observed values."""
        mono = self.monotone_names
        if score_signs is None:
            if sign_batch is None:
                raise ValueError(
                    "PerLoFModel needs score_signs or sign_batch (the training batch) "
                    "for the direction of the monotone scores"
                )
            annotations = sign_batch["annotations"]
            m = annotations[:, self.m_idx]
            # masked: the fill values would bias the covariance
            s = mask_scores(annotations[:, self.s_idx], m, self.flag_of_score)[:, self.mono_pos]
            signs = dict(zip(mono, _score_signs(
                s, self.mono_observed(annotations), sign_batch["target"], sign_batch["weight"],
                sign_batch["beta1"], sign_batch["variant_gene_idx"],
            )))
        elif isinstance(score_signs, Mapping) and set(score_signs) == set(mono):
            signs = {n: score_signs[n] for n in mono}
        else:
            raise ValueError(f"score_signs must be null or {{score: ±1}} for exactly the monotone scores {mono}, not {score_signs!r}")
        bad = {n: v for n, v in signs.items() if v not in (1, -1)}
        if bad:
            raise ValueError(f"score_signs must be +1 or -1: {bad}")
        return {n: float(v) for n, v in signs.items()}

    def _resolve_transform_stats(self, given, sign_batch) -> dict:
        """{monotone score: [lo, hi]} of the oriented score, from `given` or the observed
        values of `sign_batch`."""
        mono = self.monotone_names
        if given is not None:
            if set(given) != set(mono) or any(len(given[n]) != 2 for n in mono):
                raise ValueError(f"score_transform_stats must give [lo, hi] for each monotone score {mono}")
            return {n: [float(v) for v in given[n]] for n in mono}
        if sign_batch is None:
            raise ValueError("PerLoFModel needs score_transform_stats or sign_batch (the training batch)")
        annotations = sign_batch["annotations"]
        s = annotations[:, self.s_idx][:, self.mono_pos].double()
        observed = self.mono_observed(annotations)
        stats = {}
        for i, name in enumerate(mono):
            values = s[observed[:, i], i]
            if values.numel() < 2:
                raise ValueError(f"{name} is observed in fewer than 2 training variants")
            stats[name] = _range(self.hparams.score_signs[name] * values)
        return stats

    # --- variant scores ------------------------------------------------------
    def positive_parameters(self) -> list:
        """The raw weights the model uses as |W| (T_s, H's h-path and output, the skip)."""
        params = self.head.positive_parameters()
        if self.score_tower is not None:
            params += self.score_tower.positive_parameters()
        if self.skip is not None and self.head.positive:
            params.append(self.skip.weight)
        return params

    def mono_observed(self, annotations: torch.Tensor) -> torch.Tensor:
        """[V, d_s] bool: True where the monotone score is observed (its NA flag is 0;
        a score without a flag always is)."""
        return ~score_na_flags(annotations[:, self.m_idx], self.flag_of_score)[:, self.mono_pos]

    def transform(self, s: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        """z [V, d_s]: the range-scaled, clamped oriented scores, 0 where not `observed`."""
        low, high = self.hparams.score_clamp
        z = ((self.mono_sign * s - self.r_lo) / (self.r_hi - self.r_lo)).clamp(low, high)
        # where, not a product: a NaN fill would survive 0 · NaN
        return torch.where(observed, z, torch.zeros_like(z))

    def _context(self, annotations: torch.Tensor) -> dict:
        """What does not depend on the monotone scores' values: g [V, d_g], where each
        score is observed [V, d_s], the gate [V, d_s]; and z [V, d_s]."""
        s = annotations[:, self.s_idx]
        g = self.ctx_tower(torch.cat([annotations[:, self.c_idx], annotations[:, self.m_idx], s[:, self.free_pos]], -1))
        observed = self.mono_observed(annotations)
        gate_in = torch.cat([g, (~observed).to(g.dtype)], -1) if self.hparams.na_in_gate else g
        gate = F.softplus(self.gate(gate_in))
        return dict(g=g, observed=observed, gate=gate, z=self.transform(s[:, self.mono_pos], observed))

    def _phi(self, g: torch.Tensor, x: torch.Tensor, dropout: bool = True):
        """φ [V] from g and the gated scores x = gate ⊙ z, the pre-activations of T_s's
        and H's hidden layers, and φ_free [V] (None without `free_skip`; part of φ)."""
        x_s, pre_score = self.score_tower(None, x, dropout) if self.score_tower is not None else (x, [])
        phi, pre_head = self.head(g, x_s, dropout)
        phi = phi.squeeze(-1)
        if self.skip is not None:
            w = self.skip.weight.abs() if self.head.positive else self.skip.weight
            phi = phi + F.linear(x, w).squeeze(-1)
        phi_free = None
        if self.free_skip is not None:
            phi_free = self.free_skip(torch.cat([x, g.to(x.dtype)], -1)).squeeze(-1)
            phi = phi + phi_free
        return phi, pre_score, pre_head, phi_free

    def forward_terms(self, annotations: torch.Tensor) -> dict:
        """φ [V], the gate [V, d_s] and the pre-activations of T_s's and H's hidden
        layers (lists of [V, h_l]; none for T_s without `score_tower`)."""
        c = self._context(annotations)
        phi, pre_score, pre_head, phi_free = self._phi(c["g"], c["z"] * c["gate"])
        return dict(
            phi=phi, gate=c["gate"], observed=c["observed"], pre_score=pre_score, pre_head=pre_head, phi_free=phi_free
        )

    def mono_slopes(self, annotations: torch.Tensor, kind: str = "grad", delta: float = 0.1, random_z: bool = False,
                    create_graph: bool = False):
        """D_i φ [V, d_s], the slope of φ in z_i (the gate included), and where score i
        is observed [V, d_s] (elsewhere the slope is not meaningful): ∂φ/∂z_i ("grad") or
        the central difference of step `delta`, clamped to score_clamp ("fd"). random_z:
        every observed z_i drawn uniformly from score_clamp first. Without the dropout
        of T_s and H, in float32; g and the gate keep the module's mode (training:
        T_ctx's dropout)."""
        c = self._context(annotations)
        g, gate, observed = c["g"].float(), c["gate"].float(), c["observed"]
        z = c["z"].detach().float()
        low, high = (float(v) for v in self.hparams.score_clamp)
        if random_z:
            z = torch.where(observed, low + (high - low) * torch.rand_like(z), z)
        with torch.autocast(device_type=z.device.type, enabled=False):
            if kind == "grad":
                with torch.enable_grad():
                    z = z.requires_grad_()
                    phi, *_ = self._phi(g, z * gate, dropout=False)
                    (slope,) = torch.autograd.grad(phi.sum(), z, create_graph=create_graph)
            else:
                V, d = z.shape
                eye = torch.eye(d, dtype=torch.bool, device=z.device)
                # [2, d, V, d]: z with column i stepped down / up, for every i
                steps = torch.stack([(z - delta / 2).clamp(low, high), (z + delta / 2).clamp(low, high)])
                zz = torch.where(eye[None, :, None, :], steps[:, None], z[None, None].expand(2, d, V, d))
                rep = lambda t: t[None, None].expand(2, d, *t.shape).reshape(-1, t.shape[-1])  # noqa: E731
                phi, *_ = self._phi(rep(g), zz.reshape(-1, d) * rep(gate), dropout=False)
                phi = phi.view(2, d, V)
                dz = (steps[1] - steps[0]).T  # [d, V], > 0 unless the clamp range is shorter than delta
                slope = ((phi[1] - phi[0]) / dz.clamp(min=1e-6)).T
        return slope, observed

    def _batch_penalties(self, phi: torch.Tensor, batch: dict) -> dict:
        """`anchor_penalty`: anchor_penalty (see the module docstring); `mono_penalty`:
        mono_penalty, the mean of relu(−D_i φ)² over the observed (point, score) pairs of
        n_points batch variants and as many random-z points."""
        penalties = {}
        if self.anchor_cfg is not None:
            penalties["anchor_penalty"] = (float(self.anchor_cfg["weight"]), self._anchor_penalty(phi, batch))
        cfg = self.mono_penalty
        if cfg is None or not torch.is_grad_enabled():
            return penalties
        x = batch["annotations"]
        n = min(cfg["n_points"], x.shape[0])
        if n < x.shape[0]:
            x = x[torch.randperm(x.shape[0], device=x.device)[:n]]
        terms, count = [], 0
        for random_z in (False, True):
            slope, observed = self.mono_slopes(x, cfg["type"], cfg["delta"], random_z=random_z, create_graph=True)
            terms.append((F.relu(-slope) ** 2)[observed].sum())
            count += int(observed.sum())
        value = sum(terms) / max(count, 1)
        return {**penalties, "mono_penalty": (float(cfg["weight"]), value)}

    def _anchor_penalty(self, phi: torch.Tensor, batch: dict) -> torch.Tensor:
        """(φ̄_j − 1)² averaged over the batch's genes with anchor variants ("gene"), or
        (mean_j φ̄_j − 1)² ("global"); φ̄_j the w-weighted mean φ of gene j's anchor
        variants; ("pooled") (φ̄ − 1)², φ̄ the w-weighted mean φ of all the batch's anchor
        variants. 0 if the batch has none."""
        gene_idx = batch["variant_gene_idx"].long()
        w = batch["weight"].float() * (batch["annotations"][:, self._anchor_idx] > 0.5).float()
        if self.anchor_cfg["mode"] == "pooled":
            if not (w > 0).any():
                return phi.float().sum() * 0.0
            return ((w * phi.float()).sum() / w.sum() - 1.0) ** 2
        G = int(gene_idx.max()) + 1 if gene_idx.numel() else 0
        total = w.new_zeros(G).index_add_(0, gene_idx, w)
        has = total > 0
        if not has.any():
            return phi.float().sum() * 0.0
        mean_phi = (w.new_zeros(G).index_add_(0, gene_idx, w * phi.float()) / total.clamp(min=1e-12))[has]
        if self.anchor_cfg["mode"] == "gene":
            return ((mean_phi - 1.0) ** 2).mean()
        return (mean_phi.mean() - 1.0) ** 2

    def score_variants(self, annotations: torch.Tensor) -> torch.Tensor:
        """φ for every variant, [V]."""
        return self.forward_terms(annotations)["phi"]

    def mono_grad(self, annotations: torch.Tensor) -> torch.Tensor:
        """sign_i · ∂φ/∂s_i with respect to the raw monotone score columns (the gate
        included), [V, d_s]; ≥ 0 by construction. Also under `no_grad` /
        `inference_mode`."""
        with torch.inference_mode(False), torch.enable_grad():
            # an inference tensor (a batch moved to the device in validation) can not
            # be used in autograd; its clone outside inference mode can
            x = annotations.clone().requires_grad_()
            # the variants are independent, so the gradient of the sum is per variant
            (grad,) = torch.autograd.grad(self.score_variants(x).sum(), x)
        return (grad[:, self.s_idx[self.mono_pos]].float() * self.mono_sign).detach()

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

    # --- SumStatModelBase ------------------------------------------------------
    def _score(self, annotations: torch.Tensor, q: Optional[torch.Tensor] = None):
        """φ [V]; no penalties; as validation extras the gate, where each monotone
        score is observed, the consequence class, and per variant the fraction of tanh
        units of T_s and of H with |pre-activation| > 3 and, per mono_gelu layer k of
        T_s / H, the fraction of its units beyond that (`lin_score_<k>`, `lin_head_<k>`)."""
        t = self.forward_terms(annotations)
        extras = {"observed": t["observed"], "cons_class": self.consequence_class(annotations), "gate": t["gate"]}
        beyond = lambda p: (p.abs() > SATURATION).float()  # noqa: E731
        for tower, net in [("score", self.score_tower), ("head", self.head)]:
            if net is None:
                continue
            pre = t[f"pre_{tower}"]
            tanh = [p for p, a in zip(pre, net.activations) if a == "tanh"]
            if tanh:
                extras[f"sat_{tower}"] = torch.cat([beyond(p) for p in tanh], -1).mean(-1)
            for k, (p, a) in enumerate(zip(pre, net.activations)):
                if a == "mono_gelu":
                    extras[f"lin_{tower}_{k}"] = beyond(p).mean(-1)
        penalties = {}
        if t["phi_free"] is not None:
            extras["phi_free"], extras["phi_all"] = t["phi_free"], t["phi"]
            # also at λ_free 0, so that its size is logged (train_free_l2)
            penalties["free_l2"] = (float(self.free_cfg["l2"]), t["phi_free"].float().pow(2).mean())
        return t["phi"], penalties, extras

    def validation_step(self, batch: dict, batch_idx: int):
        super().validation_step(batch, batch_idx)
        # here and not in `_score`, which also scores the train genes at epoch end
        self.validation_step_outputs[-1]["extras"]["mono_grad"] = self.mono_grad(batch["annotations"])

    def _epoch_metrics(self, cat, keys) -> dict:
        """Val only, over the val variants (the names of `GatedMonoModel`'s):

        * mono_grad_<score>: mean sign_i · ∂φ/∂s_i (≥ 0 with mono_constraint: hard; the
          raw column, so the gate included) over the val variants where score i is
          observed; left out if it is observed in none. mono_grad_n_<score>: the number
          of those variants. mono_grad_neg_frac_<score> (mono_constraint: none, free_skip): the
          fraction of them where it is < 0.
        * gate_obs_<score>, gate_miss_<score>: the mean gate of score i where it is
          observed / missing; gate_<score>_<class>: its mean gate per consequence class
          (`CONSEQUENCE_CLASSES`, then "other"). Left out when empty.
        * skip_weight_<score> (score_skip): |v_i|.
        * beta1_rel_change, beta1_ratio_median (beta1_free): mean |β1_j / β1_j^init − 1|
          and the median β1_j / β1_j^init over the training genes.
        * free_rms, free_rel_rms (free_skip): sqrt(mean φ_free²) over the val variants, and
          relative to sqrt(mean φ²).
        * tanh_saturation_score, tanh_saturation_head: fraction of (variant, unit)
          pairs of the tanh layers of T_s / of H with |pre-activation| > 3.
          mono_gelu_frac_linear_<k> / mono_gelu_frac_linear_score_<k>: the same
          fraction for H's / T_s's mono_gelu layer k, where softplus is linear on one
          side and flat on the other.
        """
        metrics = {}
        observed, gate, cls = cat("observed"), cat("gate").float(), cat("cons_class")
        n = observed.sum(0)
        grad = cat("mono_grad").float()
        mean = (grad * observed).sum(0) / n.clamp(min=1)
        negative = ((grad < 0) & observed).sum(0) / n.clamp(min=1)
        for i, name in enumerate(self.monotone_names):
            metrics[f"mono_grad_n_{name}"] = n[i].float()
            if n[i] > 0:
                metrics[f"mono_grad_{name}"] = mean[i]
                if not self.head.positive or self.free_skip is not None:
                    metrics[f"mono_grad_neg_frac_{name}"] = negative[i]
            for label, sel in [("obs", observed[:, i]), ("miss", ~observed[:, i])]:
                if sel.any():
                    metrics[f"gate_{label}_{name}"] = gate[sel, i].mean()
            for k, cls_name in enumerate(self.class_names):
                sel = cls == k
                if sel.any():
                    metrics[f"gate_{name}_{cls_name}"] = gate[sel, i].mean()
        if self.skip is not None:
            for name, v in zip(self.monotone_names, self.skip.weight.detach().abs()[0]):
                metrics[f"skip_weight_{name}"] = v
        if self.hparams.get("beta1_free", False) and hasattr(self, "beta1_init"):
            init = self.beta1_init
            ok = init != 0
            if ok.any():
                ratio = self.beta1.detach().float()[ok] / init[ok]
                metrics["beta1_rel_change"] = (ratio - 1).abs().mean()
                metrics["beta1_ratio_median"] = ratio.median()
        if "phi_free" in keys:
            free, total = cat("phi_free").float(), cat("phi_all").float()
            metrics["free_rms"] = free.pow(2).mean().sqrt()
            metrics["free_rel_rms"] = metrics["free_rms"] / total.pow(2).mean().sqrt().clamp(min=1e-12)
        for k in ("score", "head"):
            if f"sat_{k}" in keys:
                metrics[f"tanh_saturation_{k}"] = cat(f"sat_{k}").float().mean()
        for key in keys:
            if key.startswith("lin_head_"):
                metrics[f"mono_gelu_frac_linear_{key.removeprefix('lin_head_')}"] = cat(key).float().mean()
            elif key.startswith("lin_score_"):
                metrics[f"mono_gelu_frac_linear_score_{key.removeprefix('lin_score_')}"] = cat(key).float().mean()
        return metrics

    def _param_groups(self, weight_decay: float) -> list:
        """Weight decay on every 2-D weight (T_ctx, the gate's Γ, T_s, H with its A_l,
        the skip), none on the biases (γ included) and on a free β1."""
        return [
            {"params": [p for p in self.parameters() if p.ndim == 2], "weight_decay": weight_decay},
            {"params": [p for p in self.parameters() if p.ndim != 2], "weight_decay": 0.0},
        ]
