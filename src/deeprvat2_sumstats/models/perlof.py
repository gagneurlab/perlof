"""`PerLoFModel`: φ monotone in the variant scores, each score scaled by a context gate.

The defaults are the current PERLoF model, `p29_permask_balanced_hcz3` of
notebooks/perlof_search (configs/genebass_sumstats.yaml): the monotone core plus a free
part (`free_skip`), anchors learned from the pLoF anchor after a warm-up (`beta1_free`,
`beta1_warmup_epochs`), the pooled anchor penalty and a range-scaled score clamped to
[0, ∞). With `free_skip: null`, `beta1_free: false`, `anchor_penalty: null` and
`score_clamp: [0, 1.5]` it is the model of the earlier releases (`p16_rawema`,
`p19_feat`).

Variant k in gene j: ŷ_k = β1_j · φ_k (no per-gene bias). The config decides the
annotation classes (`partition_annotations`): c the consequence flags
(`consequence_columns`), s the monotone scores (`score_columns`), f the continuous
context features (`context_columns`), m all their NA flags, and m_s the NA flags of the
monotone scores (a zero column for a score without a flag):

    g     = T_ctx([c, m, f])                MLP (Linear → Dropout → GELU per layer), no output Linear
    z_i   = clamp((sign_i s_i − lo_i) / (hi_i − lo_i), score_clamp), 0 where s_i is missing
    gate  = softplus(Γ [g, m_s] + γ)        [V, d_s], > 0; Γ = 0, γ = log(e − 1) at init, so gate ≡ 1
    x     = gate ⊙ z
    X_s   = T_s(x)                          tanh / mono_gelu hidden layers, all weights |W|, linear output of width score_dim
    h     = H(g; X_s)                       every hidden layer: act(A_l g + |W_l| h_{l−1} + e_l), A_l unconstrained
    φ     = |w|ᵀ h_L + b + φ_free([x, g])   output layer: positive weights, no context; φ_free see below
                                            (free_skip: null: the monotone skip |v|ᵀ x instead of φ_free)

The scores arrive standardised by the data prep; lo_i / hi_i are the 0.1% / 99.9%
quantiles of the oriented score sign_i · s_i over the training variants where it is
observed, so z_i ≈ [0, 1] there. `score_clamp` [0, .inf] leaves the top open (z > 1.5 is
rare, ~2e-7 of the observed genebass values; [0, 1.5] bounds it, as in the earlier
releases) and puts 0, the value of a missing score, at the benign end: no observed value
counts as more benign than "missing".

Monotonicity of the core φ_mono = |w|ᵀ h_L + b (+ |v|ᵀ x): non-decreasing in sign_i · s_i
for every observed score i, in every context (every c, m and f), because

1. z_i is non-decreasing in sign_i · s_i (an increasing affine map, clamped);
2. the gate is > 0 and neither g nor m_s depends on s, so ∂x_i/∂z_i = gate_i > 0;
3. every weight on a path from x to φ_mono is used as |W| (T_s, the h-path of every
   layer of H, H's output and the skip; `positive_parameters`);
4. every activation on that path is increasing (tanh, and `mono_gelu`), and dropout
   rescales by a non-negative factor.

sign_i is the sign of the pooled within-gene covariance of s_i with β̂_k/β1_j on the
training variants where score i is observed (`_score_signs`), unless `score_signs`
fixes it. The signs and lo / hi are stored in the hparams, so a checkpoint needs no
data.

Free part (`free_skip`, perlof_search round 23b): a small unconstrained MLP over the gated
scores and the context,

    φ = φ_mono + φ_free,   φ_free = MLP_free([x, g])   (GELU hidden layers, linear output)

φ_free can decrease in a score. The penalty λ_free · mean φ_free² over the batch's
variants (`train_free_l2`, logged also at λ_free 0) and the weight decay shrink it, so a
departure from monotone has to pay for itself; its size on the validation variants
(`val_free_rms`, `val_free_rel_rms`) shows how much the data wants one. Its output layer
starts at out_scale · N(0, 1/d_in), as H's.

Free anchors (`beta1_free`, perlof_search round 26): β1_j is a parameter, initialised at
the anchor (the IVW mean β̂ of the gene's LOFTEE HC variants) and trained with φ (no
weight decay; the weight EMA averages it too). With `beta1_warmup_epochs` β1 stays at the
anchor for that many epochs, so φ is fitted first and β1 freed after. ŷ = β1 · φ then
only fixes φ up to a common factor (φ·c with β1/c fits as well), so the scale comes from
`anchor_penalty` (round 27),

    λ · (φ̄ − 1)²      φ̄ = Σ_k w_k φ_k / Σ_k w_k over all anchor variants k (`column`,
                       sumstats.plof_col) of the batch, whatever their gene

`val_beta1_rel_change` (mean |β1_j / β1_j^init − 1|) and `val_beta1_ratio_median` show
how far the anchors moved.

The weight EMA (`training.ema_decay`) averages the raw W, also of the
`positive_parameters`: a raw weight that keeps changing sign averages towards 0, which
shrinks the noisiest positive weights. `training.ema_abs_positive` averages |W|, the
weights the model computes with, instead; that gave scores about 4% more spread out and
lower calibration slopes at AC > 1 (perlof_search round 16).

Options of earlier perlof_search rounds that are gone (soft monotonicity, no score tower,
no skip, the gate without the NA flags, other context activations, other anchor-penalty
modes, `from_gated_mono`) are refused with an error; a checkpoint or config may still name
them with the one value the model has now (`FIXED_OPTIONS`).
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

# the annotation classes of p29_permask_balanced_hcz3 (configs/genebass_sumstats.yaml)
CONSEQUENCE_COLUMNS = (
    "consequence_", "loftee_", "loftee2_", "is_insertion", "is_deletion", "ted_domain",
    "low_complexity_domain", "plddt_ordered",
)
SCORE_COLUMNS = (
    "am_pathogenicity", "cpt1_llr", "esmc_llr", "pangolin_score", "absplice2_max", "gpn_score",
    "gpn-star-hg38-v100-200m", "gpn-star-hg38-p243-200m", "gpn-star-hg38-m447-200m", "vesm3b",
)
CONTEXT_COLUMNS = (
    "relative_cds_position", "variant_length", "nmdetective_ai", "nmdetective_bplus", "next_in_frame_relative",
)
OPTIMIZER = {"lr": 0.001, "weight_decay": 0.01, "lr_decay": 1.0, "lr_decay_every": 1000}
METRICS = {"objective": "avg_correlation", "objective_mode": "max"}
# `free_skip`: its keys and their defaults (the default of the option itself is FREE_SKIP)
FREE_SKIP_DEFAULTS = {"hidden": [16], "activation": "gelu", "l2": 0.0}
FREE_SKIP = {"hidden": [16], "activation": "gelu", "l2": 10.0}
# `anchor_penalty`: its keys and their defaults ("weight" has none); the default of the option
ANCHOR_PENALTY_DEFAULTS = {"mode": "pooled", "column": "loftee_hc"}
ANCHOR_PENALTY = {"weight": 1.0, "mode": "pooled", "column": "loftee_hc"}
# options a checkpoint written before they existed (p16_rawema, p19_feat) does not store,
# with the value it was trained with: not the defaults of today
PRE_OPTION_VALUES = {"free_skip": None, "beta1_free": False, "beta1_warmup_epochs": 0, "anchor_penalty": None}
# options of earlier rounds that are gone, with the one value the model has now; a
# checkpoint or a config may still name them
FIXED_OPTIONS = {
    "mono_constraint": "hard",
    "mono_penalty": None,
    "score_tower": True,
    "score_skip": True,
    "na_in_gate": True,
    "ctx_activation": "gelu",
    "exclude_columns": [],
}


def mono_gelu(z: torch.Tensor) -> torch.Tensor:
    """softplus(z) − log 2 on the first ⌊w/2⌋ units, −softplus(−z) + log 2 on the
    rest: both increasing and 0 at 0, one convex and one concave, so the layer can
    bend either way."""
    k = z.shape[-1] // 2
    return torch.cat([F.softplus(z[..., :k]) - LOG2, LOG2 - F.softplus(-z[..., k:])], -1)


# both increasing
ACTIVATIONS = {"tanh": torch.tanh, "mono_gelu": mono_gelu}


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


def _ctx_mlp(d_in: int, hidden: Sequence[int], dropout: float) -> nn.Sequential:
    """T_ctx: Linear → Dropout → GELU per layer, PyTorch's default init, no output
    Linear."""
    layers, d = [], d_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.Dropout(dropout), nn.GELU()]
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
    ):
        super().__init__()
        self.d_free = d_free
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
        """The raw weights used as |W|."""
        return [layer.weight for layer in [*self.mono, self.out]]

    def forward(self, x_free: Optional[torch.Tensor], x_mono: torch.Tensor):
        """x_free [V, d_free] (None when d_free == 0), x_mono [V, d_mono] -> y
        [V, d_out] and the pre-activations of the hidden layers, a list of [V, h_l]."""
        z, pre = x_mono, []
        for l, layer in enumerate(self.mono):
            a = F.linear(z, layer.weight.abs(), layer.bias)
            if self.free is not None:
                a = a + self.free[l](x_free)
            pre.append(a)
            z = self.drop(ACTIVATIONS[self.activations[l]](a))
        return F.linear(z, self.out.weight.abs(), self.out.bias), pre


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


def _check_fixed_options(given: dict):
    """The options of `FIXED_OPTIONS` a checkpoint or config names must have their one value."""
    unknown = sorted(set(given) - set(FIXED_OPTIONS))
    if unknown:
        raise TypeError(f"PerLoFModel got unknown options {unknown}")
    for name, value in given.items():
        fixed = FIXED_OPTIONS[name]
        same = list(value) == fixed if isinstance(fixed, list) else value == fixed
        if not same:
            raise ValueError(
                f"{name}: {value!r} is an option of an earlier perlof_search round that is no longer "
                f"supported; PerLoFModel has {name}: {fixed!r}"
            )


class PerLoFModel(SumStatModelBase):
    model_class_name = "perlof"

    def __init__(
        self,
        annotations: Sequence[str],
        n_genes: int,
        betas: Optional[torch.Tensor] = None,
        sign_batch: Optional[dict] = None,
        consequence_columns: Sequence[str] = CONSEQUENCE_COLUMNS,
        score_columns: Sequence[str] = SCORE_COLUMNS,
        context_columns: Sequence[str] = CONTEXT_COLUMNS,
        na_suffix: str = "_is_na",
        score_signs: Optional[Mapping[str, float]] = None,
        score_transform_stats: Optional[Mapping[str, Sequence[float]]] = None,
        score_clamp: Sequence[float] = (0.0, math.inf),
        score_hidden: Sequence[int] = (32,),
        score_activation: Union[str, Sequence[str]] = "tanh",
        score_dim: int = 4,
        ctx_hidden: Sequence[int] = (8, 8, 8, 8),
        ctx_dropout: float = 0.2,
        head_hidden: Sequence[int] = (32, 32),
        head_activation: Union[str, Sequence[str]] = ("tanh", "mono_gelu"),
        mono_dropout: float = 0.2,
        free_skip: Optional[Mapping] = FREE_SKIP,
        beta1_free: bool = True,
        beta1_warmup_epochs: int = 100,
        anchor_penalty: Optional[Mapping] = ANCHOR_PENALTY,
        optimizer: Optional[dict] = OPTIMIZER,
        metrics: Optional[dict] = METRICS,
        annotation_standardize_dict: Optional[dict] = None,
        val_top_k: int = 5,
        model_class: str = "perlof",
        **fixed_options,
    ):
        """
        annotations: names of the annotation columns, in batch order.
        n_genes: number of training genes.
        betas: the training genes' pLoF anchors β1_j ([n_genes]). Only needed for training; a loaded checkpoint restores them from its weights.
        sign_batch: the training batch, for the signs and lo / hi of the monotone scores where `score_signs` / `score_transform_stats` are not given. Not stored; the signs and lo / hi are.
        consequence_columns: name prefixes of the consequence flags c (NA flags of no score, e.g. `loftee2_is_na`, included where named), see `partition_annotations`.
        score_columns: name prefixes of the monotone scores s: φ_mono is non-decreasing in sign_i · s_i for each. At least one.
        context_columns: name prefixes of the continuous context features f: inputs of T_ctx, unconstrained. A column can't be both a score and a context column.
        na_suffix: the suffix of the NA flags m (of the scores and the context columns), see `partition_annotations`.
        score_signs: {score: ±1} for every monotone score; None: the data sign from `sign_batch`.
        score_transform_stats: {score: [lo, hi]} of the oriented score; None: from `sign_batch`.
        score_clamp: [low, high] bounds of the range-scaled score z, low <= 0 < high; high may be .inf (no upper bound). A missing score is 0: with low = 0 no observed value lies below it.
        score_hidden: widths of T_s's hidden layers.
        score_activation: their activation, "tanh" or "mono_gelu": one for every layer, or a list with one per layer.
        score_dim: width of X_s, T_s's output.
        ctx_hidden: widths of T_ctx's layers; g is the last one's output. At least one.
        ctx_dropout: dropout in T_ctx.
        head_hidden: widths of H's hidden layers. At least one.
        head_activation: the activation of each of H's hidden layers, "tanh" or "mono_gelu".
        mono_dropout: dropout after each activation of T_s and H.
        free_skip: {"hidden": widths (default [16]), "activation": "gelu", "l2": λ_free (default 0)}: the unconstrained φ_free([x, g]) added to φ (see the module docstring); None: the monotone skip |v|ᵀ x instead.
        beta1_free: learn β1_j, starting at `betas` (see the module docstring); needs `anchor_penalty` to fix the scale of φ.
        beta1_warmup_epochs: with beta1_free, keep β1 at the anchors (no gradient) for the first this many epochs; no effect with fixed anchors.
        anchor_penalty: None, or {"weight": λ, "mode": "pooled", "column": the anchor flag (default loftee_hc, the config's sumstats.plof_col)}: the penalty pulling the mean φ of the anchor variants to 1, added to the loss in training (`train_anchor_penalty`).
        optimizer: AdamW settings: "lr", "weight_decay", and the schedule: the lr is multiplied by "lr_decay" every "lr_decay_every" steps (no warmup).
        metrics: {"objective": ..., "objective_mode": ...}, read by `train_once`.
        annotation_standardize_dict: the annotation scaling the model was trained with, stored so that `run_burdens vep` can apply the same one.
        val_top_k: k of the avg_top{k}_* validation metrics.
        model_class: the registry name, stored so `run_burdens vep` picks this class.
        fixed_options: the options of `FIXED_OPTIONS`, only with their one value (older checkpoints and configs name them).
        """
        super().__init__()
        _check_fixed_options(fixed_options)
        # everything but the anchors and the training batch goes into the checkpoint,
        # so `PerLoFModel.load_from_checkpoint(path)` needs no other arguments
        self.save_hyperparameters(ignore=["betas", "sign_batch"])
        score_hidden = _int_list("score_hidden", score_hidden)
        ctx_hidden = _int_list("ctx_hidden", ctx_hidden, non_empty=True)
        head_hidden = _int_list("head_hidden", head_hidden, non_empty=True)
        score_activation = _activations("score_activation", score_activation, score_hidden)
        head_activation = _activations("head_activation", head_activation, head_hidden)
        self._validate(locals())
        self.free_cfg = None if free_skip is None else {**FREE_SKIP_DEFAULTS, **free_skip}
        self.anchor_cfg = None if anchor_penalty is None else {**ANCHOR_PENALTY_DEFAULTS, **anchor_penalty}

        annotations = list(annotations)
        if self.anchor_cfg is not None and self.anchor_cfg["column"] not in annotations:
            raise ValueError(f"anchor_penalty.column {self.anchor_cfg['column']!r} is not among the annotations")
        self._anchor_idx = annotations.index(self.anchor_cfg["column"]) if self.anchor_cfg is not None else None
        # the context columns are partitioned with the scores (so that their NA flags
        # are paired with them) and told apart by name below
        part = partition_annotations(annotations, consequence_columns, [*score_columns, *context_columns], (), na_suffix)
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
        self.ctx_tower = _ctx_mlp(d_ctx, ctx_hidden, ctx_dropout)
        # Γ = 0, softplus(γ) = 1: the gate starts at 1 for every variant
        self.gate = nn.Linear(d_g + d_mono, d_mono)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, math.log(math.e - 1))
        self.score_tower = MonoMLP(0, d_mono, score_hidden, score_dim, score_activation, mono_dropout)
        self.head = MonoMLP(d_g, score_dim, head_hidden, 1, head_activation, mono_dropout, out_scale=HEAD_OUT_SCALE)
        if self.free_cfg is not None:
            layers, d = [], d_mono + d_g
            for h in self.free_cfg["hidden"]:
                layers += [nn.Linear(d, h), nn.GELU()]
                d = h
            out = nn.Linear(d, 1)
            nn.init.normal_(out.weight, std=HEAD_OUT_SCALE * d**-0.5)
            nn.init.zeros_(out.bias)
            self.free_skip = nn.Sequential(*layers, out)
            self.skip = None
        else:
            self.free_skip = None
            self.skip = nn.Linear(d_mono, 1, bias=False)
            nn.init.normal_(self.skip.weight, std=HEAD_OUT_SCALE * d_mono**-0.5)

        # gene level: β1_j (fixed, or learned with beta1_free); b_j = 0
        self._init_gene_level(n_genes, betas, "zero", beta1_free=beta1_free, beta1_warmup_epochs=beta1_warmup_epochs)

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, *args, **kwargs):
        """Lightning's, with the options a checkpoint written before they existed does not
        store set to the values it was trained with (`PRE_OPTION_VALUES`), not to today's
        defaults."""
        hparams = torch.load(checkpoint_path, map_location="cpu", weights_only=False).get("hyper_parameters", {})
        older = {k: v for k, v in PRE_OPTION_VALUES.items() if k not in hparams}
        return super().load_from_checkpoint(checkpoint_path, *args, **{**older, **kwargs})

    def _validate(self, args: dict):
        """Clear errors for the options that the modules would not check."""
        if args["model_class"] != self.model_class_name:
            raise ValueError(f"model_class must be {self.model_class_name!r}, not {args['model_class']!r}")
        clamp = args["score_clamp"]
        if isinstance(clamp, str) or len(list(clamp)) != 2 or not -math.inf < clamp[0] <= 0 < clamp[1]:
            raise ValueError(f"score_clamp must be [low, high] with finite low <= 0 < high (high may be .inf), not {clamp!r}")
        if not isinstance(args["score_dim"], int) or args["score_dim"] < 1:
            raise ValueError(f"score_dim must be an integer >= 1, not {args['score_dim']!r}")
        for name in ("ctx_dropout", "mono_dropout"):
            if not 0.0 <= args[name] < 1.0:
                raise ValueError(f"{name} must be in [0, 1), not {args[name]}")
        extra = set(args["optimizer"] or {}) - OPTIMIZER_KEYS
        if extra:
            raise ValueError(f"unknown optimizer settings {sorted(extra)}; one of {sorted(OPTIMIZER_KEYS)}")
        if not isinstance(args["val_top_k"], int) or args["val_top_k"] < 1:
            raise ValueError(f"val_top_k must be an integer >= 1, not {args['val_top_k']!r}")
        free = args["free_skip"]
        if free is not None:
            if not isinstance(free, Mapping) or set(free) - set(FREE_SKIP_DEFAULTS):
                raise ValueError(f"free_skip must be null or a mapping of {list(FREE_SKIP_DEFAULTS)}, not {free!r}")
            _int_list("free_skip.hidden", free.get("hidden", FREE_SKIP_DEFAULTS["hidden"]))
            if free.get("activation", "gelu") != "gelu":
                raise ValueError(f"free_skip.activation must be gelu, not {free.get('activation')!r}")
            l2 = free.get("l2", 0.0)
            if not isinstance(l2, (int, float)) or l2 < 0:
                raise ValueError(f"free_skip.l2 must be a number >= 0, not {l2!r}")
        if not isinstance(args["beta1_free"], bool):
            raise ValueError(f"beta1_free must be true or false, not {args['beta1_free']!r}")
        warm = args["beta1_warmup_epochs"]
        if isinstance(warm, bool) or not isinstance(warm, int) or warm < 0:
            raise ValueError(f"beta1_warmup_epochs must be an integer >= 0, not {warm!r}")
        anchor = args["anchor_penalty"]
        if anchor is not None:
            if not isinstance(anchor, Mapping) or set(anchor) - {"weight", *ANCHOR_PENALTY_DEFAULTS}:
                raise ValueError(f"anchor_penalty must be null or a mapping of weight, mode, column, not {anchor!r}")
            if anchor.get("mode", "pooled") != "pooled":
                raise ValueError(f"anchor_penalty.mode must be pooled, not {anchor.get('mode')!r}")
            if not isinstance(anchor.get("weight"), (int, float)) or anchor["weight"] < 0:
                raise ValueError(f"anchor_penalty.weight must be a number >= 0, not {anchor.get('weight')!r}")
        if args["beta1_free"] and not (anchor is not None and anchor["weight"] > 0):
            logger.warning("beta1_free without anchor_penalty: the scale of φ is not identified")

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
        params = self.head.positive_parameters() + self.score_tower.positive_parameters()
        if self.skip is not None:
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
        gate = F.softplus(self.gate(torch.cat([g, (~observed).to(g.dtype)], -1)))
        return dict(g=g, observed=observed, gate=gate, z=self.transform(s[:, self.mono_pos], observed))

    def _phi(self, g: torch.Tensor, x: torch.Tensor):
        """φ [V] from g and the gated scores x = gate ⊙ z, the pre-activations of T_s's
        and H's hidden layers, and φ_free [V] (None without `free_skip`; part of φ)."""
        x_s, pre_score = self.score_tower(None, x)
        phi, pre_head = self.head(g, x_s)
        phi = phi.squeeze(-1)
        phi_free = None
        if self.free_skip is not None:
            phi_free = self.free_skip(torch.cat([x, g.to(x.dtype)], -1)).squeeze(-1)
            phi = phi + phi_free
        else:
            phi = phi + F.linear(x, self.skip.weight.abs()).squeeze(-1)
        return phi, pre_score, pre_head, phi_free

    def forward_terms(self, annotations: torch.Tensor) -> dict:
        """φ [V], the gate [V, d_s] and the pre-activations of T_s's and H's hidden
        layers (lists of [V, h_l])."""
        c = self._context(annotations)
        phi, pre_score, pre_head, phi_free = self._phi(c["g"], c["z"] * c["gate"])
        return dict(
            phi=phi, gate=c["gate"], observed=c["observed"], pre_score=pre_score, pre_head=pre_head, phi_free=phi_free
        )

    def _batch_penalties(self, phi: torch.Tensor, batch: dict) -> dict:
        """`anchor_penalty`: anchor_penalty (see the module docstring)."""
        if self.anchor_cfg is None:
            return {}
        return {"anchor_penalty": (float(self.anchor_cfg["weight"]), self._anchor_penalty(phi, batch))}

    def _anchor_penalty(self, phi: torch.Tensor, batch: dict) -> torch.Tensor:
        """(φ̄ − 1)², φ̄ the w-weighted mean φ of all the batch's anchor variants; 0 if
        the batch has none."""
        w = batch["weight"].float() * (batch["annotations"][:, self._anchor_idx] > 0.5).float()
        if not (w > 0).any():
            return phi.float().sum() * 0.0
        return ((w * phi.float()).sum() / w.sum() - 1.0) ** 2

    def score_variants(self, annotations: torch.Tensor) -> torch.Tensor:
        """φ for every variant, [V]."""
        return self.forward_terms(annotations)["phi"]

    def mono_grad(self, annotations: torch.Tensor) -> torch.Tensor:
        """sign_i · ∂φ/∂s_i with respect to the raw monotone score columns (the gate
        included), [V, d_s]; ≥ 0 without `free_skip`. Also under `no_grad` /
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
        """φ [V]; with `free_skip` the free_l2 penalty; as validation extras the gate,
        where each monotone score is observed, the consequence class, and per variant the
        fraction of tanh units of T_s and of H with |pre-activation| > 3 and, per
        mono_gelu layer k of T_s / H, the fraction of its units beyond that
        (`lin_score_<k>`, `lin_head_<k>`)."""
        t = self.forward_terms(annotations)
        extras = {"observed": t["observed"], "cons_class": self.consequence_class(annotations), "gate": t["gate"]}
        beyond = lambda p: (p.abs() > SATURATION).float()  # noqa: E731
        for tower, net in [("score", self.score_tower), ("head", self.head)]:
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

        * mono_grad_<score>: mean sign_i · ∂φ/∂s_i (the raw column, so the gate included;
          ≥ 0 without free_skip) over the val variants where score i is observed; left out
          if it is observed in none. mono_grad_n_<score>: the number of those variants.
          mono_grad_neg_frac_<score> (free_skip): the fraction of them where it is < 0.
        * gate_obs_<score>, gate_miss_<score>: the mean gate of score i where it is
          observed / missing; gate_<score>_<class>: its mean gate per consequence class
          (`CONSEQUENCE_CLASSES`, then "other"). Left out when empty.
        * skip_weight_<score> (free_skip: null): |v_i|.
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
                if self.free_skip is not None:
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
        the skip / φ_free), none on the biases (γ included) and on a free β1."""
        return [
            {"params": [p for p in self.parameters() if p.ndim == 2], "weight_decay": weight_decay},
            {"params": [p for p in self.parameters() if p.ndim != 2], "weight_decay": 0.0},
        ]
