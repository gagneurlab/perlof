"""`GatedMonoModel`: φ monotone in the variant scores, with the scores entering raw
and a context gate on each of them.

Variant k in gene j: ŷ_k = β1_j · φ_k + b_j, as for every model (`SumStatModelBase`).
The config decides the annotation classes (`partition_annotations`): c the
consequence flags (`consequence_columns`), s_mono the monotone scores
(`score_columns`), s_free the continuous context features (`context_columns`), m all
their NA flags, and m_mono the NA flags of the monotone scores (a zero column for a
score without a flag):

    g      = T_ctx([c, m, s_free])               MLP (Linear → Dropout → LeakyReLU or GELU per layer), no output Linear; without m with na_in_context: false
    gate   = softplus(Γ [g, m_mono] + γ)          [V, d_mono], > 0; Γ = 0, γ = log(e − 1) at init, so gate ≡ 1   (if score_gate); without m_mono with na_in_gate: false
    z      = T(sign ⊙ s_mono)                     score_transformation: iqr (T = id), zscore, range (min-max onto ≈ [0, 1], clamped), or learnt (monotone calibrator)
    x      = gate ⊙ z                             s = raw standardised scores, fill kept (no masking) unless mask_missing_scores (iqr / zscore: z_i = 0 where s_i is missing); learnt: z_i = μ_i (missing_value "learned") or 0 ("zero") where s_i is missing
    X_s    = T_s(x)                               tanh / mono_gelu hidden layers, all weights |W|, linear output of width score_dim
    z      = H(g; X_s)                            every hidden layer: act(A_l g + |W_l| z_{l-1} + e_l), A_l unconstrained
    φ      = |w|ᵀ z_H + b  [+ |v|ᵀ x] [+ uᵀ c_o]  output layer: positive weights, no context; w small at init, so φ ≈ 0; the skip |v|ᵀ x with score_skip; uᵀ c_o, unconstrained, on the consequence flags named by offset_columns (u = 0 at init)
    ŷ_k    = β1_j · φ_k + b_j

Penalties (off by default): head_out_l2 · ‖w‖² on H's output weights and skip_l2 · ‖v‖²
on the skip's, added to the loss on top of the optimizer's weight decay; anchor_l2 ·
mean_j (φ̄_j^anchor − 1)², where φ̄_j^anchor is gene j's weighted mean φ over its anchor
variants (`anchor_column`, the pLoF flag β1_j is the weighted mean effect of): by the
definition of β1_j their mean score is 1. gate_l1 · the mean gate over the observed
(variant, score) pairs of `gate_l1_classes` × `gate_l1_scores`: a score acts within a
consequence class only where that lowers the loss by more than the penalty.

Every score enters raw: standardised, with the fill value the data prep imputed where
it is missing (asinh first with `score_asinh`). With "iqr" and "zscore" the model never
masks a score with (1 − m): a missing monotone score contributes its fill value, scaled
by the gate (which sees m_mono, so it can learn a different scale for a filled value
than for an observed one). The fill is only benign-looking for scores with sign +1: it
sits at the low end of the raw scale, so for a score with sign −1 it lands at the
damaging end of sign ⊙ s. With "learnt" a missing score is replaced instead, in
calibrated space, by its learned missing value μ_i = sigmoid(c_i) ∈ (0, 1) (≈ 0.01 at
init), which the gate then scales like an observed value; φ does not depend on the
raw fill then. `missing_value: zero` fixes μ_i = 0 instead (the calibrated minimum), and
`mask_missing_scores` (iqr / zscore) sets a missing score to 0 after the transformation,
z ⊙ (1 − m_mono): in both cases a missing score adds nothing to the gate's input x, so
nothing to T_s's or the skip's input.

Monotonicity: φ is non-decreasing in sign_i · s_i for every observed monotone score
i, in every context (every c, m and s_free), because (the calibrator of "learnt" is
non-decreasing too)

1. every weight on a path from s_mono to φ is used as |W| (T_s, the z-path of every
   layer of H, and H's output);
2. every activation on that path is increasing (tanh, and `mono_gelu`: softplus(z) −
   log 2 on half the units, −softplus(−z) + log 2 on the other half), and dropout
   rescales by a non-negative factor;
3. the gate is > 0, and neither g nor m_mono depends on s_mono, so ∂x_i/∂s_i =
   sign_i · gate_i > 0.

sign_i is the sign of the pooled within-gene covariance of s_i with β̂_k/β1_j on the
training variants where score i is observed (`_score_signs`), unless `score_signs`
fixes it; stored in the hparams as {score: ±1}.
"""

import logging
import math
import os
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

# H's output weights start at out_scale · N(0, 1/d_in): φ ≈ 0 at init instead of a
# sum of positive terms of order one (not exactly 0: |w| has no gradient there)
HEAD_OUT_SCALE = 0.01
LOG2 = math.log(2.0)

OPTIMIZER_KEYS = {"lr", "weight_decay", "lr_decay", "lr_decay_every"}


def mono_gelu(z: torch.Tensor) -> torch.Tensor:
    """softplus(z) − log 2 on the first ⌊w/2⌋ units, −softplus(−z) + log 2 on the
    rest: both increasing and 0 at 0, one convex and one concave, so the layer can
    bend either way."""
    k = z.shape[-1] // 2
    return torch.cat([F.softplus(z[..., :k]) - LOG2, LOG2 - F.softplus(-z[..., k:])], -1)


ACTIVATIONS = {"tanh": torch.tanh, "mono_gelu": mono_gelu}
SCORE_TRANSFORMATIONS = ("iqr", "zscore", "range", "learnt")
# "range": the quantiles of each score's oriented observed training values mapped onto 0 and 1,
# and the clamp beyond them. The median/IQR scaling of the data prep blows up scores with a
# point mass at 0 (pangolin_score, absplice2_max reach 10²-10³); this keeps every score O(1)
RANGE_QUANTILES = (0.001, 0.999)
RANGE_MARGIN = 0.5
# the calibrator's keypoints span these quantiles of each score's observed values
KEYPOINT_QUANTILES = (0.005, 0.995)


def _keypoints(values: torch.Tensor, k: int) -> list:
    """k strictly increasing keypoints for one score: its quantiles at k levels
    evenly spaced over `KEYPOINT_QUANTILES`, ties (a point mass, e.g. many 0s) merged
    and the gap left filled by splitting the widest interval in half, repeatedly."""
    values = values.double()
    levels = torch.linspace(*KEYPOINT_QUANTILES, k, dtype=torch.float64)
    kp = torch.unique(torch.quantile(values, levels)).tolist()
    if len(kp) < 2:  # a constant score: any unit interval around it
        kp = [kp[0] - 0.5, kp[0] + 0.5]
    while len(kp) < k:
        i = max(range(len(kp) - 1), key=lambda j: kp[j + 1] - kp[j])
        kp.insert(i + 1, (kp[i] + kp[i + 1]) / 2)
    return kp


def _range(values: torch.Tensor) -> list:
    """[q_lo, q_hi] of one score's oriented values for "range": its `RANGE_QUANTILES`,
    else (a point mass holding both) its min and max, else (a constant) a unit interval
    around it."""
    values = values.double()
    lo, hi = torch.quantile(values, torch.tensor(RANGE_QUANTILES, dtype=torch.float64)).tolist()
    if not hi > lo:
        lo, hi = float(values.min()), float(values.max())
    if not hi > lo:
        lo, hi = lo - 0.5, lo + 0.5
    return [lo, hi]


CALIBRATOR_INITS = ("quantile", "linear")
# `linear` init: no increment below this fraction of the equal share 1 / (K − 1)
LINEAR_INIT_FLOOR = 0.1
MISSING_VALUE_INIT = 0.01
MISSING_VALUES = ("learned", "zero")


def _floored_shares(width: torch.Tensor, floor: float) -> torch.Tensor:
    """Each row of `width` [d, K−1] (≥ 0, summing to 1) with every entry raised to at
    least `floor` and the others scaled down proportionally, so that the row still
    sums to 1: repeatedly fix the entries below the floor at it and share what is left
    among the rest in proportion to their width."""
    out = width.clone()
    for row in range(width.shape[0]):
        w, fixed = width[row], torch.zeros_like(width[row], dtype=torch.bool)
        while True:
            free_total = w[~fixed].sum()
            share = (1 - floor * fixed.sum()) * w / free_total
            low = ~fixed & (share < floor)
            if not low.any():
                break
            fixed |= low
        out[row] = torch.where(fixed, torch.full_like(w, floor), share)
    return out


class MonoCalibrator(nn.Module):
    """f(x) [V, d]: a piecewise-linear, non-decreasing function of each column of x,
    on that column's keypoints `kp` [d, K] (strictly increasing). The learned
    parameters are the increments between keypoints, softplus(raw) > 0, summing to 1
    at init (see `init`), so f starts on [0, 1]. Values beyond the outer keypoints are clamped (f = 0 below, the sum
    of the increments above).

    init "quantile": equal increments 1 / (K − 1), so f starts as the empirical CDF of
    the score over the keypoints; "linear": increments proportional to the spacing
    (the straight line from (kp_0, 0) to (kp_K−1, 1)), each floored at
    `LINEAR_INIT_FLOOR` of the equal share so that no segment starts untrainable (the
    gradient through softplus is sigmoid(raw), vanishing for a tiny increment); both
    sum to 1 per score."""

    def __init__(self, kp: torch.Tensor, init: str = "quantile"):
        super().__init__()
        self.register_buffer("kp", kp)
        n = kp.shape[1] - 1
        if init == "quantile":
            width = torch.full((kp.shape[0], n), 1.0 / n)
        elif init == "linear":
            width = _floored_shares(
                (kp[:, 1:] - kp[:, :-1]) / (kp[:, -1:] - kp[:, :1]), LINEAR_INIT_FLOOR / n
            )
        else:
            raise ValueError(f"calibrator init must be one of {list(CALIBRATOR_INITS)}, not {init!r}")
        self.raw = nn.Parameter(torch.log(torch.expm1(width)))

    def increments(self) -> torch.Tensor:
        return F.softplus(self.raw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pos = (x.unsqueeze(-1) - self.kp[:, :-1]) / (self.kp[:, 1:] - self.kp[:, :-1])
        return (pos.clamp(0, 1) * self.increments()).sum(-1)


# T_ctx's activation: it never sees the monotone scores, so any activation keeps φ monotone
CTX_ACTIVATIONS = {"leaky_relu": nn.LeakyReLU, "gelu": nn.GELU}
# hparams that checkpoints written before the option existed lack, with the behaviour of the
# code that wrote them where the current default differs (T_ctx was LeakyReLU only)
LEGACY_HPARAMS = {"ctx_activation": "leaky_relu"}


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


def _ctx_mlp(d_in: int, hidden: Sequence[int], dropout: float, activation: str = "leaky_relu") -> nn.Sequential:
    """The MLP model's hidden layers: Linear → Dropout → activation each (LeakyReLU, as
    the MLP model, or GELU), PyTorch's default init, no output Linear."""
    layers, d = [], d_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.Dropout(dropout), CTX_ACTIVATIONS[activation]()]
        d = h
    return nn.Sequential(*layers)


class MonoMLP(nn.Module):
    """y = MLP(x_free; x_mono) [V, d_out], non-decreasing in every x_mono column.

    Hidden layer l: z_l = dropout(act_l(|W_l| z_{l−1} + e_l + A_l x_free)), z_0 =
    x_mono; output y = |W_out| z_L + b. W_l and W_out are raw weights in `nn.Linear`s,
    used as |W| in `forward` (`positive_weight`). A_l, the free input's own Linear (no
    bias) of every hidden layer, is unconstrained; x_free does not enter the output
    layer. Activations are "tanh" or "mono_gelu", one per hidden layer. Raw weights
    start at N(0, 1/d_in) (d_in the layer's inputs, x_free included), the output
    layer's at N(0, out_scale²/d_in), biases at 0.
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
        hidden, activations = list(hidden), list(activations)
        if d_free < 0 or d_mono < 1 or d_out < 1 or any(h < 1 for h in hidden):
            raise ValueError(
                f"MonoMLP needs d_free >= 0, d_mono >= 1, d_out >= 1 and hidden widths "
                f">= 1, not d_free={d_free}, d_mono={d_mono}, hidden={hidden}, d_out={d_out}"
            )
        if d_free > 0 and not hidden:
            raise ValueError("MonoMLP: the free input enters the hidden layers only; give one")
        if len(activations) != len(hidden):
            raise ValueError(f"{len(activations)} activations for {len(hidden)} hidden layers")
        unknown = [a for a in activations if a not in ACTIVATIONS]
        if unknown:
            raise ValueError(f"unknown activations {unknown}; one of {list(ACTIVATIONS)}")
        self.d_free = d_free
        self.activations = activations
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

    def positive_weight(self, layer: nn.Linear) -> torch.Tensor:
        """A constrained layer's weight as used: |W|."""
        return layer.weight.abs()

    def forward(self, x_free: Optional[torch.Tensor], x_mono: torch.Tensor):
        """x_free [V, d_free] (None when d_free == 0), x_mono [V, d_mono] -> y
        [V, d_out] and the pre-activations of the hidden layers, a list of [V, h_l]."""
        if (x_free is None) != (self.d_free == 0):
            raise ValueError(f"x_free must be given exactly when d_free > 0 (d_free={self.d_free})")
        z, pre = x_mono, []
        for l, layer in enumerate(self.mono):
            a = F.linear(z, self.positive_weight(layer), layer.bias)
            if self.free is not None:
                a = a + self.free[l](x_free)
            pre.append(a)
            z = self.drop(ACTIVATIONS[self.activations[l]](a))
        return F.linear(z, self.positive_weight(self.out), self.out.bias), pre


def _int_list(name, value, non_empty=False) -> list:
    if isinstance(value, (int, str)) or any(not isinstance(h, int) or h < 1 for h in value):
        raise ValueError(f"{name} must be a list of integers >= 1, not {value!r}")
    if non_empty and not value:
        raise ValueError(f"{name} must have at least one layer")
    return list(value)


class GatedMonoModel(SumStatModelBase):
    model_class_name = "gated_mono"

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
        score_gate: bool = True,
        score_asinh: bool = False,
        score_transformation: str = "iqr",
        calibrator_keypoints: int = 16,
        calibrator_init: str = "quantile",
        missing_value: str = "learned",
        mask_missing_scores: bool = False,
        score_transform_stats: Optional[Mapping[str, Sequence[float]]] = None,
        score_skip: bool = False,
        na_in_context: bool = True,
        na_in_gate: bool = True,
        head_out_l2: float = 0.0,
        skip_l2: float = 0.0,
        offset_columns: Sequence[str] = (),
        anchor_l2: float = 0.0,
        anchor_column: str = "loftee_hc",
        gate_l1: float = 0.0,
        gate_l1_classes: Sequence[str] = (),
        gate_l1_scores: Sequence[str] = (),
        score_hidden: Sequence[int] = (32,),
        score_activation: Union[str, Sequence[str]] = "tanh",
        score_dim: int = 4,
        ctx_hidden: Sequence[int] = (8, 8, 8, 8),
        ctx_dropout: float = 0.2,
        ctx_activation: str = "gelu",
        head_hidden: Sequence[int] = (32, 32),
        head_activation: Sequence[str] = ("mono_gelu", "mono_gelu"),
        mono_dropout: float = 0.2,
        gene_bias: str = "zero",
        gene_bias_l2: float = 0.0,
        optimizer: Optional[dict] = None,
        metrics: Optional[dict] = None,
        annotation_standardize_dict: Optional[dict] = None,
        val_top_k: int = 5,
        model_class: str = "gated_mono",
    ):
        """
        annotations: names of the annotation columns, in batch order.
        n_genes: number of training genes.
        betas: the training genes' pLoF anchors β1_j ([n_genes]). Only needed for training; a loaded checkpoint restores them from its weights.
        sign_batch: the training batch, for the data_sign of the monotone scores when `score_signs` is not given. Not stored; the signs are.
        consequence_columns: name prefixes of the consequence flags c (NA flags of no score, e.g. `loftee2_is_na`, included where named), see `partition_annotations`.
        score_columns: name prefixes of the monotone scores s_mono: φ is non-decreasing in sign_i · s_i for each. At least one.
        context_columns: name prefixes of the continuous context features s_free: inputs of T_ctx, unconstrained. A column can't be both a score and a context column.
        exclude_columns, na_suffix: columns dropped first, and the suffix of the NA flags m (of the scores and the context columns), see `partition_annotations`.
        score_signs: {score: ±1} for every monotone score; None: the data_sign from `sign_batch`. Stored as {score: ±1}.
        score_gate: multiply each monotone score by its gate softplus(Γ[g, m_mono] + γ); off: gate ≡ 1.
        score_asinh: use asinh(s_mono) for the monotone scores (`score_columns`) only, to compress their long tails; asinh is increasing, so φ stays monotone in the standardised score. The context columns are left as they are.
        score_transformation: how the oriented monotone scores sign ⊙ s_mono enter (the data prep has already scaled every continuous annotation by median/IQR): "iqr" as they are; "zscore" centred and scaled by the mean and sd of the score's observed training values; "range" (sign ⊙ s − q_lo) / (q_hi − q_lo), q_lo / q_hi the 0.1% / 99.9% quantiles of the oriented observed training values, clamped to [−0.5, 1.5] (bounded: no path extrapolates); "learnt" through a `MonoCalibrator`, a learned non-decreasing piecewise-linear map onto ≈ [0, 1] on keypoints at quantiles of the score's observed oriented training values (straight line at init, clamped beyond the outer keypoints). Applied before the gate: x = gate ⊙ T(sign ⊙ s).
        calibrator_keypoints: K, the calibrator's number of keypoints per score (≥ 2), from the 0.5th to the 99.5th percentile.
        calibrator_init: "quantile" (equal increments: f starts as the empirical CDF over the keypoints) or "linear" (increments ∝ the keypoint spacing, each at least 10% of the equal share).
        missing_value: "learnt" only: a missing score's calibrated value, "learned" (μ_i = sigmoid(c_i), ≈ 0.01 at init) or "zero" (μ_i = 0 fixed, no parameter).
        mask_missing_scores: "iqr" / "zscore" / "range" only: set a missing score to 0 after the transformation (z ⊙ (1 − m_mono)) instead of keeping its fill.
        score_transform_stats: {score: values} for "zscore" ([mean, sd]), "range" ([q_lo, q_hi] of the oriented values) and "learnt" (the K keypoints); None: from `sign_batch` (the training batch). Stored, so a checkpoint needs no data.
        score_skip: add a direct path from the scores to φ, |v|ᵀ x with v ≥ 0 (per score; x includes the gate, so its slope still depends on context). v starts small, as H's output weights.
        na_in_context: feed all NA flags m to T_ctx (off: T_ctx sees [c, s_free] only, so a missing annotation does not shift g, the head's context).
        na_in_gate: feed the monotone scores' NA flags m_mono to the gate (off: the gate sees g only).
        head_out_l2: weight of the penalty ‖w‖² on H's output weights (as used, |w|), added to the loss; 0: none.
        skip_l2: weight of the penalty ‖v‖² on the skip's weights; needs score_skip.
        offset_columns: name prefixes of consequence flags c_o (a subset of c) that add a learned, unconstrained uᵀ c_o to φ (u = 0 at init): a direct per-flag shift, 0 for a variant with none of them set. Empty: none.
        anchor_l2: weight of the anchor-consistency penalty, the mean over the batch's genes of (φ̄_j − 1)², φ̄_j the gene's loss-weighted mean φ over its `anchor_column` variants; 0: none.
        anchor_column: the annotation column flagging the anchor variants (the config's sumstats.plof_col); only read with anchor_l2 > 0.
        gate_l1: weight of the gate penalty, the mean gate over the (variant, monotone score) pairs where the score is observed, of the variants in `gate_l1_classes` and the scores in `gate_l1_scores`: a score keeps its influence in a class only where it lowers the loss by more than the penalty. 0: none. Needs score_gate.
        gate_l1_classes: the consequence classes (`CONSEQUENCE_CLASSES`, "other") whose variants the gate penalty covers; empty: every variant.
        gate_l1_scores: name prefixes of the monotone scores the gate penalty covers; empty: every monotone score.
        score_hidden: widths of T_s's hidden layers.
        score_activation: their activation, "tanh" or "mono_gelu": one for every layer, or a list with one per layer.
        score_dim: width of X_s, T_s's output.
        ctx_hidden: widths of T_ctx's layers (Linear → Dropout → activation); g is the last one's output. At least one.
        ctx_dropout: dropout in T_ctx.
        ctx_activation: T_ctx's activation, "leaky_relu" (as the MLP model) or "gelu".
        head_hidden: widths of H's hidden layers. At least one.
        head_activation: the activation of each of H's hidden layers, "tanh" or "mono_gelu".
        mono_dropout: dropout after each activation of T_s and H.
        gene_bias: the per-gene bias b_j: "free" (learned), "zero" (b_j = 0) or "shrunk" (learned, with the penalty gene_bias_l2·‖b‖²).
        gene_bias_l2: weight of the penalty on b_j; > 0 with "shrunk", 0 otherwise.
        optimizer: AdamW settings: "lr", "weight_decay", and the schedule: the lr is multiplied by "lr_decay" every "lr_decay_every" steps (no warmup).
        metrics: {"objective": ..., "objective_mode": ...}, read by `train_once`.
        annotation_standardize_dict: the annotation scaling the model was trained with, stored so that `run_burdens vep` can apply the same one.
        val_top_k: k of the avg_top{k}_* validation metrics.
        model_class: the registry name, stored so `run_burdens vep` picks this class.
        """
        super().__init__()
        # everything but the anchors and the training batch goes into the checkpoint,
        # so `GatedMonoModel.load_from_checkpoint(path)` needs no other arguments
        self.save_hyperparameters(ignore=["betas", "sign_batch"])
        score_hidden = _int_list("score_hidden", score_hidden)
        if isinstance(score_activation, str):
            score_activation = [score_activation] * len(score_hidden)
        ctx_hidden = _int_list("ctx_hidden", ctx_hidden, non_empty=True)
        head_hidden = _int_list("head_hidden", head_hidden, non_empty=True)
        self._validate(locals())

        annotations = list(annotations)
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
        self.score_names = [annotations[i] for i in part["score"]]
        self.free_names = [n for n in self.score_names if n.startswith(tuple(context_columns))]
        both = [n for n in self.free_names if n.startswith(tuple(score_columns))]
        if both:
            raise ValueError(f"in both score_columns and context_columns: {both}")
        self.monotone_names = [n for n in self.score_names if n not in self.free_names]
        if not self.monotone_names:
            raise ValueError("score_columns selects no column; T_s needs at least one")
        logger.info(
            "c (%d): %s | s_mono (%d): %s | s_free (%d): %s | m (%d): %s",
            len(part["consequence"]), [annotations[i] for i in part["consequence"]],
            len(self.monotone_names), self.monotone_names,
            len(self.free_names), self.free_names,
            len(part["na"]), [annotations[i] for i in part["na"]],
        )
        for name, names in [("mono_pos", self.monotone_names), ("free_pos", self.free_names)]:
            self.register_buffer(
                name,
                torch.tensor([self.score_names.index(n) for n in names], dtype=torch.long),
                persistent=False,
            )

        # the consequence class of each variant, for the gate metrics
        self.class_names = [*CONSEQUENCE_CLASSES, OTHER]
        for k, columns in enumerate(CONSEQUENCE_CLASSES.values()):
            self.register_buffer(
                f"class_idx_{k}",
                torch.tensor([annotations.index(c) for c in columns if c in annotations], dtype=torch.long),
                persistent=False,
            )

        # sign_i, into the checkpoint with the other hyperparameters
        signs = self._resolve_signs(score_signs, sign_batch)
        self.hparams["score_signs"] = signs
        self.register_buffer(
            "mono_sign",
            torch.tensor([signs[n] for n in self.monotone_names], dtype=torch.float32),
            persistent=False,
        )
        width = max(len(n) for n in self.monotone_names)
        logger.info(
            "Monotone score signs (%s):\n%s",
            "given" if score_signs is not None else "data_sign, observed values",
            "\n".join(f"  {n:<{width}}  {signs[n]:+.0f}" for n in self.monotone_names),
        )

        # the score transformation, its statistics into the checkpoint as the signs
        stats = self._resolve_transform_stats(score_transform_stats, sign_batch)
        self.hparams["score_transform_stats"] = stats
        self.calibrator = None
        self.missing_logit = None
        if score_transformation == "zscore":
            mean_sd = torch.tensor([stats[n] for n in self.monotone_names], dtype=torch.float32)
            self.register_buffer("z_mean", mean_sd[:, 0], persistent=False)
            self.register_buffer("z_sd", mean_sd[:, 1], persistent=False)
        elif score_transformation == "range":
            lo_hi = torch.tensor([stats[n] for n in self.monotone_names], dtype=torch.float32)
            self.register_buffer("r_lo", lo_hi[:, 0], persistent=False)
            self.register_buffer("r_hi", lo_hi[:, 1], persistent=False)
        elif score_transformation == "learnt":
            self.calibrator = MonoCalibrator(
                torch.tensor([stats[n] for n in self.monotone_names], dtype=torch.float32),
                calibrator_init,
            )
            if missing_value == "learned":
                # μ_i = sigmoid(c_i), the calibrated value of a missing score
                c0 = math.log(MISSING_VALUE_INIT / (1 - MISSING_VALUE_INIT))
                self.missing_logit = nn.Parameter(torch.full((len(self.monotone_names),), c0))

        offset_idx = [i for i in part["consequence"] if annotations[i].startswith(tuple(offset_columns))]
        if offset_columns and not offset_idx:
            raise ValueError(f"offset_columns {list(offset_columns)} select no consequence column")
        self.register_buffer("o_idx", torch.tensor(offset_idx, dtype=torch.long), persistent=False)
        self.offset_names = [annotations[i] for i in offset_idx]
        if anchor_l2 > 0 and anchor_column not in annotations:
            raise ValueError(f"anchor_l2 needs the anchor_column {anchor_column!r} among the annotations")
        self._anchor_idx = annotations.index(anchor_column) if anchor_column in annotations else None
        # the gate penalty's classes (indices in class_names) and scores (a 0/1 mask)
        unknown = [c for c in gate_l1_classes if c not in self.class_names]
        if unknown:
            raise ValueError(f"gate_l1_classes {unknown} unknown; one of {self.class_names}")
        penalized = [not gate_l1_scores or n.startswith(tuple(gate_l1_scores)) for n in self.monotone_names]
        if not any(penalized):
            raise ValueError(f"gate_l1_scores {list(gate_l1_scores)} select no monotone score")
        self.register_buffer(
            "gate_l1_class_idx",
            torch.tensor([self.class_names.index(c) for c in gate_l1_classes], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer("gate_l1_score_mask", torch.tensor(penalized), persistent=False)
        d_c, d_m = len(part["consequence"]), len(part["na"])
        d_mono, d_free = len(self.monotone_names), len(self.free_names)
        d_g = ctx_hidden[-1]
        d_ctx_m = d_m if na_in_context else 0
        self.ctx_tower = _ctx_mlp(d_c + d_ctx_m + d_free, ctx_hidden, ctx_dropout, ctx_activation)
        if score_gate:
            # Γ = 0, softplus(γ) = 1: the gate starts at 1 for every variant
            self.gate = nn.Linear(d_g + (d_mono if na_in_gate else 0), d_mono)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, math.log(math.e - 1))
        else:
            self.gate = None
        self.score_tower = MonoMLP(
            0, d_mono, score_hidden, score_dim, score_activation, mono_dropout
        )
        self.head = MonoMLP(
            d_g, score_dim, head_hidden, 1, head_activation, mono_dropout, out_scale=HEAD_OUT_SCALE
        )
        if score_skip:
            # |v| used, v ~ HEAD_OUT_SCALE · N(0, 1/d): the skip starts ≈ 0, as H's output
            self.skip = nn.Linear(d_mono, 1, bias=False)
            nn.init.normal_(self.skip.weight, std=HEAD_OUT_SCALE * d_mono**-0.5)
        else:
            self.skip = None
        if offset_idx:
            self.offset = nn.Linear(len(offset_idx), 1, bias=False)
            nn.init.zeros_(self.offset.weight)
        else:
            self.offset = None

        # gene level: β1_j, b_j
        self._init_gene_level(n_genes, betas, gene_bias)

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, *args, **kwargs):
        """Lightning's `load_from_checkpoint`, except that an hparam in LEGACY_HPARAMS the
        checkpoint lacks takes the value the model was trained with, not the current default
        (explicit kwargs still win)."""
        if isinstance(checkpoint_path, (str, os.PathLike)):
            stored = torch.load(checkpoint_path, map_location="cpu", weights_only=False).get("hyper_parameters", {})
            for k, v in LEGACY_HPARAMS.items():
                if k not in stored:
                    kwargs.setdefault(k, v)
        return super().load_from_checkpoint(checkpoint_path, *args, **kwargs)

    def _validate(self, args: dict):
        """Clear errors for the options that the modules would not check."""
        if args["model_class"] != self.model_class_name:
            raise ValueError(f"model_class must be {self.model_class_name!r}, not {args['model_class']!r}")
        if args["gene_bias"] not in ("free", "zero", "shrunk"):
            raise ValueError(f"gene_bias must be 'free', 'zero' or 'shrunk', not {args['gene_bias']!r}")
        l2 = args["gene_bias_l2"]
        if args["gene_bias"] == "shrunk" and not l2 > 0:
            raise ValueError(f"gene_bias 'shrunk' needs gene_bias_l2 > 0, not {l2!r}")
        if args["gene_bias"] != "shrunk" and l2 != 0:
            raise ValueError(f"gene_bias_l2 is only used with gene_bias 'shrunk' (gene_bias={args['gene_bias']!r})")
        if args["score_transformation"] not in SCORE_TRANSFORMATIONS:
            raise ValueError(
                f"score_transformation must be one of {list(SCORE_TRANSFORMATIONS)}, not {args['score_transformation']!r}"
            )
        if args["calibrator_init"] not in CALIBRATOR_INITS:
            raise ValueError(f"calibrator_init must be one of {list(CALIBRATOR_INITS)}, not {args['calibrator_init']!r}")
        k = args["calibrator_keypoints"]
        if not isinstance(k, int) or isinstance(k, bool) or k < 2:
            raise ValueError(f"calibrator_keypoints must be an integer >= 2, not {k!r}")
        if args["missing_value"] not in MISSING_VALUES:
            raise ValueError(f"missing_value must be one of {list(MISSING_VALUES)}, not {args['missing_value']!r}")
        if args["missing_value"] != "learned" and args["score_transformation"] != "learnt":
            raise ValueError("missing_value only applies to score_transformation 'learnt'")
        if args["mask_missing_scores"] is True and args["score_transformation"] == "learnt":
            raise ValueError("mask_missing_scores applies to 'iqr' / 'zscore' / 'range'; with 'learnt' use missing_value: zero")
        for name in ("head_out_l2", "skip_l2", "anchor_l2", "gate_l1"):
            v = args[name]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not v >= 0:
                raise ValueError(f"{name} must be a number >= 0, not {v!r}")
        if args["skip_l2"] > 0 and args["score_skip"] is not True:
            raise ValueError("skip_l2 needs score_skip: true")
        if args["gate_l1"] > 0 and args["score_gate"] is not True:
            raise ValueError("gate_l1 needs score_gate: true")
        for name in ("score_gate", "score_asinh", "score_skip", "mask_missing_scores", "na_in_context", "na_in_gate"):
            if not isinstance(args[name], bool):
                raise ValueError(f"{name} must be true or false, not {args[name]!r}")
        if not isinstance(args["score_dim"], int) or args["score_dim"] < 1:
            raise ValueError(f"score_dim must be an integer >= 1, not {args['score_dim']!r}")
        # score_activation: a string is already one per layer (see __init__)
        activation = args["score_activation"]
        if isinstance(activation, str) or len(list(activation)) != len(list(args["score_hidden"])):
            raise ValueError(
                f"score_activation must be one activation, or a list with one per score_hidden layer "
                f"({args['score_hidden']!r}), not {activation!r}"
            )
        unknown = [a for a in activation if a not in ACTIVATIONS]
        if unknown:
            raise ValueError(f"score_activation {unknown} unknown; one of {list(ACTIVATIONS)}")
        activation = args["head_activation"]
        if isinstance(activation, str) or len(list(activation)) != len(list(args["head_hidden"])):
            raise ValueError(
                f"head_activation must be a list with one activation per head_hidden layer "
                f"({args['head_hidden']!r}), not {activation!r}"
            )
        unknown = [a for a in activation if a not in ACTIVATIONS]
        if unknown:
            raise ValueError(f"head_activation {unknown} unknown; one of {list(ACTIVATIONS)}")
        if args["ctx_activation"] not in CTX_ACTIVATIONS:
            raise ValueError(
                f"ctx_activation must be one of {list(CTX_ACTIVATIONS)}, not {args['ctx_activation']!r}"
            )
        for name in ("ctx_dropout", "mono_dropout"):
            if not 0.0 <= args[name] < 1.0:
                raise ValueError(f"{name} must be in [0, 1), not {args[name]}")
        extra = set(args["optimizer"] or {}) - OPTIMIZER_KEYS
        if extra:
            raise ValueError(f"unknown optimizer settings {sorted(extra)}; one of {sorted(OPTIMIZER_KEYS)}")
        if not isinstance(args["val_top_k"], int) or args["val_top_k"] < 1:
            raise ValueError(f"val_top_k must be an integer >= 1, not {args['val_top_k']!r}")

    def _resolve_transform_stats(self, given, sign_batch) -> Optional[dict]:
        """{monotone score: values} of the score transformation ("zscore": [mean, sd];
        "learnt": the keypoints), from `given` or the observed values of `sign_batch`
        (oriented, as the calibrator sees them); None for "iqr"."""
        kind = self.hparams.score_transformation
        if kind == "iqr":
            return None
        mono = self.monotone_names
        n_values = 2 if kind in ("zscore", "range") else self.hparams.calibrator_keypoints
        if given is not None:
            if set(given) != set(mono) or any(len(given[n]) != n_values for n in mono):
                raise ValueError(
                    f"score_transform_stats must give {n_values} values for each monotone score {mono}"
                )
            return {n: [float(v) for v in given[n]] for n in mono}
        if sign_batch is None:
            raise ValueError(
                f"score_transformation {kind!r} needs score_transform_stats or sign_batch (the training batch)"
            )
        annotations = sign_batch["annotations"]
        m = annotations[:, self.m_idx]
        s = self._transform_mono(annotations[:, self.s_idx][:, self.mono_pos]).double()
        observed = ~score_na_flags(m, self.flag_of_score)[:, self.mono_pos]
        stats = {}
        for i, name in enumerate(mono):
            values = s[observed[:, i], i]
            if values.numel() < 2:
                raise ValueError(f"score_transformation {kind!r}: {name} is observed in fewer than 2 training variants")
            if kind == "zscore":
                sd = float(values.std())
                stats[name] = [float(values.mean()), sd if sd > 0 else 1.0]
            elif kind == "range":
                stats[name] = _range(self.hparams.score_signs[name] * values)
            else:
                stats[name] = _keypoints(self.hparams.score_signs[name] * values, n_values)
        return stats

    def _resolve_signs(self, score_signs, sign_batch) -> dict:
        """{monotone score: ±1.0}, from `score_signs` or the data_sign of `sign_batch`
        on the observed values."""
        mono = self.monotone_names
        if score_signs is None:
            if sign_batch is None:
                raise ValueError(
                    "GatedMonoModel needs score_signs or sign_batch (the training batch) "
                    "for the direction of the monotone scores"
                )
            annotations = sign_batch["annotations"]
            m = annotations[:, self.m_idx]
            # the only masking in this model: the fill values would bias the covariance
            s = mask_scores(annotations[:, self.s_idx], m, self.flag_of_score)[:, self.mono_pos]
            # on the values the model sees
            s = self._transform_mono(s)
            observed = ~score_na_flags(m, self.flag_of_score)[:, self.mono_pos]
            data_sign = _score_signs(
                s, observed, sign_batch["target"], sign_batch["weight"],
                sign_batch["beta1"], sign_batch["variant_gene_idx"],
            )
            signs = dict(zip(mono, data_sign))
        elif isinstance(score_signs, Mapping):
            missing = [n for n in mono if n not in score_signs]
            extra = [n for n in score_signs if n not in mono]
            if missing or extra:
                raise ValueError(
                    f"score_signs must give a sign for exactly the monotone scores {mono}: "
                    f"missing {missing}, not monotone {extra}"
                )
            signs = {n: score_signs[n] for n in mono}
        else:
            raise ValueError(f"score_signs must be null or {{score: ±1}}, not {score_signs!r}")
        bad = {n: v for n, v in signs.items() if v not in (1, -1)}
        if bad:
            raise ValueError(f"score_signs must be +1 or -1: {bad}")
        return {n: float(v) for n, v in signs.items()}

    # --- variant scores ------------------------------------------------------
    def _transform_mono(self, s_mono: torch.Tensor) -> torch.Tensor:
        """asinh(s_mono) with `score_asinh`, else s_mono."""
        return torch.asinh(s_mono) if self.hparams.score_asinh else s_mono

    def missing_values(self) -> torch.Tensor:
        """μ [d_mono] ("learnt"): the calibrated value of each missing score (0 with
        missing_value "zero")."""
        if self.missing_logit is None:
            return torch.zeros(len(self.monotone_names), device=self.mono_sign.device)
        return torch.sigmoid(self.missing_logit)

    def transform(self, s_mono: torch.Tensor, observed: Optional[torch.Tensor] = None) -> torch.Tensor:
        """T(sign ⊙ s_mono) [V, d_mono], non-decreasing in sign_i · s_i: the oriented
        scores ("iqr"), z-scored ("zscore": sign ⊙ (s − mean) / sd), min-max scaled
        and clamped ("range": (sign ⊙ s − q_lo) / (q_hi − q_lo) in [−0.5, 1.5]), or through the
        calibrator ("learnt"), where a score that is not `observed` [V, d_mono] is its
        missing value μ_i whatever its fill. With mask_missing_scores ("iqr" / "zscore" / "range")
        a score that is not `observed` is 0."""
        kind = self.hparams.score_transformation
        if kind == "zscore":
            z = self.mono_sign * (s_mono - self.z_mean) / self.z_sd
        elif kind == "range":
            z = ((self.mono_sign * s_mono - self.r_lo) / (self.r_hi - self.r_lo)).clamp(-RANGE_MARGIN, 1 + RANGE_MARGIN)
        else:
            z = self.mono_sign * s_mono
        if kind != "learnt":
            if self.hparams.get("mask_missing_scores", False) and observed is not None:
                # where, not a product: a NaN fill would survive 0 · NaN
                return torch.where(observed, z, torch.zeros_like(z))
            return z
        if observed is None:
            return self.calibrator(z)
        # the fill never reaches the calibrator (a NaN fill would poison the gradient)
        f = self.calibrator(torch.where(observed, z, torch.zeros_like(z)))
        return torch.where(observed, f, self.missing_values().to(f.dtype))

    def calibration_curves(self, n: int = 200) -> dict:
        """For plotting after training ("learnt"): {score: (s, f)}, the calibrator on a
        grid of n standardised values s of the score spanning its keypoints (in the
        score's own direction, after asinh with `score_asinh`)."""
        if self.calibrator is None:
            raise ValueError("calibration_curves needs score_transformation 'learnt'")
        curves = {}
        with torch.no_grad():
            for i, name in enumerate(self.monotone_names):
                kp = self.calibrator.kp[i]
                grid = torch.linspace(float(kp[0]), float(kp[-1]), n, device=kp.device)
                x = torch.zeros(n, len(self.monotone_names), device=kp.device)
                x[:, i] = grid
                f = self.calibrator(x)[:, i]
                curves[name] = ((self.mono_sign[i] * grid).cpu(), f.cpu())
        return curves

    def forward_terms(self, annotations: torch.Tensor) -> dict:
        """φ [V], the gate [V, d_mono] (None without `score_gate`) and the
        pre-activations of T_s's and H's hidden layers (lists of [V, h_l])."""
        c = annotations[:, self.c_idx]
        m = annotations[:, self.m_idx]
        s = annotations[:, self.s_idx]
        s_mono = self._transform_mono(s[:, self.mono_pos])
        ctx_in = [c, m, s[:, self.free_pos]] if self.hparams.get("na_in_context", True) else [c, s[:, self.free_pos]]
        g = self.ctx_tower(torch.cat(ctx_in, -1))
        missing = score_na_flags(m, self.flag_of_score)[:, self.mono_pos]
        x = self.transform(s_mono, ~missing)
        gate = None
        if self.gate is not None:
            gate_in = [g, missing.to(g.dtype)] if self.hparams.get("na_in_gate", True) else [g]
            gate = F.softplus(self.gate(torch.cat(gate_in, -1)))
            x = x * gate
        x_s, pre_score = self.score_tower(None, x)
        phi, pre_head = self.head(g, x_s)
        phi = phi.squeeze(-1)
        if self.skip is not None:
            phi = phi + F.linear(x, self.skip.weight.abs()).squeeze(-1)
        if self.offset is not None:
            phi = phi + self.offset(annotations[:, self.o_idx]).squeeze(-1)
        return dict(phi=phi, gate=gate, pre_score=pre_score, pre_head=pre_head)

    def score_variants(self, annotations: torch.Tensor) -> torch.Tensor:
        """φ for every variant, [V]."""
        return self.forward_terms(annotations)["phi"]

    def mono_grad(self, annotations: torch.Tensor) -> torch.Tensor:
        """sign_i · ∂φ/∂s_i with respect to the raw monotone score columns (the gate
        included), [V, d_mono]; ≥ 0 by construction. Also under `no_grad` /
        `inference_mode`."""
        with torch.inference_mode(False), torch.enable_grad():
            # an inference tensor (a batch moved to the device in validation) can not
            # be used in autograd; its clone outside inference mode can
            x = annotations.clone().requires_grad_()
            # the variants are independent, so the gradient of the sum is per variant
            (grad,) = torch.autograd.grad(self.score_variants(x).sum(), x)
        return (grad[:, self.s_idx[self.mono_pos]].float() * self.mono_sign).detach()

    def mono_observed(self, annotations: torch.Tensor) -> torch.Tensor:
        """[V, d_mono] bool: True where the monotone score is observed (its NA flag
        is 0; a score without a flag always is)."""
        return ~score_na_flags(annotations[:, self.m_idx], self.flag_of_score)[:, self.mono_pos]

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
        """φ [V]; the penalties head_out_l2 / skip_l2 / gate_l1 where > 0; as validation extras the gate, where each monotone
        score is observed, the consequence class, and per variant the fraction of
        tanh units of T_s and of H with |pre-activation| > 3 and, per mono_gelu layer
        k of T_s / H, the fraction of its units beyond that (`lin_score_<k>`,
        `lin_head_<k>`)."""
        t = self.forward_terms(annotations)
        extras = {
            "observed": self.mono_observed(annotations),
            "cons_class": self.consequence_class(annotations),
        }
        if t["gate"] is not None:
            extras["gate"] = t["gate"]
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
        if self.hparams.get("head_out_l2", 0.0) > 0:
            penalties["head_out_l2"] = (self.hparams.head_out_l2, self.head.out.weight.pow(2).sum())
        if self.hparams.get("skip_l2", 0.0) > 0:
            penalties["skip_l2"] = (self.hparams.skip_l2, self.skip.weight.pow(2).sum())
        if self.hparams.get("gate_l1", 0.0) > 0:
            penalties["gate_l1"] = (self.hparams.gate_l1, self._gate_penalty(t["gate"], extras))
        return t["phi"], penalties, extras

    def _gate_penalty(self, gate: torch.Tensor, extras: dict) -> torch.Tensor:
        """The mean gate over the penalized (variant, score) pairs (see `gate_l1`); 0
        if the batch has none."""
        covered = extras["observed"] & self.gate_l1_score_mask
        if self.gate_l1_class_idx.numel():
            covered = covered & torch.isin(extras["cons_class"], self.gate_l1_class_idx)[:, None]
        n = covered.sum()
        if n == 0:
            return gate.new_zeros(())
        return (gate.float() * covered).sum() / n

    def _batch_penalties(self, phi: torch.Tensor, batch: dict) -> dict:
        """anchor_l2 > 0: the mean over the batch's genes with anchor variants of
        (Σ_k w_k φ_k / Σ_k w_k − 1)², k the gene's anchor variants in the batch."""
        if not self.hparams.get("anchor_l2", 0.0) > 0:
            return {}
        gene_idx = batch["variant_gene_idx"].long()
        w = batch["weight"].float() * (batch["annotations"][:, self._anchor_idx] > 0.5).float()
        G = batch["beta1"].shape[0]
        total = w.new_zeros(G).index_add_(0, gene_idx, w)
        mean_phi = w.new_zeros(G).index_add_(0, gene_idx, w * phi.float()) / total.clamp(min=1e-12)
        has = total > 0
        value = ((mean_phi - 1.0) ** 2)[has].mean() if has.any() else phi.new_zeros(())
        return {"anchor_penalty": (self.hparams.anchor_l2, value)}

    def validation_step(self, batch: dict, batch_idx: int):
        super().validation_step(batch, batch_idx)
        # here and not in `_score`, which also scores the train genes at epoch end
        self.validation_step_outputs[-1]["extras"]["mono_grad"] = self.mono_grad(batch["annotations"])

    def _epoch_metrics(self, cat, keys) -> dict:
        """Val only, over the val variants:

        * mono_grad_<score>: mean sign_i · ∂φ/∂s_i (≥ 0; the raw column, so the gate
          included) over the val variants where score i is observed; left out if it is
          observed in none. mono_grad_n_<score>: the number of those variants.
        * gate_obs_<score>, gate_miss_<score> (score_gate): the mean gate of score i
          where it is observed / missing; gate_<score>_<class>: its mean gate per
          consequence class (`CONSEQUENCE_CLASSES`, then "other"). Left out when empty.
        * tanh_saturation_score, tanh_saturation_head: fraction of (variant, unit)
          pairs of the tanh layers of T_s / of H with |pre-activation| > 3.
          mono_gelu_frac_linear_<k> / mono_gelu_frac_linear_score_<k>: the same
          fraction for H's / T_s's mono_gelu layer k, where softplus is linear on one
          side and flat on the other.
        """
        metrics = {}
        observed = cat("observed")
        grad = cat("mono_grad").float()
        n = observed.sum(0)
        mean = (grad * observed).sum(0) / n.clamp(min=1)
        for i, name in enumerate(self.monotone_names):
            metrics[f"mono_grad_n_{name}"] = n[i].float()
            if n[i] > 0:
                metrics[f"mono_grad_{name}"] = mean[i]
        if "gate" in keys:
            gate, cls = cat("gate").float(), cat("cons_class")
            for i, name in enumerate(self.monotone_names):
                for label, sel in [("obs", observed[:, i]), ("miss", ~observed[:, i])]:
                    if sel.any():
                        metrics[f"gate_{label}_{name}"] = gate[sel, i].mean()
                for k, cls_name in enumerate(self.class_names):
                    sel = cls == k
                    if sel.any():
                        metrics[f"gate_{name}_{cls_name}"] = gate[sel, i].mean()
        if self.missing_logit is not None:
            has_flag = self.flag_of_score[self.mono_pos] >= 0
            for name, mu, flagged in zip(self.monotone_names, self.missing_values().detach(), has_flag):
                if flagged:  # a score without an NA flag is never missing
                    metrics[f"missing_value_{name}"] = mu
        if self.skip is not None:
            for name, v in zip(self.monotone_names, self.skip.weight.detach().abs()[0]):
                metrics[f"skip_weight_{name}"] = v
        if self.offset is not None:
            for name, u in zip(self.offset_names, self.offset.weight.detach()[0]):
                metrics[f"offset_{name}"] = u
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
        """Weight decay on every 2-D weight (T_ctx, the gate's Γ, T_s, H with its
        A_l, the skip), none on the biases (γ included), b_j, the calibrator's
        increments (decay would pull them all to softplus(0), whatever the spacing) or
        the missing values' logits c_i (1-D)."""
        calibrator = self.calibrator.raw if self.calibrator is not None else None
        decay = [p for p in self.parameters() if p.ndim == 2 and p is not calibrator]
        no_decay = [p for p in self.parameters() if p.ndim != 2 or p is calibrator]
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
