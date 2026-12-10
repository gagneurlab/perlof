"""`PerlofModel`: φ monotone in the variant scores, each score scaled by a context gate.

configs/genebass_sumstats.yaml (`model`) sets every option; it is `p29_permask_balanced_hcz3` of
the model search.

Variant k in unit j: ŷ_k = β1_j · φ_k. The config decides the annotation classes
(`partition_annotations`): c the consequence flags (`consequence_columns`), s the monotone scores
(`score_columns`), f the continuous context features (`context_columns`), m all their NA flags,
and m_s the NA flags of the monotone scores (a zero column for a score without a flag):

    g     = T_ctx([c, m, f])                MLP (Linear → Dropout → GELU per layer), no output Linear
    z_i   = clamp((sign_i s_i − lo_i) / (hi_i − lo_i), score_clamp), 0 where s_i is missing
    gate  = softplus(Γ [g, m_s] + γ)        [V, d_s], > 0; Γ = 0, γ = log(e − 1) at init, so gate ≡ 1
    x     = gate ⊙ z
    X_s   = T_s(x)                          tanh / mono_gelu hidden layers, all weights |W|, linear output of width score_dim
    h     = H(g; X_s)                       every hidden layer: act(A_l g + |W_l| h_{l−1} + e_l), A_l unconstrained
    φ     = |w|ᵀ h_L + b + φ_free([x, g])   output layer: positive weights, no context; φ_free see below

The scores arrive standardised by the data prep; lo_i / hi_i are the 0.1% / 99.9% quantiles of
the oriented score sign_i · s_i over the training variants where it is observed, so z_i ≈ [0, 1]
there. `score_clamp` [0, .inf] leaves the top open and puts 0, the value of a missing score, at
the benign end: no observed value counts as more benign than "missing".

Monotonicity of the core φ_mono = |w|ᵀ h_L + b: non-decreasing in sign_i · s_i for every observed
score i, in every context (every c, m and f), because

1. z_i is non-decreasing in sign_i · s_i (an increasing affine map, clamped);
2. the gate is > 0 and neither g nor m_s depends on s, so ∂x_i/∂z_i = gate_i > 0;
3. every weight on a path from x to φ_mono is used as |W| (T_s, the h-path of every layer of H
   and H's output; `positive_parameters`);
4. every activation on that path is increasing (tanh, and `mono_gelu`), and dropout rescales by
   a non-negative factor.

sign_i is the sign of the pooled within-unit covariance of s_i with β̂_k/β1_j on the training
variants where score i is observed (`_score_signs`), unless `score_signs` fixes it. The signs
and lo / hi are stored in the hparams, so a checkpoint needs no data.

Free part (`free_skip`): a small unconstrained MLP over the gated scores and the context,

    φ = φ_mono + φ_free,   φ_free = MLP_free([x, g])   (GELU hidden layers, linear output)

φ_free can decrease in a score. The penalty λ_free · mean φ_free² over the batch's variants
(`free_skip.l2`, logged as `train_free_l2`) and the weight decay shrink it, so a departure from
monotone has to pay for itself; `val_free_rms` shows its size. Its output layer starts at
out_scale · N(0, 1/d_in), as H's.

Free anchors (`beta1_free`): β1_j is a parameter, initialised at the anchor (the IVW mean β̂ of
the unit's anchor variants, by default its LOFTEE HC calls; `anchor_columns`) and trained with φ (no weight decay; the weight EMA averages it
too). With `beta1_warmup_epochs` β1 stays at the anchor for that many epochs, so φ is fitted
first and β1 freed after. ŷ = β1 · φ then only fixes φ up to a common factor (φ·c with β1/c fits
as well), so the scale comes from `anchor_penalty` λ,

    λ · (φ̄ − 1)²      φ̄ = Σ_k w_k φ_k / Σ_k w_k over all anchor variants k of the batch,
                       whatever their unit

`val_beta1_rel_change` (mean |β1_j / β1_j^init − 1|) shows how far the anchors moved.
"""

import logging
import math
from typing import Optional, Union
from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from perlof.models.annotation_classes import (
    mask_scores,
    partition_annotations,
    score_na_flags,
)
from perlof.models.base import SumStatModelBase

logger = logging.getLogger(__name__)

NA_SUFFIX = "_is_na"
# the default anchor variants (of the pLoF anchor β1 and of `anchor_penalty`): the LOFTEE HC calls.
# `data.anchor_columns` replaces it: a variant is an anchor variant if any of the columns is 1
ANCHOR_COLUMNS = ("loftee_hc",)
# H's output weights and φ_free's start at out_scale · N(0, 1/d_in): φ ≈ 0 at init
# instead of a sum of positive terms of order one (not exactly 0: |w| has no gradient there)
HEAD_OUT_SCALE = 0.01
LOG2 = math.log(2.0)
OPTIMIZER_KEYS = {"lr", "weight_decay", "lr_decay", "lr_decay_every"}
FREE_SKIP_KEYS = {"hidden", "l2"}
# lo_i / hi_i: these quantiles of each score's oriented observed training values
RANGE_QUANTILES = (0.001, 0.999)


def mono_gelu(z: torch.Tensor) -> torch.Tensor:
    """softplus(z) − log 2 on the first ⌊w/2⌋ units, −softplus(−z) + log 2 on the
    rest: both increasing and 0 at 0, one convex and one concave, so the layer can
    bend either way."""
    k = z.shape[-1] // 2
    return torch.cat([F.softplus(z[..., :k]) - LOG2, LOG2 - F.softplus(-z[..., k:])], -1)


# both increasing
# the slope of `leaky_tanh` where tanh is flat
LEAKY_TANH_SLOPE = 0.05


def leaky_tanh(z: torch.Tensor) -> torch.Tensor:
    """tanh(z) + LEAKY_TANH_SLOPE · z: tanh's flat ends, but a slope of at least LEAKY_TANH_SLOPE, so a unit
    driven far into saturation still gets a gradient back (a tanh head can saturate for every variant and stay
    there, φ then constant)."""
    return torch.tanh(z) + LEAKY_TANH_SLOPE * z


ACTIVATIONS = {"tanh": torch.tanh, "mono_gelu": mono_gelu, "leaky_tanh": leaky_tanh}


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
    """sign_i of the pooled within-unit covariance of s_i with β̂_k/β1_j, over the
    variants where score i is observed.

    Within each unit both are centred on their weighted mean over those variants, with
    the loss weights w_k, and the covariances are summed over units. A zero or
    undefined covariance (a constant score) gives +1. `s` [V, d] must already be
    masked (no NaN where `observed` [V, d] is False).
    """
    s = s.double()
    gene_idx = gene_idx.long()
    G = beta1.shape[0]
    y = (target.double() / beta1.double()[gene_idx])[:, None]
    w = weight.double()[:, None] * observed.double()  # [V, d]
    total_w = torch.zeros(G, s.shape[1], dtype=torch.float64).index_add_(0, gene_idx, w)
    a = w / torch.where(total_w > 0, total_w, 1.0)[gene_idx]  # sums to 1 per unit and score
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

    def forward(self, x_free: Optional[torch.Tensor], x_mono: torch.Tensor) -> torch.Tensor:
        """x_free [V, d_free] (None when d_free == 0), x_mono [V, d_mono] -> y [V, d_out]."""
        z = x_mono
        for l, layer in enumerate(self.mono):
            a = F.linear(z, layer.weight.abs(), layer.bias)
            if self.free is not None:
                a = a + self.free[l](x_free)
            z = self.drop(ACTIVATIONS[self.activations[l]](a))
        return F.linear(z, self.out.weight.abs(), self.out.bias)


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


class PerlofModel(SumStatModelBase):
    model_class_name = "perlof"

    def __init__(
        self,
        annotations: Sequence[str],
        n_genes: int,
        consequence_columns: Sequence[str],
        score_columns: Sequence[str],
        context_columns: Sequence[str],
        score_clamp: Sequence[float],
        score_hidden: Sequence[int],
        score_activation: Union[str, Sequence[str]],
        score_dim: int,
        ctx_hidden: Sequence[int],
        ctx_dropout: float,
        head_hidden: Sequence[int],
        head_activation: Union[str, Sequence[str]],
        mono_dropout: float,
        free_skip: Mapping,
        beta1_free: bool,
        beta1_warmup_epochs: int,
        anchor_penalty: Optional[float],
        optimizer: Mapping,
        betas: Optional[torch.Tensor] = None,
        sign_batch: Optional[dict] = None,
        score_signs: Optional[Mapping[str, float]] = None,
        score_transform_stats: Optional[Mapping[str, Sequence[float]]] = None,
        annotation_standardize_dict: Optional[dict] = None,
        model_class: str = "perlof",
        anchor_columns: Sequence[str] = ANCHOR_COLUMNS,
    ):
        """
        annotations: names of the annotation columns, in batch order.
        n_genes: number of training units (gene-trait pairs).
        consequence_columns: name prefixes of the consequence flags c (NA flags of no score, e.g. `loftee2_is_na`, included where named), see `partition_annotations`.
        score_columns: name prefixes of the monotone scores s: φ_mono is non-decreasing in sign_i · s_i for each. At least one.
        context_columns: name prefixes of the continuous context features f: inputs of T_ctx, unconstrained. A column can't be both a score and a context column.
        score_clamp: [low, high] bounds of the range-scaled score z, low <= 0 < high; high may be .inf (no upper bound). A missing score is 0: with low = 0 no observed value lies below it.
        score_hidden: widths of T_s's hidden layers.
        score_activation: their activation, "tanh" or "mono_gelu": one for every layer, or a list with one per layer.
        score_dim: width of X_s, T_s's output.
        ctx_hidden: widths of T_ctx's layers; g is the last one's output. At least one.
        ctx_dropout: dropout in T_ctx.
        head_hidden: widths of H's hidden layers. At least one.
        head_activation: the activation of each of H's hidden layers, "tanh" or "mono_gelu".
        mono_dropout: dropout after each activation of T_s and H.
        free_skip: {"hidden": widths, "l2": λ_free}: the unconstrained φ_free([x, g]) added to φ (see the module docstring).
        beta1_free: learn β1_j, starting at `betas` (see the module docstring); needs `anchor_penalty` to fix the scale of φ.
        beta1_warmup_epochs: with beta1_free, keep β1 at the anchors (no gradient) for the first this many epochs.
        anchor_penalty: λ of the penalty pulling the mean φ of the anchor variants to 1 (`train_anchor_penalty`), or None.
        optimizer: AdamW settings: "lr", "weight_decay", and the schedule: the lr is multiplied by "lr_decay" every "lr_decay_every" steps.
        betas: the training units' pLoF anchors β1_j ([n_genes]). Only needed for training; a loaded checkpoint restores them from its weights.
        sign_batch: the training batch, for the signs and lo / hi of the monotone scores where `score_signs` / `score_transform_stats` are not given. Not stored; the signs and lo / hi are.
        score_signs: {score: ±1} for every monotone score; None: the data sign from `sign_batch`.
        score_transform_stats: {score: [lo, hi]} of the oriented score; None: from `sign_batch`.
        annotation_standardize_dict: the annotation scaling the model was trained with, stored so that `perlof.scoring` can apply the same one.
        model_class: the registry name, stored so `perlof.models.load_model` picks this class.
        anchor_columns: the 0/1 annotations of the anchor variants of `anchor_penalty` (any of them 1), as `data.anchor_columns` of the training table.
        """
        super().__init__()
        # everything but the anchors and the training batch goes into the checkpoint,
        # so `perlof.models.load_model(path)` needs no other arguments
        self.save_hyperparameters(ignore=["betas", "sign_batch"])
        score_hidden = _int_list("score_hidden", score_hidden)
        ctx_hidden = _int_list("ctx_hidden", ctx_hidden, non_empty=True)
        head_hidden = _int_list("head_hidden", head_hidden, non_empty=True)
        score_activation = _activations("score_activation", score_activation, score_hidden)
        head_activation = _activations("head_activation", head_activation, head_hidden)
        self._validate(locals())

        annotations = list(annotations)
        self._anchor_idx = None
        if anchor_penalty is not None:
            missing = [c for c in anchor_columns if c not in annotations]
            if missing:
                raise ValueError(f"anchor_penalty needs the anchor columns {missing} among the annotations")
            self._anchor_idx = [annotations.index(c) for c in anchor_columns]
        # the context columns are partitioned with the scores (so that their NA flags
        # are paired with them) and told apart by name below
        part = partition_annotations(annotations, consequence_columns, [*score_columns, *context_columns], NA_SUFFIX)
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
        layers, d = [], d_mono + d_g
        for h in free_skip["hidden"]:
            layers += [nn.Linear(d, h), nn.GELU()]
            d = h
        out = nn.Linear(d, 1)
        nn.init.normal_(out.weight, std=HEAD_OUT_SCALE * d**-0.5)
        nn.init.zeros_(out.bias)
        self.free_skip = nn.Sequential(*layers, out)

        # unit level: β1_j, fixed or learned with beta1_free
        self._init_gene_level(n_genes, betas, beta1_free=beta1_free, beta1_warmup_epochs=beta1_warmup_epochs)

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
        if set(args["optimizer"]) != OPTIMIZER_KEYS:
            raise ValueError(f"optimizer must set exactly {sorted(OPTIMIZER_KEYS)}, not {sorted(args['optimizer'])}")
        free = args["free_skip"]
        if not isinstance(free, Mapping) or set(free) != FREE_SKIP_KEYS:
            raise ValueError(f"free_skip must be a mapping of {sorted(FREE_SKIP_KEYS)}, not {free!r}")
        _int_list("free_skip.hidden", free["hidden"])
        if not isinstance(free["l2"], (int, float)) or free["l2"] < 0:
            raise ValueError(f"free_skip.l2 must be a number >= 0, not {free['l2']!r}")
        if not isinstance(args["beta1_free"], bool):
            raise ValueError(f"beta1_free must be true or false, not {args['beta1_free']!r}")
        warm = args["beta1_warmup_epochs"]
        if isinstance(warm, bool) or not isinstance(warm, int) or warm < 0:
            raise ValueError(f"beta1_warmup_epochs must be an integer >= 0, not {warm!r}")
        anchor = args["anchor_penalty"]
        if anchor is not None and (isinstance(anchor, bool) or not isinstance(anchor, (int, float)) or anchor < 0):
            raise ValueError(f"anchor_penalty must be null or a number >= 0, not {anchor!r}")
        columns = args["anchor_columns"]
        if isinstance(columns, str) or not columns or not all(isinstance(c, str) for c in columns):
            raise ValueError(f"anchor_columns must be a non-empty list of column names, not {columns!r}")
        if args["beta1_free"] and not anchor:
            logger.warning("beta1_free without anchor_penalty: the scale of φ is not identified")

    def _resolve_signs(self, score_signs, sign_batch) -> dict:
        """{monotone score: ±1.0}, from `score_signs` or the data sign of `sign_batch`
        on the observed values."""
        mono = self.monotone_names
        if score_signs is None:
            if sign_batch is None:
                raise ValueError(
                    "PerlofModel needs score_signs or sign_batch (the training batch) "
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
            raise ValueError("PerlofModel needs score_transform_stats or sign_batch (the training batch)")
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
        """The raw weights the model uses as |W| (T_s, H's h-path and output)."""
        return self.head.positive_parameters() + self.score_tower.positive_parameters()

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

    def _gated_scores(self, annotations: torch.Tensor):
        """The context g [V, d_g], the gated scores x = gate ⊙ z [V, d_s], the gate and where
        each monotone score is observed: everything before T_s and H."""
        s = annotations[:, self.s_idx]
        g = self.ctx_tower(torch.cat([annotations[:, self.c_idx], annotations[:, self.m_idx], s[:, self.free_pos]], -1))
        observed = self.mono_observed(annotations)
        gate = F.softplus(self.gate(torch.cat([g, (~observed).to(g.dtype)], -1)))
        x = self.transform(s[:, self.mono_pos], observed) * gate
        return g, x, gate, observed

    def forward_terms(self, annotations: torch.Tensor) -> dict:
        """φ [V], its free part φ_free [V], the gate [V, d_s] and where each monotone score is
        observed [V, d_s]."""
        g, x, gate, observed = self._gated_scores(annotations)
        phi = self.head(g, self.score_tower(None, x)).squeeze(-1)
        phi_free = self.free_skip(torch.cat([x, g.to(x.dtype)], -1)).squeeze(-1)
        return dict(phi=phi + phi_free, phi_free=phi_free, gate=gate, observed=observed)

    def score_variants(self, annotations: torch.Tensor) -> torch.Tensor:
        """φ for every variant, [V]."""
        return self.forward_terms(annotations)["phi"]

    @torch.no_grad()
    def head_dead_fraction(self, annotations: torch.Tensor, min_slope: float = 0.05) -> float:
        """The share of the variants for which every unit of H's last hidden layer is flat (activation slope
        < `min_slope`), in eval mode: their φ does not respond to the scores and no gradient reaches the monotone
        path. A model whose head has collapsed in saturation (tanh: φ about constant) has 1; a trained one ~0.1
        or less. 0 for leaky_tanh, whose slope is at least LEAKY_TANH_SLOPE."""
        training = self.training
        self.eval()
        try:
            g, x, _, _ = self._gated_scores(annotations)
            h = self.score_tower(None, x)
            for l, layer in enumerate(self.head.mono):
                pre = F.linear(h, layer.weight.abs(), layer.bias) + (self.head.free[l](g) if self.head.free is not None else 0)
                act = ACTIVATIONS[self.head.activations[l]]
                h = act(pre)
            slope = (act(pre + 1e-3) - act(pre)) / 1e-3
        finally:
            self.train(training)
        return float((slope < min_slope).all(1).float().mean())

    def mono_grad(self, annotations: torch.Tensor) -> torch.Tensor:
        """sign_i · ∂φ/∂s_i with respect to the raw monotone score columns (the gate
        included), [V, d_s]; ≥ 0 where φ_free does not go against it. Also under `no_grad` /
        `inference_mode`."""
        with torch.inference_mode(False), torch.enable_grad():
            # an inference tensor (a batch moved to the device in validation) can not
            # be used in autograd; its clone outside inference mode can
            x = annotations.clone().requires_grad_()
            # the variants are independent, so the gradient of the sum is per variant
            (grad,) = torch.autograd.grad(self.score_variants(x).sum(), x)
        return (grad[:, self.s_idx[self.mono_pos]].float() * self.mono_sign).detach()

    # --- SumStatModelBase ------------------------------------------------------
    def _score(self, annotations: torch.Tensor):
        """φ [V], the free_l2 penalty, and φ_free as the validation extra."""
        t = self.forward_terms(annotations)
        penalties = {"free_l2": (float(self.hparams.free_skip["l2"]), t["phi_free"].float().pow(2).mean())}
        return t["phi"], penalties, {"phi_free": t["phi_free"]}

    def _batch_penalties(self, phi: torch.Tensor, batch: dict) -> dict:
        """`anchor_penalty`: (φ̄ − 1)², φ̄ the w-weighted mean φ of all the batch's anchor
        variants; 0 if the batch has none."""
        if self._anchor_idx is None:
            return {}
        w = batch["weight"].float() * (batch["annotations"][:, self._anchor_idx] > 0.5).any(1).float()
        if not (w > 0).any():
            value = phi.float().sum() * 0.0
        else:
            value = ((w * phi.float()).sum() / w.sum() - 1.0) ** 2
        return {"anchor_penalty": (float(self.hparams.anchor_penalty), value)}

    def _epoch_metrics(self, cat, keys) -> dict:
        """Val only: free_rms, sqrt(mean φ_free²) over the val variants; with beta1_free,
        beta1_rel_change, mean |β1_j / β1_j^init − 1| over the training units."""
        metrics = {"free_rms": cat("phi_free").float().pow(2).mean().sqrt()}
        if self.hparams.beta1_free and hasattr(self, "beta1_init"):
            init = self.beta1_init
            ok = init != 0
            if ok.any():
                metrics["beta1_rel_change"] = (self.beta1.detach().float()[ok] / init[ok] - 1).abs().mean()
        return metrics

    def _param_groups(self, weight_decay: float) -> list:
        """Weight decay on every 2-D weight (T_ctx, the gate's Γ, T_s, H with its A_l,
        φ_free), none on the biases (γ included) and on a free β1."""
        return [
            {"params": [p for p in self.parameters() if p.ndim == 2], "weight_decay": weight_decay},
            {"params": [p for p in self.parameters() if p.ndim != 2], "weight_decay": 0.0},
        ]
