"""The PERLoF model, and loading a trained one from its checkpoint.

A checkpoint stores everything the model needs in its hyperparameters (the annotation list,
the fitted annotation scaling, the score signs and ranges, the architecture) and its class
under `model_class`, the key of `MODEL_REGISTRY`; `load_model` needs nothing else.
"""

import logging

import torch

from perlof.models.base import SumStatModelBase
from perlof.models.perlof import PerlofModel

logger = logging.getLogger(__name__)

MODEL_REGISTRY = {
    "perlof": PerlofModel,
}

# hparams of the released checkpoints (p29_permask_balanced_hcz3) for options the model has
# since dropped, with the one value it supports: checked and removed on load
LEGACY_HPARAMS = {
    "exclude_columns": [],
    "na_suffix": "_is_na",
    "na_in_gate": True,
    "score_tower": True,
    "score_skip": True,
    "ctx_activation": "gelu",
    "mono_constraint": "hard",
    "mono_penalty": None,
}
# hparams of dropped validation metrics: removed on load, whatever their value
DROPPED_HPARAMS = ("metrics", "val_top_k")
# options of the experimental models (branch experiments/2026-10-30-gene-constraint), which this PERLoF
# does not have: a checkpoint trained with that code (e.g. the released PERLoF, trained as perlof_leakyt) is read if they
# are at these values, which are its model's (removed on load); `zero_columns` only matters with a
# zero_penalty
EXPERIMENTAL_HPARAMS = {
    "mono_init": None,
    "anchor_mode": "pooled",
    "anchor_min": None,
    "score_na_in_context": True,
    "zero_penalty": None,
}
# that code's `activation_version` 2 renamed this PERLoF's "mono_gelu" (the softplus pair) "mono_softplus"
# and gave the name to a Gaussian one, which this PERLoF does not have
V2_ACTIVATIONS = {"mono_softplus": "mono_gelu", "tanh": "tanh", "leaky_tanh": "leaky_tanh"}


def _current_hparams(hparams: dict) -> dict:
    """A checkpoint's hparams as the model's arguments today: options it has dropped are checked
    (`LEGACY_HPARAMS`) and removed, and the fixed parts of `free_skip` (activation gelu) and
    `anchor_penalty` (pooled over the LOFTEE HC variants: only its weight is left) are dropped."""
    hp = dict(hparams)
    for name, value in LEGACY_HPARAMS.items():
        if name in hp:
            given = hp.pop(name)
            if (list(given) if isinstance(value, list) else given) != value:
                raise ValueError(f"checkpoint has {name}: {given!r}; PERLoF supports only {value!r}")
    for name in DROPPED_HPARAMS:
        hp.pop(name, None)
    for name, value in EXPERIMENTAL_HPARAMS.items():
        if name in hp:
            given = hp.pop(name)
            if given != value:
                raise ValueError(f"checkpoint has {name}: {given!r}; PERLoF supports only {value!r}")
    hp.pop("zero_columns", None)
    if hp.pop("activation_version", 1) >= 2:
        for name in ("score_activation", "head_activation"):
            value = hp.get(name)
            names = [value] if isinstance(value, str) else list(value or [])
            unknown = [a for a in names if a not in V2_ACTIVATIONS]
            if unknown:
                raise ValueError(f"checkpoint has {name} {unknown!r} (activation_version 2); PERLoF supports {sorted(V2_ACTIVATIONS)}")
            hp[name] = V2_ACTIVATIONS[value] if isinstance(value, str) else [V2_ACTIVATIONS[a] for a in names]
    if "free_skip" not in hp or hp["free_skip"] is None:
        raise ValueError("checkpoint has no free_skip: a model of an earlier release (p16, p19), no longer supported")
    free = dict(hp["free_skip"])
    if free.pop("activation", "gelu") != "gelu":
        raise ValueError(f"checkpoint has free_skip {hp['free_skip']!r}; PERLoF supports only the gelu activation")
    hp["free_skip"] = free
    anchor = hp.get("anchor_penalty")
    if isinstance(anchor, dict):
        if anchor.get("mode", "pooled") != "pooled" or anchor.get("column", "loftee_hc") != "loftee_hc":
            raise ValueError(f"checkpoint has anchor_penalty {anchor!r}; PERLoF supports only pooled over loftee_hc")
        hp["anchor_penalty"] = anchor["weight"]
    return hp


def load_model(checkpoint) -> SumStatModelBase:
    """The trained model of `checkpoint` (a `best_model.ckpt`), on the CPU, in eval mode. Its
    class is the checkpoint's `model_class` in `MODEL_REGISTRY`."""
    # the hparams hold numpy scalars (standardization factors), which torch>=2.6's
    # weights_only default refuses
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return model_from_checkpoint(ckpt, checkpoint)


def model_from_checkpoint(ckpt: dict, source="checkpoint") -> SumStatModelBase:
    """The model of a loaded checkpoint ({"hyper_parameters", "state_dict"}), in eval mode;
    `source` names it in errors."""
    hparams = _current_hparams(ckpt["hyper_parameters"])
    name = hparams.get("model_class", "perlof")
    if name not in MODEL_REGISTRY:
        raise KeyError(f"{source}: unknown model_class {name!r}; one of {list(MODEL_REGISTRY)}")
    model = MODEL_REGISTRY[name](**hparams)
    state = dict(ckpt["state_dict"])
    # the per-unit bias of earlier versions, always 0
    b_j = state.pop("b_j", None)
    if b_j is not None and b_j.any():
        raise ValueError(f"{source}: a non-zero per-unit bias b_j, which PERLoF no longer has")
    model.load_state_dict(state)
    return model.eval()


def score_variants(model, annotations: torch.Tensor) -> torch.Tensor:
    """The variant scores φ [V] of a model."""
    return model.score_variants(annotations).reshape(-1)


__all__ = [
    "MODEL_REGISTRY",
    "PerlofModel",
    "SumStatModelBase",
    "load_model",
    "model_from_checkpoint",
    "score_variants",
]
