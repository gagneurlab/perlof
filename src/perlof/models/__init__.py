"""The summary-statistic models, by the name a config's `model.type` selects them with.

The models are `SumStatModelBase`s: they take their settings as keyword arguments and
store their `model_class` in their hyperparameters, so `resolve_model_class` finds the
class of a checkpoint.
"""

import inspect
import logging
from typing import Optional

import torch

from perlof.models.base import SumStatModelBase
from perlof.models.perlof import PerlofModel

logger = logging.getLogger(__name__)

MODEL_REGISTRY = {
    "perlof": PerlofModel,
}


def get_model_class(name: str):
    """The class registered as `name` (a config's `model.type`), or with that class name."""
    by_class_name = {cls.__name__: cls for cls in MODEL_REGISTRY.values()}
    if name in MODEL_REGISTRY:
        return MODEL_REGISTRY[name]
    if name in by_class_name:
        return by_class_name[name]
    raise KeyError(f"Unknown model {name!r}; one of {list(MODEL_REGISTRY)}")


def resolve_model_class(hparams: dict, default: str = "perlof"):
    """The class a checkpoint was written by, from its hyperparameters: its
    `model_class`; `default` for a checkpoint without one."""
    return get_model_class(hparams.get("model_class", default))


def build_model(
    model_type: str,
    config: dict,
    annotations: list,
    n_genes: int,
    betas=None,
    train_batch: Optional[dict] = None,
    annotation_standardize_dict: Optional[dict] = None,
    **kwargs,
):
    """An untrained model of class `model_type` from `config` (`model.config`).
    `kwargs` are the config's `model.kwargs`; the model gets only those its constructor
    takes. `train_batch` is handed to a model that asks for a `sign_batch`.
    """
    model_class = get_model_class(model_type)
    params = inspect.signature(model_class.__init__).parameters
    dropped = sorted(k for k in kwargs if k not in params)
    if dropped:
        logger.info(f"{model_class.__name__}: ignoring model.kwargs {dropped}")
    init_kwargs = {**config, **{k: v for k, v in kwargs.items() if k in params}}
    if "sign_batch" in params:
        init_kwargs["sign_batch"] = train_batch
    return model_class(
        annotations=list(annotations),
        n_genes=n_genes,
        betas=betas,
        annotation_standardize_dict=annotation_standardize_dict,
        **init_kwargs,
    )


def load_model(model_type: str, checkpoint: str):
    """The trained model of class `model_type` from `checkpoint`; it stores all it needs."""
    return get_model_class(model_type).load_from_checkpoint(
        checkpoint,
        map_location="cpu",
        # the hparams hold numpy scalars (standardization factors), which torch>=2.6's
        # weights_only default refuses
        weights_only=False,
    )


def score_variants(model, annotations: torch.Tensor) -> torch.Tensor:
    """The variant scores φ [V] of a model."""
    return model.score_variants(annotations).reshape(-1)


__all__ = [
    "MODEL_REGISTRY",
    "PerlofModel",
    "SumStatModelBase",
    "build_model",
    "get_model_class",
    "load_model",
    "resolve_model_class",
    "score_variants",
]
