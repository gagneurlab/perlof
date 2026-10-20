"""The annotation classes of the sumstat models: c the consequence flags, s the
variant scores and m their NA flags (`partition_annotations`), and the masking
s̃ = (1 − m) ⊙ s (`mask_scores`; m aligned to the scores by `score_na_flags`). The
scores are standardised on the training variants before any of this (in the data
prep, and in `run_burdens vep` with the factors stored in the checkpoint). Shared by every model in `deeprvat2_sumstats.models`.
"""

from typing import Union
from collections.abc import Sequence

import torch


def select_columns(
    annotations: Sequence[str], spec: Union[str, Sequence[str]], what: str
) -> list:
    """Indices of the annotations named by `spec`.

    `spec` is "all", or a list of name prefixes: a column is selected if its name
    starts with any of them (so `consequence_` picks every consequence one-hot).
    Every prefix has to match something, so a typo fails instead of silently
    dropping a column.
    """
    if spec == "all":
        return list(range(len(annotations)))
    if isinstance(spec, str):
        spec = [spec]
    unmatched = [p for p in spec if not any(a.startswith(p) for a in annotations)]
    if unmatched:
        raise ValueError(f"{what}: no annotation starts with {unmatched}")
    return [i for i, a in enumerate(annotations) if any(a.startswith(p) for p in spec)]


def partition_annotations(
    annotations: Sequence[str],
    consequence_columns: Sequence[str],
    score_columns: Sequence[str],
    exclude_columns: Sequence[str] = (),
    na_suffix: str = "_is_na",
) -> dict:
    """Split the annotation columns into the three classes of `VariantScoreModel`.

    * exclude: `exclude_columns` (name prefixes), dropped first.
    * m, the NA flags: every remaining column named `<score>_is_na` (`na_suffix`).
    * c, the consequence flags: `consequence_columns` (name prefixes) of the rest.
    * s, the scores: `score_columns` (name prefixes) of the rest.

    Prefixes are matched with `select_columns`, so a prefix that matches nothing
    fails. So does a column in both c and s or in no class. An NA flag whose score is
    not in s (e.g. `loftee2_is_na`, shared by the LOFTEE2 calls) is a consequence flag
    if `consequence_columns` names it, and an error otherwise. A score without a flag
    is never masked.

    Returns the column indices of each class (in annotation order) and
    `flag_of_score`: for each score, the position of its NA flag within m, or -1.
    """
    annotations = list(annotations)
    excluded = set(select_columns(annotations, list(exclude_columns), "exclude_columns"))
    na_idx = [
        i for i, a in enumerate(annotations) if i not in excluded and a.endswith(na_suffix)
    ]
    rest = [i for i in range(len(annotations)) if i not in excluded and i not in na_idx]
    rest_names = [annotations[i] for i in rest]

    def pick(spec, what):
        return [rest[j] for j in select_columns(rest_names, list(spec), what)]

    s_idx = pick(score_columns, "score_columns")
    # NA flags of no score: consequence flags where the config names them so
    score_names = {annotations[i] for i in s_idx}
    orphan = [i for i in na_idx if annotations[i][: -len(na_suffix)] not in score_names]
    c_spec = tuple(consequence_columns)
    moved = [i for i in orphan if annotations[i].startswith(c_spec)]
    na_idx = [i for i in na_idx if i not in moved]
    if moved:
        rest = sorted(rest + moved)
        rest_names = [annotations[i] for i in rest]
    c_idx = pick(consequence_columns, "consequence_columns")
    both = sorted(set(c_idx) & set(s_idx))
    if both:
        raise ValueError(
            f"in both consequence_columns and score_columns: {[annotations[i] for i in both]}"
        )
    unassigned = sorted(set(rest) - set(c_idx) - set(s_idx))
    if unassigned:
        raise ValueError(
            "annotations in no class (add them to consequence_columns, score_columns "
            f"or exclude_columns): {[annotations[i] for i in unassigned]}"
        )

    score_pos = {annotations[i]: pos for pos, i in enumerate(s_idx)}
    flag_of_score = [-1] * len(s_idx)
    for pos, i in enumerate(na_idx):
        score = annotations[i][: -len(na_suffix)]
        if score not in score_pos:
            raise ValueError(
                f"NA flag {annotations[i]!r} has no score {score!r} in score_columns"
            )
        flag_of_score[score_pos[score]] = pos
    return {
        "consequence": c_idx,
        "score": s_idx,
        "na": na_idx,
        "flag_of_score": flag_of_score,
    }


def score_na_flags(m: torch.Tensor, flag_of_score: torch.Tensor) -> torch.Tensor:
    """m aligned to the scores, [V, d_s] bool: column i is set where score i is
    missing, i.e. its NA flag is set. A score without a flag (`flag_of_score` -1)
    gets an all-False column: it is never missing."""
    has_flag = flag_of_score >= 0
    missing = torch.zeros(
        m.shape[0], flag_of_score.numel(), dtype=torch.bool, device=m.device
    )
    if has_flag.any():
        missing[:, has_flag] = m[:, flag_of_score[has_flag]] > 0.5
    return missing


def mask_scores(
    s: torch.Tensor, m: torch.Tensor, flag_of_score: torch.Tensor, asinh: bool = False
) -> torch.Tensor:
    """s̃ = (1 − m) ⊙ s: every score whose NA flag is set becomes 0, the training
    median after standardising, whatever its fill value was (also NaN or inf, which
    a literal (1 − m) ⊙ s would let through as NaN). `flag_of_score` gives each
    score's column in m, -1 for scores without a flag. asinh(s̃) with `asinh`;
    asinh(0) = 0 keeps the mask."""
    missing = score_na_flags(m, flag_of_score)
    s = torch.where(missing, torch.zeros_like(s), s)
    return torch.asinh(s) if asinh else s
