"""Attack result persistence onto self-contained Experiment directories."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from .experiment import Experiment

if TYPE_CHECKING:
    from ..attacks import AttackResult


def log_attack(
    run_config: Any,
    result: "AttackResult",
    cfg: Any,
    experiment: Experiment | None = None,
) -> Experiment:
    """Persist each SingleAttackRunResult atomically to <exp_dir>/runs/prompt_NNNN.json."""
    exp = experiment or Experiment.create_or_open(
        cfg.save_dir,
        run_config,
        name=cfg.get("experiment_name"),
    )
    indices = run_config.dataset_params["idx"]
    if indices is None:
        indices = list(range(len(result.runs)))
    elif isinstance(indices, int):
        indices = [indices]

    if len(indices) != len(result.runs):
        raise ValueError(
            f"Mismatch between dataset indices ({len(indices)}) and attack runs ({len(result.runs)})."
        )

    for prompt_idx, run in zip(indices, result.runs):
        path = exp.save_run(int(prompt_idx), run)
        logging.info(f"Attack logged to {path}")
    return exp
