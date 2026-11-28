"""Configuration container and filesystem resume filtering for experiment runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from .experiment import Experiment, experiment_id


@dataclass
class RunConfig:
    model: str
    dataset: str
    attack: str
    defense: str | None
    model_params: Any
    dataset_params: Any
    attack_params: Any
    defense_params: Any = None
    seed: int | None = None
    budget: dict[str, Any] | None = None


def filter_config(
    run_config: RunConfig,
    dset_len: int,
    *,
    overwrite: bool = False,
    save_dir: str | Path = "outputs",
    experiment_name: str | None = None,
) -> RunConfig | None:
    """Resolve config interpolations and drop prompt indices already completed on disk."""
    for params in (
        run_config.attack_params,
        run_config.defense_params,
        run_config.dataset_params,
        run_config.model_params,
        run_config.budget,
    ):
        if params is not None and OmegaConf.is_config(params):
            OmegaConf.resolve(params)

    original_idx = run_config.dataset_params["idx"]
    if original_idx is None:
        idx = list(range(dset_len))
    elif isinstance(original_idx, int):
        idx = [original_idx]
    else:
        idx = [int(i) for i in original_idx]

    exp_dir = Path(save_dir) / (experiment_name or experiment_id(run_config))
    exp = Experiment(exp_dir)
    done = set() if overwrite else exp.completed_indices()

    filtered_idx = []
    for i in idx:
        if i in done:
            print(
                f"Skipping {run_config.model} {run_config.dataset} {run_config.attack} idx={i} "
                f"because it already exists at {exp.prompt_path(i)}"
            )
            continue
        filtered_idx.append(i)

    if not filtered_idx:
        return None
    run_config.dataset_params["idx"] = filtered_idx
    return run_config
