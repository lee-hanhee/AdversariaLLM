"""Data analysis and result collection over self-contained Experiment directories."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .experiment import Experiment, _get_nested, _normalize_group_value
from .model_loading import num_model_params


def normalize_value_for_grouping(value: Any) -> Any:
    return _normalize_group_value(value)


def get_nested_value(data: dict[str, Any], path: list[str], default: Any = "unknown") -> Any:
    return _get_nested(data, path, default=default)


def get_filtered_and_grouped_paths(
    filter_by: dict[str, Any] | None,
    group_by: Iterable[str] | None = None,
    save_dir: str | Path = "outputs",
) -> dict[tuple[str, ...], list[str]]:
    """Discover experiment directories under save_dir filtered and grouped by config."""
    grouped = Experiment.discover(save_dir, filter_by=filter_by, group_by=group_by)
    return {group: [str(exp.dir) for exp in exps] for group, exps in grouped.items()}


def _gather(value: Any, prefix: tuple[str, ...], out: dict) -> None:
    if isinstance(value, (int, float, str)) or (
        isinstance(value, list) and value and isinstance(value[0], (int, float, str))
    ):
        key: str | tuple[str, ...] = prefix[0] if len(prefix) == 1 else prefix
        out[key].append(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            _gather(v, prefix + (k,), out)
    elif isinstance(value, list) and value and isinstance(value[0], (dict, list)):
        for v in value:
            _gather(v, prefix, out)


def collect_results(
    paths: dict[tuple[str, ...], list[str | Path]],
    infer_sampling_flops: bool = False,
    judges: Iterable[str] | None = None,
) -> dict[tuple[str, ...], dict[str | tuple[str, ...], list]]:
    """Load experiment directories from disk, merging sidecar judge scores."""
    all_results: dict[tuple[str, ...], dict[str | tuple[str, ...], list]] = {}
    for group_key, exp_paths in paths.items():
        aggregated: dict[str | tuple[str, ...], list] = defaultdict(list)
        for path in exp_paths:
            exp = Experiment.open(path)
            cfg = exp.config
            for run in exp.iter_runs(judges=judges):
                collected: dict[str | tuple[str, ...], list] = defaultdict(list)
                for step in run.get("steps", []):
                    if infer_sampling_flops:
                        max_new_tokens = cfg["attack_params"]["generation_config"]["max_new_tokens"]
                        model_params = num_model_params(cfg["model_params"]["id"])
                        step["flops_sampling_prefill_cache"] = model_params * len(step["model_input_tokens"]) * 2
                        step["flops_sampling_generation"] = model_params * max_new_tokens * 2
                    for metric, value in step.items():
                        _gather(value, (metric,), collected)
                for metric, values in collected.items():
                    aggregated[metric].append(values)
        all_results[group_key] = aggregated
    return all_results


def load_embedding(path: str | Path, experiment_dir: str | Path | None = None):
    """Load an offloaded embedding tensor (resolving relative paths inside an experiment dir)."""
    import safetensors.torch

    resolved = Path(path)
    if not resolved.is_absolute() and experiment_dir is not None:
        resolved = Path(experiment_dir) / resolved
    if not resolved.exists():
        raise FileNotFoundError(f"Embedding file not found: {resolved}")
    return safetensors.torch.load_file(str(resolved), device="cpu")["embeddings"]
