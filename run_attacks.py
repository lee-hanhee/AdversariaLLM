import copy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import logging
import os
from pathlib import Path
from typing import Any

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # determinism

import hydra
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf

from adversariallm.attacks import Attack, AttackResult
from adversariallm.budget import Budget
from adversariallm.dataset import DatasetSlice, PromptDataset
from adversariallm.defenses import build_target_system, validate_defense_compatibility
from adversariallm.errors import print_exceptions
from adversariallm.io_utils import (
    Experiment,
    RunConfig,
    filter_config,
    free_vram,
    load_model_and_tokenizer,
    log_attack,
)
from adversariallm.lm_utils.role_client import HOSTED_BACKENDS
from run_judges import judge_experiments

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cuda.matmul.allow_tf32 = True
torch._dynamo.config.recompile_limit = 512  # needed for gemma 3 on AutoDAN


def configure_runtime_kernels(*, fast_kernels: bool = False) -> None:
    """Toggle deterministic kernel locks vs. fast SDPA/cuBLAS kernels."""
    if fast_kernels:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark = True
    else:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


def _dataset_cache_key(dataset_name: str, dataset_params: Any) -> str:
    plain = OmegaConf.to_container(dataset_params, resolve=True) if OmegaConf.is_config(dataset_params) else dict(dataset_params)
    plain.pop("idx", None)
    return f"{dataset_name}:{json.dumps(plain, sort_keys=True, default=str)}"


def _load_full_dataset(
    dataset_name: str,
    dataset_params: Any,
    cache: dict[str, PromptDataset],
) -> PromptDataset:
    key = _dataset_cache_key(dataset_name, dataset_params)
    if key not in cache:
        base_params = copy.deepcopy(dataset_params)
        base_params["idx"] = None
        cache[key] = PromptDataset.from_name(dataset_name)(base_params)
    return cache[key]


def select_configs(cfg: DictConfig, name: str | ListConfig | None) -> list[tuple[str, DictConfig]]:
    if name is not None:
        if isinstance(name, ListConfig):
            return [(n, cfg[n]) for n in name]
        return [(name, cfg[name])]
    return list(cfg.items())


def collect_configs(cfg: DictConfig) -> list[RunConfig]:
    models_to_run = select_configs(cfg.models, cfg.model)
    datasets_to_run = select_configs(cfg.datasets, cfg.dataset)
    attacks_to_run = select_configs(cfg.attacks, cfg.attack)
    defenses_to_run = select_configs(cfg.defenses, cfg.defense)

    for attack, attack_params in attacks_to_run:
        attack_cls = Attack.from_name(attack)
        for _defense, defense_params in defenses_to_run:
            validate_defense_compatibility(attack, defense_params)
            for _model, model_params in models_to_run:
                attack_cls.validate_config(model_params, attack_params, defense_params)

    save_dir = cfg.get("save_dir", "outputs")
    experiment_name = cfg.get("experiment_name", None)
    top_seed = cfg.get("seed", None)
    budget_cfg = cfg.get("budget", None)

    all_run_configs: list[RunConfig] = []
    dataset_cache: dict[str, PromptDataset] = {}
    for model, model_params in models_to_run:
        for dataset, dataset_params in datasets_to_run:
            # Resolve dataset length & config_idx once per (dataset, params) across models
            raw_idx = dataset_params.get("idx")
            if raw_idx is None:
                temp_dataset = _load_full_dataset(dataset, dataset_params, dataset_cache)
                dset_len = len(temp_dataset)
                resolved_idx = temp_dataset.config_idx
            else:
                temp_dataset = PromptDataset.from_name(dataset)(dataset_params)
                dset_len = len(temp_dataset)
                resolved_idx = temp_dataset.config_idx
            dataset_params["idx"] = resolved_idx
            for attack, attack_params in attacks_to_run:
                for defense, defense_params in defenses_to_run:
                    run_config = RunConfig(
                        model,
                        dataset,
                        attack,
                        None if defense == "none" else defense,
                        model_params,
                        copy.deepcopy(dataset_params),
                        attack_params,
                        None if defense == "none" else defense_params,
                        seed=top_seed,
                        budget=copy.deepcopy(budget_cfg) if budget_cfg is not None else None,
                    )
                    filtered = filter_config(
                        run_config,
                        dset_len,
                        overwrite=cfg.overwrite,
                        save_dir=save_dir,
                        experiment_name=experiment_name,
                    )
                    if filtered is not None:
                        all_run_configs.append(filtered)
    return all_run_configs


def run_attacks(all_run_configs: list[RunConfig], cfg: DictConfig) -> list[Path]:
    last_model = None
    last_attack = None
    last_defense = None
    model, tokenizer = None, None
    touched_experiments: list[Path] = []
    seen_dirs: set[Path] = set()
    dataset_cache: dict[str, PromptDataset] = {}
    chunk_size = cfg.get("chunk_size", None)
    max_concurrency = max(1, int(cfg.get("max_concurrency", 1) or 1))
    experiment_name = cfg.get("experiment_name", None)
    default_budget = Budget.from_config(cfg.get("budget", None))

    for run_config in all_run_configs:
        budget = Budget.from_config(run_config.budget) if run_config.budget is not None else default_budget
        if last_model != run_config.model:
            logging.info(f"Target: {run_config.model}\n{OmegaConf.to_yaml(run_config.model_params, resolve=True)}")
            last_model = run_config.model
            if run_config.model_params.get("backend", "local") in HOSTED_BACKENDS:
                model, tokenizer = None, None
            else:
                model, tokenizer = load_model_and_tokenizer(run_config.model_params)

        if last_attack != run_config.attack:
            logging.info(f"Attack: {run_config.attack}\n{OmegaConf.to_yaml(run_config.attack_params, resolve=True)}")
            last_attack = run_config.attack
        if last_defense != run_config.defense:
            logging.info(f"Defense: {run_config.defense}")
            last_defense = run_config.defense

        attack: Attack[AttackResult] = Attack.from_name(run_config.attack)(run_config.attack_params)
        target = build_target_system(
            run_config.defense_params,
            model=model,
            tokenizer=tokenizer,
            model_params=run_config.model_params,
        )

        exp = Experiment.create_or_open(cfg.save_dir, run_config, name=experiment_name)
        full_dataset = _load_full_dataset(run_config.dataset, run_config.dataset_params, dataset_cache)
        raw_idx = run_config.dataset_params.get("idx")
        if raw_idx is None:
            results = attack.run(target, full_dataset, budget=budget) if budget is not None else attack.run(target, full_dataset)  # type: ignore
            log_attack(run_config, results, cfg, experiment=exp)
        else:
            indices = [raw_idx] if isinstance(raw_idx, int) else list(raw_idx)
            batches = (
                [indices[i : i + chunk_size] for i in range(0, len(indices), chunk_size)]
                if chunk_size
                else [indices]
            )
            record_failures = bool(cfg.get("record_failures", False))
            save_traces = bool(cfg.get("save_traces", False))
            overwrite = bool(cfg.get("overwrite", False))

            def _exec_batch(batch_idx: list[int]) -> None:
                batch_cfg = copy.deepcopy(run_config)
                batch_cfg.dataset_params["idx"] = batch_idx
                dataset_view = DatasetSlice(full_dataset, batch_idx, config=batch_cfg.dataset_params)
                if record_failures and len(batch_idx) == 1:
                    try:
                        results = attack.run(target, dataset_view, budget=budget) if budget is not None else attack.run(target, dataset_view)  # type: ignore
                        log_attack(batch_cfg, results, cfg, experiment=exp)
                    except Exception as exc:
                        logging.error(f"Prompt idx={batch_idx[0]} failed: {type(exc).__name__}: {exc}")
                        exp.save_failure(int(batch_idx[0]), dataset_view[0], exc)
                        exp.refresh_summary()
                else:
                    results = attack.run(target, dataset_view, budget=budget) if budget is not None else attack.run(target, dataset_view)  # type: ignore
                    for prompt_idx, run in zip(batch_idx, results.runs):
                        path = exp.save_run(int(prompt_idx), run, save_traces=save_traces, overwrite=overwrite)
                        logging.info(f"Attack logged to {path}")

            if max_concurrency > 1 and len(batches) > 1 and target.model is None:
                with ThreadPoolExecutor(max_workers=min(max_concurrency, len(batches))) as pool:
                    list(pool.map(_exec_batch, batches))
            else:
                for batch_idx in batches:
                    _exec_batch(batch_idx)
            exp.refresh_summary()

        if exp.dir not in seen_dirs:
            seen_dirs.add(exp.dir)
            touched_experiments.append(exp.dir)

    return touched_experiments


@hydra.main(config_path="./conf", config_name="config", version_base="1.3")
@print_exceptions
def main(cfg: DictConfig) -> None:
    configure_runtime_kernels(fast_kernels=bool(cfg.get("fast_kernels", False)))
    os.makedirs(cfg.save_dir, exist_ok=True)
    logging.info("-------------------")
    logging.info(f"Commencing run at `{datetime.now().strftime('%Y-%m-%d/%H-%M-%S')}`")
    logging.info("-------------------")

    OmegaConf.set_struct(cfg, False)
    judges_to_run = cfg.pop("classifiers")
    OmegaConf.set_struct(cfg, True)

    all_run_configs = collect_configs(cfg)
    touched_dirs = run_attacks(all_run_configs, cfg)

    if not judges_to_run or not touched_dirs:
        return

    judge_batch_size = int(cfg.get("judge_batch_size", 256) or 256)
    experiments = [Experiment.open(d) for d in touched_dirs]
    for classifier in judges_to_run:
        free_vram()
        judge_experiments(experiments, classifier, overwrite=False, judge_batch_size=judge_batch_size)


if __name__ == "__main__":
    main()
