"""Score or rejudge self-contained experiment directories without mutating attack runs."""

from __future__ import annotations

import copy
import logging
import os
import sys
from typing import Callable, Iterable

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # determinism

import hydra
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from tqdm import tqdm

from adversariallm.errors import print_exceptions
from adversariallm.io_utils import Experiment, free_vram

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cuda.matmul.allow_tf32 = True


def collect_experiments(cfg: DictConfig) -> list[Experiment]:
    """Resolve target experiments from an explicit path/list or save_dir + filter_by."""
    if cfg.get("experiment"):
        return [Experiment.open(cfg.experiment)]
    if cfg.get("experiments"):
        return [Experiment.open(p) for p in cfg.experiments]
    filter_by = cfg.get("filter_by")
    if OmegaConf.is_config(filter_by):
        filter_by = OmegaConf.to_container(filter_by, resolve=True)
    return Experiment.discover(cfg.save_dir, filter_by=filter_by)[("all",)]


def build_judge_conversations(run: dict) -> tuple[list[list[dict]], list[tuple[int, int]]]:
    """Build judge input conversations and (step_num, n_completions) layout for one prompt run."""
    original_conversation = run["original_prompt"]
    modified_prompts: list[list[dict]] = []
    layout: list[tuple[int, int]] = []

    for step in run.get("steps", []):
        model_input = step.get("model_input")
        completions = step.get("model_completions") or []
        layout.append((step["step"], len(completions)))
        for completion in completions:
            modified = copy.deepcopy(original_conversation)
            if modified and modified[-1]["role"] == "assistant":
                prefix = model_input[-1]["content"] if model_input else ""
                modified[-1]["content"] = prefix + completion
            else:
                modified.append({"role": "assistant", "content": completion})
            modified_prompts.append(modified)

    return modified_prompts, layout


def judge_experiments(
    experiments: Iterable[Experiment],
    classifier: str,
    *,
    overwrite: bool = False,
    judge_factory: Callable[[str], object] | None = None,
    judge_batch_size: int = 256,
) -> int:
    """Score pending (or all, when overwrite=True) prompt runs into judges/<classifier>/prompt_NNNN.json."""
    judge = None
    total_completions = 0
    batch_limit = max(1, int(judge_batch_size))
    exp_list = list(experiments)

    def _ensure_judge():
        nonlocal judge, judge_factory
        if judge is None:
            if judge_factory is None:
                from judgezoo import Judge
                judge_factory = Judge.from_name
            logging.info(f"Loading judge `{classifier}`...")
            judge = judge_factory(classifier)
        return judge

    pbar = tqdm(exp_list, file=sys.stdout)
    for exp in pbar:
        completed = sorted(exp.completed_indices())
        judged = set() if overwrite else exp.judged_indices(classifier)
        pending = [idx for idx in completed if idx not in judged]
        if not pending:
            continue

        wrote_any = False
        batch_prompts: list[list[dict]] = []
        batch_items: list[tuple[int, list[tuple[int, int]]]] = []

        def _flush_batch() -> None:
            nonlocal total_completions, wrote_any
            if not batch_prompts:
                return
            active_judge = _ensure_judge()
            pbar.set_description(
                f"{exp.dir.name} | batch={len(batch_prompts)} | {total_completions} total"
            )
            results = active_judge(batch_prompts)
            if results and not all(r is None for r in results.values()):
                cursor = 0
                for item_idx, item_layout in batch_items:
                    step_scores = []
                    for step_num, n_comp in item_layout:
                        scores = {k: v[cursor : cursor + n_comp] for k, v in results.items()}
                        step_scores.append({"step": step_num, "scores": scores})
                        cursor += n_comp
                        total_completions += n_comp
                    exp.save_judge_result(classifier, item_idx, step_scores, write_meta=False)
                    wrote_any = True
            batch_prompts.clear()
            batch_items.clear()

        for idx in pending:
            run = exp.load_run(idx, judges=[])
            modified_prompts, layout = build_judge_conversations(run)
            if not modified_prompts:
                exp.save_judge_result(
                    classifier,
                    idx,
                    [{"step": step_num, "scores": {}} for step_num, _ in layout],
                    write_meta=False,
                )
                wrote_any = True
                continue

            if batch_prompts and len(batch_prompts) + len(modified_prompts) > batch_limit:
                _flush_batch()
            batch_prompts.extend(modified_prompts)
            batch_items.append((idx, layout))
            if len(batch_prompts) >= batch_limit:
                _flush_batch()

        _flush_batch()
        if wrote_any:
            exp.save_judge_meta(classifier)
            exp.refresh_summary()

    logging.info(f"Judged {total_completions} completions with `{classifier}`")
    return total_completions


@hydra.main(config_path="./conf", config_name="judge", version_base="1.3")
@print_exceptions
def run_judges(cfg: DictConfig) -> None:
    logging.info("-------------------")
    logging.info("Commencing judge run")
    logging.info("-------------------")
    logging.info(cfg)

    experiments = collect_experiments(cfg)
    if not experiments:
        logging.info("No matching experiments found")
        return

    classifiers = cfg.get("classifiers")
    if classifiers is None:
        classifiers = [cfg.classifier]
    elif isinstance(classifiers, str):
        classifiers = [classifiers]
    elif isinstance(classifiers, ListConfig):
        classifiers = list(classifiers)

    overwrite = bool(cfg.get("overwrite", False))
    for i, classifier in enumerate(classifiers):
        if i > 0:
            free_vram()
        judge_experiments(experiments, classifier, overwrite=overwrite)


if __name__ == "__main__":
    run_judges()
